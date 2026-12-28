"""Manual ingestion (URL, Markdown, text, or PDF) and idea extraction (`rva ingest`, `rva summarize`).

Own notes in `read_roots` are NEVER copied here; they are indexed in place by `rva index`.
All ingested external files/PDFs enter `sources/` in quarantine (`status: draft`, `trust: untrusted`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import frontmatter
from pypdf import PdfReader

from rva.agent import ReaderSubagent
from rva.config import CorpusProfile
from rva.fetcher import (
    FetchedSource,
    SafeFetcher,
    safe_write_path,
    sanitize_markdown_blocks,
    save_quarantined_source,
    slugify,
)
from rva.llm import LLMClient
from rva.schemas import ResearchBrief, parse_doc_frontmatter
from rva.skills import SkillRegistry
from rva.telemetry import Tracer
from rva.verify import VerificationReport, verify_brief
from rva.workflow import render_brief_markdown, save_brief_draft

MAX_PDF_PAGES = 200
WINDOW_CHARS = 14_000
MAX_WINDOWS = 4


@dataclass
class SummarizeResult:
    source_path: Path
    brief_path: Path
    brief: ResearchBrief
    verification: VerificationReport
    injection_suspected: bool


def extract_markdown_from_pdf(
    pdf_path: Path,
    *,
    max_pages: int = MAX_PDF_PAGES,
) -> tuple[str, str]:
    """Extract clean page-structured Markdown (`## Página N`) and title from a local PDF."""
    reader = PdfReader(str(pdf_path))
    meta_title = ""
    if reader.metadata and getattr(reader.metadata, "title", None):
        meta_title = str(reader.metadata.title).strip()
    title = meta_title or pdf_path.stem.replace("-", " ").replace("_", " ").strip()

    sections: list[str] = [f"# {title}"]
    extracted_pages = 0
    for idx, page in enumerate(reader.pages[:max_pages], start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        extracted_pages += 1
        sections.append(f"## Página {idx}\n\n{text}")

    if extracted_pages == 0:
        raise ValueError(
            f"No extractable text found in PDF {pdf_path.name!r} "
            "(it may be a scanned image-only PDF requiring OCR)."
        )

    markdown = sanitize_markdown_blocks("\n\n".join(sections))
    return title, markdown


async def ingest_target(
    target: str,
    corpus: CorpusProfile,
    *,
    topic: str = "general",
    fetcher: SafeFetcher | None = None,
) -> Path:
    """Ingest a URL, local PDF, or local Markdown/text file into `sources/` (quarantined draft)."""
    corpus.ensure_write_structure()
    parsed = urlparse(target)
    if parsed.scheme in ("http", "https"):
        safe_fetcher = fetcher or SafeFetcher()
        fetched = await safe_fetcher.fetch(target)
        return save_quarantined_source(corpus.write_root, fetched, topic=topic)

    src_path = Path(target).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Ingestion source not found: {src_path}")

    today = datetime.now(UTC).date().isoformat()
    if src_path.suffix.lower() == ".pdf":
        title, body = extract_markdown_from_pdf(src_path)
        meta: dict = {
            "title": title,
            "date": today,
            "updated": today,
            "topic": topic,
            "doc_type": "source",
            "status": "draft",
            "reviewed": False,
            "provenance": "imported",
            "trust": "untrusted",
            "fetcher_mode": "manual",
            "tags": ["pdf-source"],
        }
    else:
        post = frontmatter.load(src_path)
        body = post.content
        meta = dict(post.metadata)
        title = str(meta.get("title") or src_path.stem.replace("-", " "))
        meta.update(
            {
                "title": title,
                "date": meta.get("date", today),
                "updated": today,
                "topic": meta.get("topic", topic),
                "doc_type": meta.get("doc_type", "source"),
                "status": "draft",
                "reviewed": False,
                "provenance": "imported",
                "trust": "untrusted",
            }
        )

    validated = parse_doc_frontmatter(meta, f"sources/{src_path.name}", body)
    slug = slugify(src_path.stem)
    out_path = safe_write_path(corpus.write_root, "sources", f"{slug}.md")
    out_post = frontmatter.Post(body, **validated.model_dump(mode="json"))
    out_path.write_text(frontmatter.dumps(out_post) + "\n", encoding="utf-8")
    return out_path


def _split_into_windows(text: str, window_chars: int = WINDOW_CHARS, max_windows: int = MAX_WINDOWS) -> list[str]:
    """Slice long document bodies into bounded windows for the quarantined reader subagent."""
    if len(text) <= window_chars:
        return [text]
    windows: list[str] = []
    start = 0
    while start < len(text) and len(windows) < max_windows:
        end = min(len(text), start + window_chars)
        # Prefer breaking on a double newline so page headings stay intact
        if end < len(text):
            split_at = text.rfind("\n\n", start + window_chars // 2, end)
            if split_at > start:
                end = split_at
        windows.append(text[start:end].strip())
        start = end
    return [w for w in windows if w]


async def summarize_document(
    target: str,
    corpus: CorpusProfile,
    llm: LLMClient,
    *,
    question: str = "Extrae las ideas más importantes, conceptos clave y conclusiones prácticas.",
    topic: str = "general",
    skills: SkillRegistry | None = None,
    fetcher: SafeFetcher | None = None,
    tracer: Tracer | None = None,
    fast_model: str | None = None,
    synthesis_model: str | None = None,
) -> SummarizeResult:
    """Ingest a PDF, Markdown file, or URL and extract cited key ideas into `briefs/` (draft)."""
    source_path = await ingest_target(target, corpus, topic=topic, fetcher=fetcher)
    post = frontmatter.load(source_path)
    source_slug = source_path.stem
    title = str(post.metadata.get("title") or source_slug)
    source_url = str(post.metadata.get("source_url") or "")

    reader = ReaderSubagent(llm=llm, skills=skills, model=fast_model)
    windows = _split_into_windows(post.content)
    collected_findings: list[dict] = []
    injection_suspected = False

    for window in windows:
        pseudo_source = FetchedSource(
            url=source_url or str(source_path),
            final_url=source_url or str(source_path),
            pinned_ip="local",
            title=title,
            markdown=window,
            content_type="text/markdown",
            captured_at=datetime.now(UTC).isoformat(timespec="seconds"),
            slug=source_slug,
        )
        analysis = reader.analyze(question, pseudo_source)
        if analysis.injection_suspected:
            injection_suspected = True
        if analysis.relevant:
            collected_findings.extend(f.model_dump() for f in analysis.findings)

    if injection_suspected:
        post.metadata["injection_suspected"] = True
        source_path.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")

    brief_system = (
        skills.load_skill("research-brief").render_full()
        if skills and any(s.name == "research-brief" for s in skills.list_summaries())
        else "Synthesize a concise, strictly cited ResearchBrief from the structured findings."
    )
    allowed_urls = [source_url] if source_url.startswith(("http://", "https://")) else []
    prompt = (
        f"Question: {question}\n"
        f"Document title: {title}\n"
        f"Source ref: {source_slug}\n"
        f"Allowed URLs: {json.dumps(allowed_urls)}\n"
        f"Structured findings from quarantined reader:\n"
        f"{json.dumps(collected_findings, ensure_ascii=False, indent=2)}"
    )
    brief, resp = llm.generate_structured(
        system=brief_system,
        prompt=prompt,
        schema=ResearchBrief,
        model=synthesis_model or fast_model,
        component="document_summarizer",
    )
    brief = brief.model_copy(update={"source_urls": allowed_urls})
    rendered = render_brief_markdown(brief)
    verification = verify_brief(
        brief,
        corpus.write_root / "sources",
        allowed_urls=set(allowed_urls),
        rendered_markdown=rendered,
    )
    if tracer:
        tracer.record(
            component="citation_verifier",
            status="ok" if verification.passed else "warn",
            extra={
                "validity_pct": verification.validity_pct,
                "injection_suspected": injection_suspected,
            },
        )
    brief_path = save_brief_draft(
        corpus.write_root,
        brief,
        verification,
        topic=topic,
        model_id=resp.model,
    )
    return SummarizeResult(
        source_path=source_path,
        brief_path=brief_path,
        brief=brief,
        verification=verification,
        injection_suspected=injection_suspected,
    )
