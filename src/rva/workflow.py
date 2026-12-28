"""Phase 1 deterministic parallel research workflow (`workflow.py`).

Fixed pipeline for direct comparison against `ResearchAgent`:
  URLs (explicit or from web_search)
    -> asyncio.gather (bounded by Semaphore): safe fetch + quarantined reader subagent
    -> synthesizer (Skill: research-brief)
    -> deterministic citation verifier (`verify.py`)
    -> persist `sources/` + `briefs/` (draft, untrusted)
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import frontmatter

from rva.agent import ReaderSubagent, web_search
from rva.fetcher import (
    FetchedSource,
    SafeFetcher,
    safe_write_path,
    save_quarantined_source,
    slugify,
)
from rva.llm import LLMClient
from rva.schemas import ResearchBrief, SourceAnalysis
from rva.skills import SkillRegistry
from rva.telemetry import Tracer
from rva.verify import VerificationReport, strip_external_images, verify_brief


@dataclass
class ResearchWorkflowResult:
    brief: ResearchBrief
    brief_path: Path
    source_paths: list[Path]
    verification: VerificationReport
    errors: list[str]


def render_brief_markdown(brief: ResearchBrief) -> str:
    """Render a ResearchBrief to clean Markdown with citations and gaps."""
    lines = [
        f"# {brief.question}",
        "",
        "## Resumen ejecutivo",
        "",
        strip_external_images(brief.executive_summary).strip(),
        "",
        "## Hallazgos",
        "",
    ]
    for idx, f in enumerate(brief.findings, start=1):
        lines.append(
            f"{idx}. {strip_external_images(f.claim)} "
            f"([[sources/{f.citation.source_ref}#{f.citation.section_heading}]])"
        )
        lines.append(f'   > "{strip_external_images(f.citation.verbatim_quote)}"')
    if brief.caveats:
        lines.extend(["", "## Matices y advertencias", ""])
        lines.extend(f"- {c}" for c in brief.caveats)
    lines.extend(["", "## Incertidumbres y huecos abiertos", ""])
    lines.extend(f"- {g}" for g in brief.uncertainties_or_gaps)
    if brief.source_urls:
        lines.extend(["", "## Fuentes consultadas", ""])
        lines.extend(f"- {u}" for u in brief.source_urls)
    return "\n".join(lines) + "\n"


def save_brief_draft(
    write_root: Path,
    brief: ResearchBrief,
    verification: VerificationReport,
    *,
    topic: str = "general",
    model_id: str = "",
) -> Path:
    slug = slugify(brief.question)
    date_str = datetime.now(UTC).date().isoformat()
    target = safe_write_path(write_root, "briefs", f"{date_str}-{slug}.md")
    body = render_brief_markdown(brief)
    source_refs = sorted({f"[[sources/{c.source_ref}]]" for c in brief.citations})
    post = frontmatter.Post(
        body,
        title=brief.question,
        date=date_str,
        updated=date_str,
        topic=topic,
        doc_type="brief",
        status="draft",
        reviewed=False,
        provenance="generated",
        trust="untrusted",
        generated_by=f"skill:research-brief@v1 / model:{model_id or 'unknown'}",
        question=brief.question,
        uncertainties_or_gaps=brief.uncertainties_or_gaps,
        citation_validity_pct=verification.validity_pct,
        sources=source_refs,
        tags=["research-brief"],
    )
    target.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")
    return target


async def run_research_workflow(
    question: str,
    *,
    write_root: Path,
    llm: LLMClient,
    urls: list[str] | None = None,
    topic: str = "general",
    skills: SkillRegistry | None = None,
    fetcher: SafeFetcher | None = None,
    search_fn: Callable[[str, int], Awaitable[list[dict[str, str]]]] = web_search,
    max_concurrency: int = 4,
    max_sources: int = 5,
    tracer: Tracer | None = None,
    fast_model: str | None = None,
    synthesis_model: str | None = None,
) -> ResearchWorkflowResult:
    """Execute the deterministic parallel research workflow."""
    write_root.mkdir(parents=True, exist_ok=True)
    fetcher = fetcher or SafeFetcher()
    reader = ReaderSubagent(llm=llm, skills=skills, model=fast_model)

    target_urls = list(urls or [])
    if not target_urls:
        search_results = await search_fn(question, max_sources)
        target_urls = [r["url"] for r in search_results if r.get("url")][:max_sources]
        if tracer:
            tracer.record(component="workflow_search", tool_name="web_search", extra={"urls": len(target_urls)})

    sem = asyncio.Semaphore(max_concurrency)
    fetched: list[tuple[FetchedSource, SourceAnalysis, Path]] = []
    errors: list[str] = []

    async def _process_one(u: str) -> None:
        async with sem:
            try:
                src = await fetcher.fetch(u)
                analysis = reader.analyze(question, src)
                path = save_quarantined_source(
                    write_root,
                    src,
                    topic=topic,
                    injection_suspected=analysis.injection_suspected,
                )
                fetched.append((src, analysis, path))
            except Exception as exc:
                errors.append(f"{u}: {type(exc).__name__}: {exc}")
                if tracer:
                    tracer.record(
                        component="workflow_fetch",
                        tool_name="fetch_and_read",
                        status="error",
                        extra={"url": u, "error": str(exc)},
                    )

    await asyncio.gather(*(_process_one(u) for u in target_urls))

    brief_system = (
        skills.load_skill("research-brief").render_full()
        if skills and any(s.name == "research-brief" for s in skills.list_summaries())
        else "Synthesize a concise, strictly cited ResearchBrief from the structured analyses."
    )
    allowed_urls = [src.final_url for src, _, _ in fetched]
    analyses_payload: list[dict[str, Any]] = [
        {
            "source_ref": src.slug,
            "url": src.final_url,
            "title": src.title,
            "injection_suspected": analysis.injection_suspected,
            "findings": [f.model_dump() for f in analysis.findings],
        }
        for src, analysis, _ in fetched
        if not analysis.injection_suspected and analysis.relevant
    ]

    prompt = (
        f"Question: {question}\n"
        f"Allowed URLs: {json.dumps(allowed_urls)}\n"
        f"Structured findings from quarantined readers:\n"
        f"{json.dumps(analyses_payload, ensure_ascii=False, indent=2)}"
    )
    brief, resp = llm.generate_structured(
        system=brief_system,
        prompt=prompt,
        schema=ResearchBrief,
        model=synthesis_model or fast_model,
        component="workflow_synthesizer",
    )
    brief = brief.model_copy(update={"source_urls": allowed_urls})
    rendered = render_brief_markdown(brief)
    verification = verify_brief(
        brief,
        write_root / "sources",
        allowed_urls=set(allowed_urls),
        rendered_markdown=rendered,
    )
    if tracer:
        tracer.record(
            component="citation_verifier",
            status="ok" if verification.passed else "warn",
            extra={
                "validity_pct": verification.validity_pct,
                "valid": verification.valid_citations,
                "total": verification.total_citations,
                "unauthorized_urls": verification.unauthorized_urls,
            },
        )
    brief_path = save_brief_draft(
        write_root,
        brief,
        verification,
        topic=topic,
        model_id=resp.model,
    )
    return ResearchWorkflowResult(
        brief=brief,
        brief_path=brief_path,
        source_paths=[p for _, _, p in fetched],
        verification=verification,
        errors=errors,
    )
