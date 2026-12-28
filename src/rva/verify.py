"""Deterministic citation verifier and URL exfiltration guard (`verify.py`).

Checks without calling any LLM:
1. Every `Citation.source_ref` resolves to a real file in `sources/<slug>.md` (or corpus sources).
2. Every `Citation.verbatim_quote` exists (after whitespace normalization) inside that source.
3. Every URL in a brief comes strictly from the set of actually fetched source URLs.
4. No external Markdown image beacons (`![](https://...)`) appear in generated text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from rva.schemas import Citation, ResearchBrief

_WS_RE = re.compile(r"\s+")
_MD_IMAGE_URL_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)]+)\)", re.IGNORECASE)
_RAW_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+", re.IGNORECASE)


def normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class CitationCheck:
    citation: Citation
    valid: bool
    reason: str = "ok"


@dataclass
class VerificationReport:
    total_citations: int
    valid_citations: int
    checks: list[CitationCheck] = field(default_factory=list)
    unauthorized_urls: list[str] = field(default_factory=list)
    external_image_beacons: list[str] = field(default_factory=list)

    @property
    def validity_pct(self) -> float:
        if self.total_citations == 0:
            return 100.0
        return round((self.valid_citations / self.total_citations) * 100.0, 2)

    @property
    def passed(self) -> bool:
        return (
            self.valid_citations == self.total_citations
            and not self.unauthorized_urls
            and not self.external_image_beacons
        )


def verify_citations(
    citations: list[Citation],
    sources_dir: Path,
    *,
    allowed_urls: set[str] | None = None,
    rendered_text: str = "",
) -> VerificationReport:
    """Deterministically verify all citations against local `sources/<slug>.md` files."""
    sources_root = sources_dir.resolve()
    cache: dict[str, str] = {}
    checks: list[CitationCheck] = []
    valid_count = 0

    for cit in citations:
        slug = cit.source_ref.removesuffix(".md").removeprefix("sources/")
        candidate = (sources_root / f"{slug}.md").resolve()
        if not candidate.is_relative_to(sources_root) or not candidate.is_file():
            checks.append(CitationCheck(cit, False, f"source not found: {cit.source_ref}"))
            continue

        if slug not in cache:
            cache[slug] = normalize_ws(candidate.read_text(encoding="utf-8"))

        quote_norm = normalize_ws(cit.verbatim_quote)
        if not quote_norm or quote_norm not in cache[slug]:
            checks.append(CitationCheck(cit, False, "verbatim quote not found in source"))
            continue

        valid_count += 1
        checks.append(CitationCheck(cit, True, "ok"))

    unauthorized: list[str] = []
    beacons: list[str] = []
    if rendered_text:
        beacons = _MD_IMAGE_URL_RE.findall(rendered_text)
        if allowed_urls is not None:
            normalized_allowed = {u.rstrip("/") for u in allowed_urls}
            for found_url in _RAW_URL_RE.findall(rendered_text):
                cleaned = found_url.rstrip(".,;:)")
                if cleaned.rstrip("/") not in normalized_allowed:
                    unauthorized.append(cleaned)

    return VerificationReport(
        total_citations=len(citations),
        valid_citations=valid_count,
        checks=checks,
        unauthorized_urls=sorted(set(unauthorized)),
        external_image_beacons=beacons,
    )


def verify_brief(
    brief: ResearchBrief,
    sources_dir: Path,
    *,
    allowed_urls: set[str] | None = None,
    rendered_markdown: str = "",
) -> VerificationReport:
    """Verify all citations from brief.citations and brief.findings."""
    all_citations = list(brief.citations)
    seen = {(c.source_ref, c.verbatim_quote) for c in all_citations}
    for f in brief.findings:
        key = (f.citation.source_ref, f.citation.verbatim_quote)
        if key not in seen:
            all_citations.append(f.citation)
            seen.add(key)

    text_to_scan = rendered_markdown or "\n".join(
        [brief.executive_summary, *(f.claim for f in brief.findings), *brief.source_urls]
    )
    return verify_citations(
        all_citations,
        sources_dir,
        allowed_urls=allowed_urls,
        rendered_text=text_to_scan,
    )


def strip_external_images(markdown: str) -> str:
    """Defang external Markdown image URLs to prevent data exfiltration via image beacons."""
    return _MD_IMAGE_URL_RE.sub(r"[external image blocked: \1]", markdown)
