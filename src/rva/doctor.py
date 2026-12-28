"""Corpus health maintenance (`doctor.py`) generating `mocs/_salud.md`.

Audits:
- Broken wikilinks (`[[target]]`)
- Orphan notes (zero incoming and zero outgoing links)
- Invalid frontmatter (Pydantic validation errors)
- Dangling `superseded_by` references
- Stale active documents exceeding per-`doc_type` freshness TTL
- Pending proposals older than 14 days in `_inbox/`
- Index metadata mismatch (`embed_model`, `embed_model_revision`, `chunker_version`, `schema_version`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import frontmatter

from rva.chunker import CHUNKER_VERSION, extract_wikilinks
from rva.config import CorpusProfile
from rva.embeddings import EmbeddingProvider
from rva.fetcher import safe_write_path
from rva.index import discover_corpus_files
from rva.schemas import parse_doc_frontmatter
from rva.storage.base import SCHEMA_VERSION, KnowledgeStore

# Staleness thresholds in days by doc_type
STALENESS_DAYS: dict[str, int] = {
    "runbook": 180,
    "cheatsheet": 270,
    "topic": 365,
    "rfc": 540,
    "adr": 540,
    "initiative": 180,
    "math-note": 730,
}
DEFAULT_STALE_DAYS = 365
MAX_INBOX_AGE_DAYS = 14


@dataclass
class HealthReport:
    corpus: str
    total_notes: int
    broken_wikilinks: list[tuple[str, str]] = field(default_factory=list)
    orphan_notes: list[str] = field(default_factory=list)
    invalid_frontmatter: list[tuple[str, str]] = field(default_factory=list)
    dangling_superseded_by: list[tuple[str, str]] = field(default_factory=list)
    stale_notes: list[tuple[str, str, int]] = field(default_factory=list)
    stale_inbox_proposals: list[tuple[str, int]] = field(default_factory=list)
    index_mismatch: list[str] = field(default_factory=list)

    @property
    def issue_count(self) -> int:
        return (
            len(self.broken_wikilinks)
            + len(self.orphan_notes)
            + len(self.invalid_frontmatter)
            + len(self.dangling_superseded_by)
            + len(self.stale_notes)
            + len(self.stale_inbox_proposals)
            + len(self.index_mismatch)
        )


def run_doctor(
    corpus: CorpusProfile,
    *,
    store: KnowledgeStore | None = None,
    embedder: EmbeddingProvider | None = None,
    today: date | None = None,
    write_report: bool = True,
) -> tuple[HealthReport, Path | None]:
    """Audit corpus health and optionally write `mocs/_salud.md`."""
    ref_today = today or datetime.now(UTC).date()
    discovered = discover_corpus_files(corpus)

    # Known target lookup: full rel_path (without .md) and stem
    known_targets: set[str] = set()
    stem_to_rel: dict[str, str] = {}
    for _, _, rel_path in discovered:
        no_ext = rel_path.removesuffix(".md")
        known_targets.add(no_ext.lower())
        known_targets.add(Path(no_ext).name.lower())
        stem_to_rel[Path(no_ext).name.lower()] = rel_path
        stem_to_rel[no_ext.lower()] = rel_path

    outgoing: dict[str, set[str]] = {rel: set() for _, _, rel in discovered}
    incoming: dict[str, set[str]] = {rel: set() for _, _, rel in discovered}
    report = HealthReport(corpus=corpus.name, total_notes=len(discovered))

    for _, abs_path, rel_path in discovered:
        raw_text = abs_path.read_text(encoding="utf-8", errors="replace")
        try:
            post = frontmatter.loads(raw_text)
            raw_meta = dict(post.metadata) if post.metadata else None
            body = post.content
        except Exception as exc:
            report.invalid_frontmatter.append((rel_path, f"YAML parse error: {exc}"))
            raw_meta = None
            body = raw_text

        fm = None
        try:
            fm = parse_doc_frontmatter(raw_meta, rel_path, body)
        except Exception as exc:
            report.invalid_frontmatter.append((rel_path, str(exc)))

        # Check wikilinks in body + frontmatter sources/related
        links = extract_wikilinks(body)
        if fm is not None:
            for item in (*fm.sources, *fm.related):
                links.extend(extract_wikilinks(item))

        for link in links:
            target_part = link.split("#")[0].strip().removesuffix(".md")
            if not target_part:
                continue
            key = target_part.lower()
            if key not in known_targets and Path(key).name not in known_targets:
                report.broken_wikilinks.append((rel_path, link))
            else:
                resolved_rel = stem_to_rel.get(key) or stem_to_rel.get(Path(key).name)
                if resolved_rel and resolved_rel != rel_path:
                    outgoing[rel_path].add(resolved_rel)
                    incoming[resolved_rel].add(rel_path)

        if fm is not None:
            # Dangling superseded_by
            if fm.superseded_by:
                sup_links = extract_wikilinks(fm.superseded_by)
                sup_target = (
                    sup_links[0] if sup_links else fm.superseded_by
                ).split("#")[0].strip().removesuffix(".md").lower()
                if sup_target not in known_targets and Path(sup_target).name not in known_targets:
                    report.dangling_superseded_by.append((rel_path, fm.superseded_by))

            # Stale active docs
            if fm.status == "active" and fm.doc_type != "moc":
                max_age = STALENESS_DAYS.get(fm.doc_type, DEFAULT_STALE_DAYS)
                age_days = (ref_today - fm.updated).days
                if age_days > max_age:
                    report.stale_notes.append((rel_path, fm.doc_type, age_days))

    # Orphan notes (exclude MOCs and sources)
    for _, _, rel_path in discovered:
        if rel_path.startswith("mocs/"):
            continue
        if not outgoing[rel_path] and not incoming[rel_path]:
            report.orphan_notes.append(rel_path)

    # Stale _inbox/ proposals (>14 days)
    inbox_dir = corpus.write_root / "_inbox"
    if inbox_dir.is_dir():
        cutoff = datetime.combine(ref_today, datetime.min.time(), tzinfo=UTC) - timedelta(
            days=MAX_INBOX_AGE_DAYS
        )
        for prop_file in sorted(inbox_dir.glob("*.md")):
            mtime = datetime.fromtimestamp(prop_file.stat().st_mtime, tz=UTC)
            if mtime < cutoff:
                age = (datetime.combine(ref_today, datetime.min.time(), tzinfo=UTC) - mtime).days
                report.stale_inbox_proposals.append((prop_file.name, age))

    # Index meta alignment check
    if store is not None:
        meta = store.get_meta(corpus.name)
        if meta is None:
            report.index_mismatch.append("Index metadata missing — run `rva index`.")
        else:
            if meta.schema_version != SCHEMA_VERSION:
                report.index_mismatch.append(
                    f"schema_version mismatch: indexed={meta.schema_version} vs current={SCHEMA_VERSION}"
                )
            if meta.chunker_version != CHUNKER_VERSION:
                report.index_mismatch.append(
                    f"chunker_version mismatch: indexed={meta.chunker_version} vs current={CHUNKER_VERSION}"
                )
            if embedder is not None:
                if meta.embed_model != embedder.model_name:
                    report.index_mismatch.append(
                        f"embed_model mismatch: indexed={meta.embed_model} vs current={embedder.model_name}"
                    )
                if meta.embed_model_revision != embedder.model_revision:
                    report.index_mismatch.append(
                        f"embed_model_revision mismatch: indexed={meta.embed_model_revision} vs current={embedder.model_revision}"
                    )

    report_path: Path | None = None
    if write_report:
        report_path = _write_health_markdown(corpus, report, ref_today)
    return report, report_path


def _write_health_markdown(corpus: CorpusProfile, report: HealthReport, today: date) -> Path:
    lines = [
        f"# Salud del Corpus — {report.corpus}",
        "",
        f"Fecha de auditoría: `{today.isoformat()}` · Notas analizadas: **{report.total_notes}** · Incidencias: **{report.issue_count}**",
        "",
        "## Wikilinks rotos",
        *(
            [f"- `{src}` -> `[[{dst}]]`" for src, dst in report.broken_wikilinks]
            or ["- Ninguno."]
        ),
        "",
        "## Notas huérfanas",
        *([f"- `{p}`" for p in report.orphan_notes] or ["- Ninguna."]),
        "",
        "## Frontmatter inválido",
        *(
            [f"- `{p}`: {err}" for p, err in report.invalid_frontmatter]
            or ["- Ninguno."]
        ),
        "",
        "## `superseded_by` apuntando a notas inexistentes",
        *(
            [f"- `{p}` -> `{target}`" for p, target in report.dangling_superseded_by]
            or ["- Ninguno."]
        ),
        "",
        "## Notas activas potencialmente obsoletas",
        *(
            [f"- `{p}` (`{dtype}`, {age} días sin actualizar)" for p, dtype, age in report.stale_notes]
            or ["- Ninguna."]
        ),
        "",
        "## Propuestas en `_inbox/` con más de 14 días",
        *(
            [f"- `{name}` ({age} días pendiente)" for name, age in report.stale_inbox_proposals]
            or ["- Ninguna."]
        ),
        "",
        "## Estado del índice (PostgreSQL + pgvector)",
        *([f"- {msg}" for msg in report.index_mismatch] or ["- Índice sincronizado."]),
        "",
    ]
    target = safe_write_path(corpus.write_root, "mocs", "_salud.md")
    post = frontmatter.Post(
        "\n".join(lines),
        title=f"Salud del Corpus — {report.corpus}",
        date=today.isoformat(),
        updated=today.isoformat(),
        topic="health",
        doc_type="moc",
        status="active",
        reviewed=True,
        provenance="generated",
        trust="trusted",
        generated_by="rva:doctor",
        tags=["moc", "health"],
    )
    target.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")
    return target
