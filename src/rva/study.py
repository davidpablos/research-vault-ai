"""Deep atomic study-pack generator (`study.py`, `rva study-pack`).

Uses the portable `skills/deep-study-series/SKILL.md` to decompose a broad subject, course,
or ingested PDF into:
1. One overview map proposal (`topics/<series_slug>-mapa.md`) with a Mermaid learning graph.
2. N atomic deep-dive note proposals (`topics/<series_slug>/<block_slug>.md`), each checked
   by a deterministic pedagogical depth validator (`validate_study_note_depth`) to ensure
   worked examples, formal derivations, pitfalls, and foldable self-check exercises are present.

All outputs enter `<write_root>/_inbox/` as reviewable drafts (`reviewed: false`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import frontmatter

from rva.catalog import EntityCatalog
from rva.config import CorpusProfile
from rva.fetcher import sanitize_markdown_blocks, slugify
from rva.ingest import ingest_target
from rva.llm import LLMClient
from rva.organizer import ProposalCreated, write_proposal_file
from rva.schemas import DocType, ProposalMetadata, StudySeriesPlan
from rva.skills import SkillRegistry

MIN_STUDY_NOTE_CHARS = 900

_REQUIRED_PEDAGOGICAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("intuition_section", re.compile(r"^##\s+.*(intuici[oó]n|conceptual|mental)", re.I | re.M)),
    ("formal_section", re.compile(r"^##\s+.*(formal|derivaci[oó]n|teor|definici[oó]n)", re.I | re.M)),
    ("worked_example", re.compile(r"^##\s+.*(ejemplo|worked|resuelto)", re.I | re.M)),
    ("pitfalls_section", re.compile(r"^##\s+.*(errores|matices|trampas|pitfalls)", re.I | re.M)),
    ("exercises_section", re.compile(r"^##\s+.*(ejercicios|autoevaluaci[oó]n|pr[aá]ctica)", re.I | re.M)),
    ("foldable_solution", re.compile(r">\s*\[!faq\]-", re.I)),
]


@dataclass(frozen=True)
class DepthCheckResult:
    passed: bool
    char_count: int
    missing: list[str] = field(default_factory=list)


@dataclass
class StudyPackResult:
    plan: StudySeriesPlan
    overview_proposal: ProposalCreated
    block_proposals: list[ProposalCreated]
    depth_checks: dict[str, DepthCheckResult]


def validate_study_note_depth(
    markdown: str,
    *,
    min_chars: int = MIN_STUDY_NOTE_CHARS,
) -> DepthCheckResult:
    """Deterministically verify that a study note meets the pedagogical depth contract."""
    missing: list[str] = []
    length = len(markdown.strip())
    if length < min_chars:
        missing.append(f"too_short ({length} < {min_chars} chars)")
    for label, pattern in _REQUIRED_PEDAGOGICAL_PATTERNS:
        if not pattern.search(markdown):
            missing.append(label)
    return DepthCheckResult(passed=not missing, char_count=length, missing=missing)


def _render_overview_markdown(
    plan: StudySeriesPlan,
    series_slug: str,
    source_ref: str | None = None,
) -> str:
    """Build the overview map linking all atomic blocks with a Mermaid learning graph."""
    lines = [
        f"# {plan.series_title} — Mapa de Estudio",
        "",
        "## Resumen",
        "",
        plan.overview_summary.strip(),
        "",
        "## Mapa conceptual de la serie",
        "",
        "```mermaid",
        "flowchart TD",
    ]
    node_ids: dict[str, str] = {}
    for idx, blk in enumerate(plan.blocks, start=1):
        nid = f"B{idx}"
        node_ids[blk.slug] = nid
        safe_title = blk.title.replace('"', "'")
        lines.append(f'    {nid}["{idx}. {safe_title}"]')
    for idx, blk in enumerate(plan.blocks, start=1):
        nid = f"B{idx}"
        if blk.prerequisites:
            for pre in blk.prerequisites:
                if pre in node_ids:
                    lines.append(f"    {node_ids[pre]} --> {nid}")
        elif idx > 1:
            lines.append(f"    B{idx - 1} --> {nid}")
    lines.extend(["```", "", "## Bloques de estudio en profundidad", ""])

    for idx, blk in enumerate(plan.blocks, start=1):
        target_link = f"topics/{series_slug}/{slugify(blk.slug)}"
        concepts = ", ".join(blk.key_concepts[:5])
        lines.append(f"{idx}. [[{target_link}|{blk.title}]] — *{blk.scope}* ({concepts})")

    if source_ref:
        lines.extend(["", "## Fuente base", "", f"- [[{source_ref}]]"])

    return "\n".join(lines) + "\n"


async def generate_study_pack(
    subject: str,
    corpus: CorpusProfile,
    llm: LLMClient,
    *,
    topic: str = "general",
    doc_type: DocType = "math-note",
    source_target: str | None = None,
    num_blocks: int = 5,
    skills: SkillRegistry | None = None,
    catalog: EntityCatalog | None = None,
    fast_model: str | None = None,
    synthesis_model: str | None = None,
) -> StudyPackResult:
    """Generate 1 overview map + N atomic deep-dive study note proposals in `_inbox/`."""
    corpus.ensure_write_structure()
    cat = catalog or EntityCatalog.from_yaml(corpus.catalog_path)
    canonical_topic = cat.normalize(topic)

    source_ref: str | None = None
    source_excerpt = ""
    if source_target:
        src_path = await ingest_target(source_target, corpus, topic=canonical_topic)
        source_ref = f"sources/{src_path.stem}"
        source_excerpt = frontmatter.load(src_path).content[:12_000]

    skill_prompt = (
        skills.load_skill("deep-study-series").render_full()
        if skills and any(s.name == "deep-study-series" for s in skills.list_summaries())
        else "Decompose the subject into 3-6 atomic deep-dive study notes with worked examples and exercises."
    )

    plan_prompt = (
        f"Subject: {subject}\n"
        f"Canonical topic: {canonical_topic}\n"
        f"Target doc_type: {doc_type}\n"
        f"Target number of atomic blocks: {max(2, min(num_blocks, 8))}\n"
        + (f"\nReference source excerpt:\n{source_excerpt}\n" if source_excerpt else "")
    )
    plan, plan_resp = llm.generate_structured(
        system=skill_prompt,
        prompt=plan_prompt,
        schema=StudySeriesPlan,
        model=fast_model,
        component="study_pack_planner",
    )
    plan = plan.model_copy(update={"topic": cat.normalize(plan.topic or canonical_topic), "doc_type": doc_type})

    series_slug = slugify(plan.series_title)
    overview_rel = f"topics/{series_slug}/00-mapa-{series_slug}.md"
    overview_body = _render_overview_markdown(plan, series_slug, source_ref=source_ref)
    overview_prop = write_proposal_file(
        corpus,
        ProposalMetadata(
            proposal_type="new_note",
            proposal_for=overview_rel,
            rationale=f"Overview map for deep study series: {plan.series_title}",
            generated_by=f"skill:deep-study-series@v1 / model:{plan_resp.model or 'unknown'}",
            source_refs=[f"{source_ref}.md"] if source_ref else [],
        ),
        overview_body,
        note_frontmatter={
            "title": f"{plan.series_title} — Mapa de Estudio",
            "topic": plan.topic,
            "doc_type": "moc",
            "provenance": "generated",
            "trust": "untrusted",
            "tags": [plan.topic, "study-pack", "moc"],
        },
    )

    sibling_links = [
        {"slug": slugify(b.slug), "title": b.title, "path": f"topics/{series_slug}/{slugify(b.slug)}"}
        for b in plan.blocks
    ]

    block_proposals: list[ProposalCreated] = []
    depth_checks: dict[str, DepthCheckResult] = {}

    for idx, blk in enumerate(plan.blocks, start=1):
        blk_slug = slugify(blk.slug)
        target_rel = f"topics/{series_slug}/{blk_slug}.md"
        gen_prompt = (
            f"Series: {plan.series_title} (Block {idx}/{len(plan.blocks)})\n"
            f"Block title: {blk.title}\n"
            f"Scope: {blk.scope}\n"
            f"Key concepts: {json.dumps(blk.key_concepts, ensure_ascii=False)}\n"
            f"Overview map wikilink: [[{overview_rel.removesuffix('.md')}|Mapa de la serie]]\n"
            f"Sibling notes: {json.dumps(sibling_links, ensure_ascii=False)}\n"
            + (f"\nSource grounding:\n{source_excerpt[:6000]}\n" if source_excerpt else "")
            + "\nWrite the FULL atomic deep-dive note in Spanish strictly following every required "
            "section in `deep-study-series`: Intuición geométrica / conceptual, Desarrollo formal y "
            "derivación (LaTeX), Ejemplo numérico resuelto paso a paso, Errores frecuentes y matices, "
            "Conexión práctica, Ejercicios de autoevaluación (al menos 2 con `> [!faq]- Solución`), "
            "y Enlaces relacionados."
        )
        resp = llm.generate_text(
            system=skill_prompt,
            messages=[{"role": "user", "content": gen_prompt}],
            model=synthesis_model or fast_model,
            max_output_tokens=4096,
            component="study_pack_block",
        )
        body = sanitize_markdown_blocks(resp.text.strip())
        check = validate_study_note_depth(body)
        depth_checks[blk_slug] = check

        rationale = (
            f"Atomic deep-dive study note ({blk.scope})"
            if check.passed
            else f"Atomic study note ({blk.scope}) — depth warnings: {', '.join(check.missing)}"
        )
        prop = write_proposal_file(
            corpus,
            ProposalMetadata(
                proposal_type="new_note",
                proposal_for=target_rel,
                rationale=rationale,
                confidence=0.9 if check.passed else 0.65,
                generated_by=f"skill:deep-study-series@v1 / model:{resp.model or 'unknown'}",
                source_refs=[f"{source_ref}.md"] if source_ref else [],
            ),
            body,
            note_frontmatter={
                "title": blk.title,
                "topic": plan.topic,
                "doc_type": plan.doc_type,
                "provenance": "generated",
                "trust": "untrusted",
                "related": [f"[[{overview_rel.removesuffix('.md')}]]"],
                "tags": [plan.topic, "study-pack", plan.doc_type],
            },
        )
        block_proposals.append(prop)

    return StudyPackResult(
        plan=plan,
        overview_proposal=overview_prop,
        block_proposals=block_proposals,
        depth_checks=depth_checks,
    )
