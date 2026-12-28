"""Phase 3 Knowledge Organizer (`organizer.py`).

Deterministic workflow (NOT an autonomous agent) implementing:
1. Topic consolidation (`skills/consolidate-topic/SKILL.md`):
   candidates (hybrid search + doc vector) -> structured ConsolidationDecision
   -> topic note generation -> deterministic validation (citations + schema + 20% deletion guard)
   -> proposal in `_inbox/` (NEVER mutates active notes directly).
2. Consistency & lifecycle checks (`skills/doc-consistency-check/SKILL.md`):
   detects contradictions / updates (`superseded` + `superseded_by`) -> proposals in `_inbox/`.
3. Record metadata extraction (`skills/extract-record-metadata/SKILL.md`):
   incident / rfc / initiative / adr structured extraction + EntityCatalog normalization
   + deterministic validation + secret redaction -> proposal in `_inbox/`.
4. Deterministic MOC generator (`mocs/`) + NumPy k-means taxonomy clustering.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import frontmatter
import numpy as np

from rva.catalog import EntityCatalog, sanitize_and_redact
from rva.config import CorpusProfile
from rva.dedup import DuplicateMatch, detect_duplicates
from rva.embeddings import EmbeddingProvider
from rva.fetcher import safe_write_path, slugify
from rva.llm import LLMClient
from rva.schemas import (
    ConsistencyReport,
    ConsolidationDecision,
    DocType,
    ProposalMetadata,
    parse_doc_frontmatter,
)
from rva.search import HybridSearcher
from rva.skills import SkillRegistry
from rva.storage.base import KnowledgeStore

TOPIC_TEMPLATE = """# {title}

## Resumen
{summary}

## Conceptos clave
{key_concepts}

## Detalle
{detail}

## Comandos / fórmulas / configuraciones
{commands}

## Contradicciones y dudas abiertas
{open_questions}

## Historial
- {today} · Creación inicial · {source_ref}
"""


@dataclass(frozen=True)
class ProposalCreated:
    inbox_path: Path
    metadata: ProposalMetadata


def deletion_guard_triggered(
    existing_body: str,
    proposed_body: str,
    *,
    existing_reviewed: bool,
    max_loss_ratio: float = 0.20,
) -> bool:
    """Flag proposal as `destructive` if it removes >20% of a `reviewed: true` note."""
    if not existing_reviewed:
        return False
    old_len = len(existing_body.strip())
    if old_len == 0:
        return False
    new_len = len(proposed_body.strip())
    loss_ratio = (old_len - new_len) / old_len
    return loss_ratio > max_loss_ratio


def write_proposal_file(
    corpus: CorpusProfile,
    metadata: ProposalMetadata,
    body: str,
    *,
    note_frontmatter: dict[str, Any] | None = None,
) -> ProposalCreated:
    """Persist a reviewable proposal inside `<write_root>/_inbox/YYYYMMDD-HHMM-<slug>.md`."""
    corpus.ensure_write_structure()
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    slug = slugify(metadata.proposal_for or "proposal")
    target = safe_write_path(corpus.write_root, "_inbox", f"{ts}-{slug}.md")
    # Avoid collision if multiple proposals land within the same minute
    counter = 1
    while target.exists():
        target = safe_write_path(corpus.write_root, "_inbox", f"{ts}-{slug}-{counter}.md")
        counter += 1

    fm_dict = dict(note_frontmatter or {})
    fm_dict.update(metadata.model_dump(mode="json"))
    fm_dict["status"] = "draft"
    fm_dict["reviewed"] = False

    post = frontmatter.Post(body, **fm_dict)
    target.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")
    return ProposalCreated(inbox_path=target, metadata=metadata)


class KnowledgeOrganizer:
    """Consolidates sources/briefs/records into evergreen topic notes and proposals in `_inbox/`."""

    def __init__(
        self,
        corpus: CorpusProfile,
        store: KnowledgeStore,
        embedder: EmbeddingProvider,
        *,
        llm: LLMClient | None = None,
        skills: SkillRegistry | None = None,
        catalog: EntityCatalog | None = None,
        model: str | None = None,
    ) -> None:
        self.corpus = corpus
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.skills = skills
        self.catalog = catalog or EntityCatalog.from_yaml(corpus.catalog_path)
        self.model = model
        self.searcher = HybridSearcher(corpus.name, store, embedder)

    def _skill_prompt(self, name: str, fallback: str) -> str:
        if self.skills is not None:
            try:
                return self.skills.load_skill(name).render_full()
            except KeyError:
                pass
        return fallback

    def find_topic_candidates(self, title: str, text: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve up to 5 candidate existing topic notes via hybrid search + doc vector cosine."""
        hits = self.searcher.search(
            f"{title}\n{text[:600]}",
            mode="hybrid",
            doc_type="topic",
            top_k=top_k,
        )
        candidates: dict[str, dict[str, Any]] = {}
        for h in hits:
            if h.rel_path not in candidates:
                candidates[h.rel_path] = {
                    "rel_path": h.rel_path,
                    "title": h.title,
                    "topic": h.topic,
                    "hybrid_score": h.score,
                    "excerpt": h.text[:400],
                }

        # Supplement with document-level vector similarity
        topic_vecs = self.store.get_document_embeddings(
            self.corpus.name, doc_type="topic", status="active"
        )
        if topic_vecs:
            q_vec = self.embedder.embed_query(f"{title} {text[:1200]}")
            for rel_path, d_vec in topic_vecs.items():
                cos = float(np.dot(q_vec, d_vec))
                if rel_path in candidates:
                    candidates[rel_path]["doc_cosine"] = round(cos, 4)
                elif cos >= 0.45:
                    candidates[rel_path] = {
                        "rel_path": rel_path,
                        "title": Path(rel_path).stem,
                        "topic": "",
                        "hybrid_score": 0.0,
                        "doc_cosine": round(cos, 4),
                        "excerpt": "",
                    }

        ordered = sorted(
            candidates.values(),
            key=lambda c: -(c.get("hybrid_score", 0.0) + c.get("doc_cosine", 0.0)),
        )
        return ordered[:top_k]

    def consolidate_document(
        self,
        source_rel_path: str,
        title: str,
        body: str,
        *,
        topic: str = "general",
    ) -> ProposalCreated | None:
        """Run the consolidation workflow for a single new source or brief."""
        if self.llm is None:
            raise RuntimeError("consolidate_document requires an LLMClient.")

        candidates = self.find_topic_candidates(title, body, top_k=5)
        system = self._skill_prompt(
            "consolidate-topic",
            "Decide whether this document should create a new topic (`new_topic`), update an "
            "existing topic (`update_topic`), or remain only a raw source (`keep_as_source`).",
        )
        decision_prompt = (
            f"New document: {source_rel_path}\nTitle: {title}\nTopic hint: {topic}\n\n"
            f"Excerpt:\n{body[:3000]}\n\n"
            f"Existing candidate topics:\n{json.dumps(candidates, ensure_ascii=False, indent=2)}"
        )
        decision, resp = self.llm.generate_structured(
            system=system,
            prompt=decision_prompt,
            schema=ConsolidationDecision,
            model=self.model,
            component="organizer_decide",
        )
        if decision.action == "keep_as_source":
            return None

        existing_body = ""
        existing_reviewed = False
        if decision.action == "update_topic" and decision.target_topic:
            target_rel = decision.target_topic
            existing_file = self.corpus.write_root / target_rel
            if existing_file.is_file():
                existing_post = frontmatter.load(existing_file)
                existing_body = existing_post.content
                existing_reviewed = bool(existing_post.metadata.get("reviewed", False))
            prop_type = "update_note"
        else:
            slug = slugify(decision.proposed_slug or title)
            target_rel = f"topics/{slug}.md"
            prop_type = "new_note"

        gen_prompt = (
            f"Action: {decision.action}\nTarget: {target_rel}\n"
            f"Source ref: [[{source_rel_path.removesuffix('.md')}]]\n"
            f"Existing topic body (empty if new):\n{existing_body[:6000]}\n\n"
            f"New evidence from {source_rel_path}:\n{body[:6000]}\n\n"
            "Write the complete updated evergreen topic note following the fixed template "
            "(## Resumen, ## Conceptos clave, ## Detalle, ## Comandos / fórmulas / configuraciones, "
            "## Contradicciones y dudas abiertas, ## Historial) with footnote citations [^n]."
        )
        gen_resp = self.llm.generate_text(
            system=system,
            messages=[{"role": "user", "content": gen_prompt}],
            model=self.model,
            component="organizer_generate",
        )
        proposed_body = gen_resp.text.strip() + "\n"
        is_destructive = deletion_guard_triggered(
            existing_body,
            proposed_body,
            existing_reviewed=existing_reviewed,
        )

        prop_meta = ProposalMetadata(
            proposal_type=prop_type,
            proposal_for=target_rel,
            rationale=decision.rationale,
            confidence=decision.confidence,
            generated_by=f"skill:consolidate-topic@v1 / model:{resp.model or 'unknown'}",
            destructive=is_destructive,
            source_refs=[source_rel_path],
        )
        canonical_topic = self.catalog.normalize(topic)
        note_fm = {
            "title": title,
            "topic": canonical_topic,
            "doc_type": "topic",
            "provenance": "generated",
            "trust": "untrusted",
            "sources": [f"[[{source_rel_path.removesuffix('.md')}]]"],
        }
        return write_proposal_file(self.corpus, prop_meta, proposed_body, note_frontmatter=note_fm)

    def check_consistency(
        self,
        new_rel_path: str,
        new_body: str,
        *,
        top_k: int = 5,
    ) -> list[ProposalCreated]:
        """Detect contradictions and superseded notes via `doc-consistency-check` Skill."""
        if self.llm is None:
            raise RuntimeError("check_consistency requires an LLMClient.")

        related_hits = self.searcher.search(new_body[:800], mode="hybrid", top_k=top_k)
        related_context = [
            {
                "rel_path": h.rel_path,
                "title": h.title,
                "status": h.status,
                "excerpt": h.text[:800],
            }
            for h in related_hits
            if h.rel_path != new_rel_path
        ]
        if not related_context:
            return []

        system = self._skill_prompt(
            "doc-consistency-check",
            "Compare the new document against existing active documents. Identify contradictions, "
            "updates that supersede an older document, or refinements.",
        )
        prompt = (
            f"New document ({new_rel_path}):\n{new_body[:4000]}\n\n"
            f"Existing active documents:\n{json.dumps(related_context, ensure_ascii=False, indent=2)}"
        )
        report, resp = self.llm.generate_structured(
            system=system,
            prompt=prompt,
            schema=ConsistencyReport,
            model=self.model,
            component="organizer_consistency",
        )
        created: list[ProposalCreated] = []
        for f in report.findings:
            if f.kind == "update" or f.suggested_status == "superseded":
                meta = ProposalMetadata(
                    proposal_type="status_change",
                    proposal_for=f.existing_ref,
                    rationale=f.rationale or f"Superseded by {new_rel_path}: {f.new_claim}",
                    generated_by=f"skill:doc-consistency-check@v1 / model:{resp.model or 'unknown'}",
                    target_status="superseded",
                    superseded_by=f"[[{new_rel_path.removesuffix('.md')}]]",
                )
                body = (
                    f"## Cambio de vigencia propuesto\n\n"
                    f"- Nota afectada: `{f.existing_ref}`\n"
                    f"- Nuevo estado: `superseded`\n"
                    f"- Sustituida por: `[[{new_rel_path.removesuffix('.md')}]]`\n"
                    f"- Afirmación anterior: {f.existing_claim}\n"
                    f"- Afirmación nueva: {f.new_claim}\n"
                )
                created.append(write_proposal_file(self.corpus, meta, body))
            elif f.kind == "contradiction":
                meta = ProposalMetadata(
                    proposal_type="update_note",
                    proposal_for=f.existing_ref,
                    rationale=f"Contradiction detected with {new_rel_path}: {f.rationale}",
                    generated_by=f"skill:doc-consistency-check@v1 / model:{resp.model or 'unknown'}",
                )
                body = (
                    f"## Contradicción detectada\n\n"
                    f"- Existente (`{f.existing_ref}`): {f.existing_claim}\n"
                    f"- Nueva (`{new_rel_path}`): {f.new_claim}\n"
                    f"- Motivo: {f.rationale}\n"
                )
                created.append(write_proposal_file(self.corpus, meta, body))
        return created

    def extract_record_metadata(
        self,
        raw_text: str,
        doc_type: DocType,
        *,
        source_slug: str,
        topic: str = "records",
    ) -> ProposalCreated:
        """Extract structured metadata for `incident`, `rfc`, `adr`, or `initiative` into `_inbox/`."""
        if self.llm is None:
            raise RuntimeError("extract_record_metadata requires an LLMClient.")
        from rva.schemas import IncidentFrontmatter, InitiativeFrontmatter, RfcFrontmatter

        schema_map = {
            "incident": IncidentFrontmatter,
            "rfc": RfcFrontmatter,
            "adr": RfcFrontmatter,
            "initiative": InitiativeFrontmatter,
        }
        schema_cls = schema_map.get(doc_type)
        if schema_cls is None:
            raise ValueError(f"Unsupported record extraction doc_type: {doc_type!r}")

        redaction = sanitize_and_redact(raw_text)
        system = self._skill_prompt(
            "extract-record-metadata",
            f"Extract strictly structured {doc_type} frontmatter fields from the provided document.",
        )
        extracted, resp = self.llm.generate_structured(
            system=system,
            prompt=f"Extract {doc_type} metadata from:\n\n{redaction.cleaned_text[:8000]}",
            schema=schema_cls,
            model=self.model,
            component="organizer_extract_record",
        )
        # Normalize canonical service / technique names via catalog
        data = extracted.model_dump(mode="json")
        if "services" in data and isinstance(data["services"], list):
            data["services"] = self.catalog.normalize_list(data["services"])
        data["doc_type"] = doc_type
        data["topic"] = data.get("topic") or topic
        data["status"] = "draft"
        data["reviewed"] = False
        data["provenance"] = "imported"
        data["trust"] = "untrusted"
        # Re-validate via Pydantic contract after normalization (checks resolved_at >= started_at, etc.)
        validated = parse_doc_frontmatter(data, f"records/{doc_type}s/{source_slug}.md", redaction.cleaned_text)

        target_rel = f"records/{doc_type}s/{slugify(source_slug)}.md"
        meta = ProposalMetadata(
            proposal_type="metadata_extract",
            proposal_for=target_rel,
            rationale=(
                f"Extracted {doc_type} metadata"
                + (
                    f" (redacted sensitive patterns: {redaction.findings})"
                    if redaction.had_sensitive_data
                    else ""
                )
            ),
            generated_by=f"skill:extract-record-metadata@v1 / model:{resp.model or 'unknown'}",
        )
        return write_proposal_file(
            self.corpus,
            meta,
            redaction.cleaned_text,
            note_frontmatter=validated.model_dump(mode="json"),
        )

    def propose_duplicates(
        self,
        documents: dict[str, str],
        *,
        minhash_threshold: float = 0.55,
        semantic_threshold: float = 0.88,
    ) -> list[tuple[DuplicateMatch, ProposalCreated]]:
        """Run 3-tier duplicate detection and emit `duplicate_of` proposals in `_inbox/`."""
        doc_vecs = self.store.get_document_embeddings(self.corpus.name, status="active")
        dups = detect_duplicates(
            documents,
            embeddings=doc_vecs,
            minhash_threshold=minhash_threshold,
            semantic_threshold=semantic_threshold,
        )
        created: list[tuple[DuplicateMatch, ProposalCreated]] = []
        for match in dups:
            meta = ProposalMetadata(
                proposal_type="duplicate_of",
                proposal_for=match.source_b,
                rationale=f"Detected {match.tier} duplicate of {match.source_a} (score={match.score})",
                confidence=min(1.0, match.score),
                generated_by=f"rva:dedup:{match.tier}",
                target_status="deprecated",
                duplicate_of=match.source_a,
            )
            body = (
                f"## Duplicado detectado ({match.tier})\n\n"
                f"- Documento principal sugerido: `[[{match.source_a.removesuffix('.md')}]]`\n"
                f"- Posible duplicado: `[[{match.source_b.removesuffix('.md')}]]`\n"
                f"- Similitud: `{match.score}`\n"
            )
            prop = write_proposal_file(self.corpus, meta, body)
            created.append((match, prop))
        return created


def generate_mocs(corpus: CorpusProfile, store: KnowledgeStore) -> list[Path]:
    """Deterministically generate Maps of Content (`mocs/`) grouped by topic and doc_type."""
    corpus.ensure_write_structure()
    docs = [d for d in store.list_documents(corpus.name) if d["status"] == "active"]
    today = datetime.now(UTC).date().isoformat()
    generated_paths: list[Path] = []

    by_topic: dict[str, list[dict[str, Any]]] = {}
    for d in docs:
        if d["doc_type"] == "moc":
            continue
        by_topic.setdefault(d["topic"] or "general", []).append(d)

    # Master index MOC
    master_lines = [
        f"# Índice Maestro — {corpus.name}",
        "",
        f"Generado automáticamente el {today} ({len(docs)} documentos activos).",
        "",
        "## Temas",
        "",
    ]
    for topic in sorted(by_topic):
        topic_slug = slugify(topic)
        master_lines.append(f"- [[mocs/{topic_slug}|{topic}]] ({len(by_topic[topic])} notas)")

        # Per-topic MOC
        t_lines = [f"# MOC: {topic}", ""]
        by_type: dict[str, list[dict[str, Any]]] = {}
        for d in by_topic[topic]:
            by_type.setdefault(d["doc_type"], []).append(d)
        for dtype in sorted(by_type):
            t_lines.append(f"## {dtype}")
            t_lines.append("")
            for item in sorted(by_type[dtype], key=lambda x: x["rel_path"]):
                link = item["rel_path"].removesuffix(".md")
                t_lines.append(f"- [[{link}|{item['title']}]] (`{item['updated']}`)")
            t_lines.append("")

        topic_moc = safe_write_path(corpus.write_root, "mocs", f"{topic_slug}.md")
        post = frontmatter.Post(
            "\n".join(t_lines),
            title=f"MOC: {topic}",
            date=today,
            updated=today,
            topic=topic,
            doc_type="moc",
            status="active",
            reviewed=True,
            provenance="generated",
            trust="trusted",
            generated_by="rva:moc-generator",
            tags=["moc", topic_slug],
        )
        topic_moc.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")
        generated_paths.append(topic_moc)

    master_moc = safe_write_path(corpus.write_root, "mocs", "index.md")
    master_post = frontmatter.Post(
        "\n".join(master_lines) + "\n",
        title=f"Índice Maestro — {corpus.name}",
        date=today,
        updated=today,
        topic="index",
        doc_type="moc",
        status="active",
        reviewed=True,
        provenance="generated",
        trust="trusted",
        generated_by="rva:moc-generator",
        tags=["moc"],
    )
    master_moc.write_text(frontmatter.dumps(master_post) + "\n", encoding="utf-8")
    generated_paths.append(master_moc)
    return generated_paths


def suggest_taxonomy_clusters(
    doc_embeddings: dict[str, np.ndarray],
    *,
    k: int = 3,
    max_iter: int = 25,
    seed: int = 42,
) -> dict[int, list[str]]:
    """Lightweight k-means clustering in pure NumPy to suggest new topic clusters."""
    paths = sorted(doc_embeddings)
    n = len(paths)
    if n == 0:
        return {}
    k = max(1, min(k, n))
    mat = np.vstack([doc_embeddings[p] for p in paths]).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    mat = mat / norms

    rng = np.random.default_rng(seed)
    centroid_idx = rng.choice(n, size=k, replace=False)
    centroids = mat[centroid_idx].copy()
    labels = np.zeros(n, dtype=int)

    for _ in range(max_iter):
        sims = mat @ centroids.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            members = mat[labels == c]
            if len(members) > 0:
                mean = np.mean(members, axis=0)
                norm = float(np.linalg.norm(mean))
                centroids[c] = mean / norm if norm > 0 else mean

    clusters: dict[int, list[str]] = {}
    for idx, label in enumerate(labels.tolist()):
        clusters.setdefault(label, []).append(paths[idx])
    return clusters
