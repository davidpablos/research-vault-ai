"""Tests for Phase 3: 3-tier dedup, entity catalog, organizer, review, MOCs, clustering, doctor."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import frontmatter
import numpy as np

from rva.catalog import EntityCatalog, sanitize_and_redact
from rva.config import CorpusProfile
from rva.dedup import MinHashLSH, calibrate_threshold, detect_duplicates
from rva.doctor import run_doctor
from rva.embeddings import HashEmbeddingProvider
from rva.index import CorpusIndexer
from rva.llm import LLMResponse
from rva.organizer import (
    KnowledgeOrganizer,
    deletion_guard_triggered,
    generate_mocs,
    suggest_taxonomy_clusters,
)
from rva.review import (
    acceptance_rate_from_log,
    apply_proposal,
    list_pending_proposals,
    reject_proposal,
    render_proposal_diff,
)
from rva.schemas import ConsistencyFinding, ConsistencyReport, ConsolidationDecision
from rva.storage.postgres import PostgresStore


def test_three_tier_dedup_and_calibration() -> None:
    text_a = (
        "Btrfs copy on write filesystem supports transparent zstd compression with "
        "mount compress zstd level 3 and instant read only subvolume snapshots."
    )
    text_near = (
        "Btrfs copy on write filesystem supports transparent zstd compression with "
        "mount compress zstd level 3 and instant read only subvolume snapshots daily."
    )
    text_diff = "Kerberoasting extracts TGS service tickets using impacket GetUserSPNs."

    lsh = MinHashLSH(num_perm=128, bands=16, shingle_k=3)
    lsh.add("a.md", text_a)
    hits = lsh.query(text_near, threshold=0.5)
    assert hits and hits[0][0] == "a.md"
    assert lsh.query(text_diff, threshold=0.5) == []

    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.99, 0.14, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    dups = detect_duplicates(
        {
            "exact1.md": text_a,
            "exact2.md": text_a,
            "near.md": text_near,
            "sem1.md": "Unique text one about vectors",
            "sem2.md": "Different words same vector space",
            "other.md": text_diff,
        },
        embeddings={"sem1.md": v1, "sem2.md": v2, "other.md": v3},
        minhash_threshold=0.5,
        semantic_threshold=0.9,
    )
    tiers = {(d.source_a, d.source_b): d.tier for d in dups}
    assert tiers[("exact1.md", "exact2.md")] == "exact"
    assert tiers[("sem1.md", "sem2.md")] == "semantic"
    assert any(d.tier == "near_minhash" for d in dups)

    cal = calibrate_threshold([(0.95, True), (0.80, True), (0.30, False), (0.20, False)], [0.5, 0.9])
    assert cal[0]["f1"] == 1.0


def test_entity_catalog_redaction_deletion_guard_and_clustering() -> None:
    cat = EntityCatalog.from_yaml("catalog/work.yaml")
    assert cat.normalize_list(["pricing-api", "pricing", "auth-engine"]) == [
        "svc-pricing-api",
        "svc-auth-engine",
    ]
    cpts_cat = EntityCatalog.from_yaml("catalog/cpts.yaml")
    assert cpts_cat.normalize("kerberoasting") == "T1558.003 (Kerberoasting)"

    raw = (
        "Incident log:\n"
        "AKIAIOSFODNN7EXAMPLE leaked by alice@corp.example.com\n"
        "ok\n"
        "thanks\n"
    )
    redacted = sanitize_and_redact(raw)
    assert redacted.had_sensitive_data is True
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted.cleaned_text
    assert "alice@corp.example.com" not in redacted.cleaned_text
    assert "\nok\n" not in redacted.cleaned_text

    assert deletion_guard_triggered("a" * 1000, "short", existing_reviewed=True) is True
    assert deletion_guard_triggered("a" * 1000, "short", existing_reviewed=False) is False

    clusters = suggest_taxonomy_clusters(
        {
            "a.md": np.array([1.0, 0.0], dtype=np.float32),
            "b.md": np.array([0.99, 0.1], dtype=np.float32),
            "c.md": np.array([0.0, 1.0], dtype=np.float32),
        },
        k=2,
    )
    assert sum(len(v) for v in clusters.values()) == 3


class _FakeOrganizerLLM:
    def generate_text(self, **kwargs: Any) -> LLMResponse:
        return LLMResponse(text="# Shortened Topic\n\n## Resumen\nTiny summary.", model="fake-llm")

    def generate_structured(self, *, schema, **kwargs: Any):
        if schema is ConsolidationDecision:
            return (
                ConsolidationDecision(
                    action="update_topic",
                    target_topic="topics/btrfs.md",
                    rationale="Updates existing Btrfs evergreen note.",
                    confidence=0.92,
                ),
                LLMResponse(text="{}", model="fake-llm"),
            )
        if schema is ConsistencyReport:
            return (
                ConsistencyReport(
                    findings=[
                        ConsistencyFinding(
                            new_claim="Use pgvector in PostgreSQL 17",
                            existing_claim="Use legacy flat files",
                            existing_ref="records/rfcs/rfc-004.md",
                            kind="update",
                            suggested_status="superseded",
                            rationale="RFC-012 replaces RFC-004",
                        )
                    ]
                ),
                LLMResponse(text="{}", model="fake-llm"),
            )
        raise AssertionError(schema)


def test_organizer_review_mocs_and_doctor_with_postgres(
    tmp_path: Path,
    pg_corpus_and_store: tuple[str, PostgresStore],
) -> None:
    corpus_name, store = pg_corpus_and_store
    write_root = tmp_path / "vault"
    corpus = CorpusProfile(
        name=corpus_name,
        write_root=write_root,
        read_roots=(),
        state_dir=tmp_path / "state",
        database_url=store.database_url,
        embed_model="hash-ngram-384",
    )
    corpus.ensure_write_structure()

    long_body = "# Btrfs\n\n" + ("Detailed reviewed Btrfs documentation line.\n" * 40)
    (write_root / "topics" / "btrfs.md").write_text(
        frontmatter.dumps(
            frontmatter.Post(
                long_body,
                title="Btrfs",
                date="2024-01-01",
                updated="2024-01-01",
                topic="linux",
                doc_type="topic",
                status="active",
                reviewed=True,
                provenance="own",
                trust="trusted",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    (write_root / "records" / "rfcs").mkdir(parents=True, exist_ok=True)
    (write_root / "records" / "rfcs" / "rfc-004.md").write_text(
        frontmatter.dumps(
            frontmatter.Post(
                "# RFC 004\nSee [[non-existent-note]].\n",
                title="RFC-004",
                date="2025-01-01",
                updated="2025-01-01",
                topic="arch",
                doc_type="rfc",
                status="active",
                superseded_by="[[missing-rfc]]",
                reviewed=True,
                provenance="own",
                trust="trusted",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    embedder = HashEmbeddingProvider(dim=384)
    CorpusIndexer(corpus, store, embedder).index()

    org = KnowledgeOrganizer(corpus, store, embedder, llm=_FakeOrganizerLLM())

    # 1. Consolidation -> writes to _inbox/ and flags destructive=True (>20% loss on reviewed note)
    prop = org.consolidate_document("sources/btrfs-web.md", "Btrfs", "New zstd info", topic="linux")
    assert prop is not None
    assert prop.metadata.destructive is True
    assert prop.inbox_path.parent.name == "_inbox"

    # 2. Consistency check -> proposes superseded in _inbox/
    cons_props = org.check_consistency("records/rfcs/rfc-012.md", "Use pgvector in PostgreSQL 17")
    assert len(cons_props) == 1
    assert cons_props[0].metadata.target_status == "superseded"

    # 3. Review queue: diff, reject destructive update, accept superseded status change
    pending = list_pending_proposals(corpus)
    assert len(pending) == 2
    diff_str = render_proposal_diff(corpus, pending[0])
    assert "--- a/" in diff_str

    update_prop = next(p for p in pending if p.proposal_type == "update_note")
    status_prop = next(p for p in pending if p.proposal_type == "status_change")
    reject_proposal(corpus, update_prop, reason="Too destructive")
    apply_proposal(corpus, status_prop, edited=False)

    stats = acceptance_rate_from_log(corpus)
    assert stats["total"] == 2
    assert stats["accepted"] == 1
    assert stats["rejected"] == 1
    assert stats["clean_acceptance_rate"] == 50.0

    rfc_after = frontmatter.load(write_root / "records" / "rfcs" / "rfc-004.md")
    assert rfc_after.metadata["status"] == "superseded"
    assert rfc_after.metadata["reviewed"] is True

    # 4. Deterministic MOCs + k-means clustering from PostgreSQL AVG(embedding)
    moc_paths = generate_mocs(corpus, store)
    assert any(p.name == "index.md" for p in moc_paths)
    clusters = suggest_taxonomy_clusters(store.get_document_embeddings(corpus.name), k=2)
    assert sum(len(v) for v in clusters.values()) == 2

    # 5. Doctor health audit against PostgreSQL metadata
    report, salud_path = run_doctor(corpus, store=store, embedder=embedder, today=date(2026, 12, 28))
    assert salud_path is not None and salud_path.is_file()
    assert any(dst == "non-existent-note" for _, dst in report.broken_wikilinks)
    assert any(p == "topics/btrfs.md" for p, _, _ in report.stale_notes)
