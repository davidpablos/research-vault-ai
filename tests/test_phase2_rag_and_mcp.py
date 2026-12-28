"""Tests for Phase 2: structural chunker, PostgreSQL + pgvector hybrid RAG, records, grep, and MCP."""

from __future__ import annotations

from pathlib import Path

import pytest
from pgvector import Vector
from starlette.testclient import TestClient

from rva.chunker import chunk_markdown, extract_wikilinks, normalize_obsidian_for_index
from rva.config import CorpusProfile
from rva.embeddings import HashEmbeddingProvider
from rva.index import CorpusIndexer
from rva.mcp_server import build_secure_http_app, create_mcp_server
from rva.records import SandboxPathError, grep_corpus, query_records, read_corpus_source
from rva.search import HybridSearcher, format_hit_for_llm, reciprocal_rank_fusion
from rva.storage.base import SearchHit
from rva.storage.postgres import (
    PostgresStore,
    build_postgres_schema_ddl,
    build_query_records_sql,
    build_safe_or_tsquery,
    to_numpy_vector,
)


def test_chunker_preserves_atomic_blocks_and_line_numbers() -> None:
    md = (
        "# Heading One\n\n"
        "Intro with [[target-note|Custom Alias]] and ![[diagram.png]].\n\n"
        "```bash\n"
        + "\n".join(f"echo line {i}" for i in range(40))
        + "\n```\n\n"
        "## Math Section\n\n"
        "$$\n\\int_a^b f(x)\\,dx = F(b) - F(a)\n$$\n\n"
        "> [!warning] Callout\n"
        "> Never split this callout.\n\n"
        "| Col A | Col B |\n| :--- | :--- |\n| val1 | val2 |\n"
    )
    chunks = chunk_markdown(
        md,
        title="Test Doc",
        doc_type="math-note",
        body_start_line=10,
        target_chars=300,
        max_chars=400,
    )
    assert len(chunks) >= 2
    assert chunks[0].start_line == 10
    assert "Documento: Test Doc | Tipo: math-note | Sección: Heading One" in chunks[0].indexed_text
    assert "Documento: Test Doc" not in chunks[0].text
    # Atomic fenced code block stays intact inside a single chunk
    code_chunks = [c for c in chunks if "echo line 0" in c.text]
    assert len(code_chunks) == 1
    assert "echo line 39" in code_chunks[0].text
    # Atomic LaTeX block stays intact
    math_chunks = [c for c in chunks if "\\int_a^b" in c.text]
    assert len(math_chunks) == 1
    assert math_chunks[0].text.count("$$") == 2
    # Wikilink extraction & normalization
    assert extract_wikilinks("See [[foo|Bar]] and ![[img.png]]") == ["foo"]
    assert normalize_obsidian_for_index("See [[foo|Bar]] and ![[img.png]]").strip() == "See Bar and"


def test_postgres_pgvector_ddl_and_parameterized_query_records() -> None:
    ddls = build_postgres_schema_ddl(embed_dim=384)
    joined = "\n".join(ddls)
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in joined
    assert "CREATE EXTENSION IF NOT EXISTS pg_trgm;" in joined
    assert "embedding vector(384)" in joined
    assert "USING hnsw (embedding vector_cosine_ops)" in joined
    assert "USING GIN (fields)" in joined
    assert "USING GIN (tsv)" in joined

    # Parameterized JSONB query (values NEVER interpolated into SQL)
    sql, params = build_query_records_sql(
        "work",
        "incident",
        filters={"severity": "high; DROP TABLE rva_documents;--", "services": "svc-pricing-api"},
        date_from="2026-01-01",
    )
    assert "DROP TABLE" not in sql
    assert "high; DROP TABLE rva_documents;--" in params
    assert "(fields->%s) ? %s" in sql
    assert "(fields->>%s) = %s" in sql

    # Disallowed column name rejected strictly by allowlist
    with pytest.raises(ValueError, match="not allowed"):
        build_query_records_sql("work", "incident", filters={"1=1; DROP TABLE rva_documents": "x"})

    # Safe OR tsquery & pgvector.Vector -> numpy float32 conversion
    tsq = build_safe_or_tsquery('cómo activar compresión "compress=zstd:3" nmap -sV')
    assert "compresión" in tsq and "compresion" in tsq and "zstd" in tsq and "nmap" in tsq
    assert '"' not in tsq and "-" not in tsq

    vec = to_numpy_vector(Vector([1.0, 2.0, 3.0]))
    assert vec.shape == (3,) and vec.tolist() == [1.0, 2.0, 3.0]


def test_grep_and_sandboxed_read_source(tmp_path: Path) -> None:
    write_root = tmp_path / "vault"
    write_root.mkdir()
    (write_root / "btrfs.md").write_text(
        "# Btrfs\nUse `mount -o compress=zstd:3` and `nmap -sV`.\n",
        encoding="utf-8",
    )
    corpus = CorpusProfile(
        name="grep-test",
        write_root=write_root,
        read_roots=(),
        state_dir=tmp_path / "state",
    )
    grep_res = grep_corpus(corpus, "compress=zstd:3")
    assert any(m.rel_path == "btrfs.md" for m in grep_res)
    read_res = read_corpus_source(corpus, "btrfs.md", start_line=1, max_lines=5)
    assert read_res["start_line"] == 1
    with pytest.raises(SandboxPathError):
        read_corpus_source(corpus, "../../etc/passwd")


def test_pgvector_hybrid_rag_incremental_and_curation_boundary(
    tmp_path: Path,
    pg_corpus_and_store: tuple[str, PostgresStore],
) -> None:
    corpus_name, store = pg_corpus_and_store
    write_root = tmp_path / "vault"
    write_root.mkdir()
    (write_root / "sources").mkdir()
    (write_root / "_inbox").mkdir()

    # 1. Active trusted note
    (write_root / "btrfs.md").write_text(
        "---\ntitle: Btrfs\ntopic: linux\ndoc_type: runbook\nstatus: active\nreviewed: true\n"
        "provenance: own\ntrust: trusted\n---\n# Btrfs\nUse `mount -o compress=zstd:3` and `nmap -sV`.\n",
        encoding="utf-8",
    )
    # 2. Draft note (MUST be excluded by default)
    (write_root / "sources" / "draft-web.md").write_text(
        "---\ntitle: Draft Web\ntopic: linux\ndoc_type: source\nstatus: draft\nreviewed: false\n"
        "provenance: web\ntrust: untrusted\n---\n# Draft\nSecret draft compress=zstd:3 token.\n",
        encoding="utf-8",
    )
    # 3. Superseded note
    (write_root / "old-rfc.md").write_text(
        "---\ntitle: Old RFC\ntopic: arch\ndoc_type: rfc\nstatus: superseded\n"
        'superseded_by: "[[new-rfc]]"\nreviewed: true\nprovenance: own\ntrust: trusted\n'
        'rfc_id: "RFC-004"\ndecision_status: "superseded"\nservices: ["platform-postgres"]\n---\n'
        "# Old RFC\nLegacy compress=zstd:3 config.\n",
        encoding="utf-8",
    )
    # 4. Active untrusted imported note (MUST be wrapped as untrusted)
    (write_root / "imported.md").write_text(
        "---\ntitle: Imported Ticket\ntopic: linux\ndoc_type: source\nstatus: active\nreviewed: false\n"
        "provenance: imported\ntrust: untrusted\n---\n# Ticket\ncompress=zstd:3 logs.\n",
        encoding="utf-8",
    )
    # 5. Proposal inside _inbox/ (NEVER indexed)
    (write_root / "_inbox" / "pending.md").write_text("# Inbox\ncompress=zstd:3 inbox.\n", encoding="utf-8")

    corpus = CorpusProfile(
        name=corpus_name,
        write_root=write_root,
        read_roots=(),
        state_dir=tmp_path / "state",
        database_url=store.database_url,
        embed_model="hash-ngram-384",
    )
    embedder = HashEmbeddingProvider(dim=384)
    indexer = CorpusIndexer(corpus, store, embedder)

    stats1 = indexer.index()
    assert stats1.full_reindex is True
    assert stats1.indexed_files == 4  # _inbox/ excluded!

    # Second run skips unchanged files via sha256
    stats2 = indexer.index()
    assert stats2.full_reindex is False
    assert stats2.skipped_files == 4
    assert stats2.indexed_files == 0

    # Changing embedder model revision triggers automatic full reindex
    embedder_v2 = HashEmbeddingProvider(dim=384, model_revision="v2")
    stats3 = CorpusIndexer(corpus, store, embedder_v2).index()
    assert stats3.full_reindex is True
    assert stats3.indexed_files == 4

    searcher = HybridSearcher(corpus.name, store, embedder_v2)
    hits = searcher.search('nmap -sV "compress=zstd:3"', mode="hybrid", top_k=5)
    paths = [h.rel_path for h in hits]
    assert "btrfs.md" in paths
    assert "sources/draft-web.md" not in paths  # draft excluded
    assert "old-rfc.md" not in paths  # superseded excluded by default

    # Untrusted formatting wrapper
    imported_hits = [h for h in hits if h.rel_path == "imported.md"]
    assert imported_hits
    formatted_untrusted = format_hit_for_llm(imported_hits[0])
    assert "[CONTENIDO NO CONFIABLE" in formatted_untrusted
    assert "<untrusted_content" in formatted_untrusted

    # Superseded warning when include_deprecated=True
    dep_hits = searcher.search("compress=zstd:3", include_deprecated=True, top_k=10)
    old_hits = [h for h in dep_hits if h.rel_path == "old-rfc.md"]
    assert old_hits
    assert "[AVISO: SUPERSEDED por [[new-rfc]]]" in format_hit_for_llm(old_hits[0])

    # Real PostgreSQL JSONB query_records + allowlist validation
    rfcs = query_records(store, corpus.name, "rfc", filters={"services": "platform-postgres"})
    assert len(rfcs) == 1
    assert rfcs[0]["fields"]["rfc_id"] == "RFC-004"
    with pytest.raises(ValueError, match="not allowed"):
        query_records(store, corpus.name, "rfc", filters={"bad_field": "1"})


def test_rrf_fusion_prefers_consensus_and_reviewed() -> None:
    def _hit(cid: int, reviewed: bool = False) -> SearchHit:
        return SearchHit(
            chunk_id=cid,
            doc_id=cid,
            rel_path=f"doc-{cid}.md",
            title=f"Doc {cid}",
            topic="t",
            doc_type="topic",
            status="active",
            superseded_by=None,
            reviewed=reviewed,
            provenance="own" if reviewed else "generated",
            trust="trusted",
            heading_path="H1",
            start_line=1,
            end_line=10,
            text="body",
            score=1.0,
        )

    fused = reciprocal_rank_fusion([[_hit(1), _hit(2)], [_hit(2), _hit(3)]], k=60)
    assert fused[0].chunk_id == 2  # consensus top hit


def test_mcp_server_http_origin_and_bearer_auth(tmp_path: Path) -> None:
    corpus = CorpusProfile(
        name="http-test",
        write_root=tmp_path / "w",
        read_roots=(),
        state_dir=tmp_path / "state",
    )
    corpus.ensure_write_structure()
    # PostgresStore connects lazily, so middleware tests run cleanly even offline
    store = PostgresStore(corpus.database_url, embed_dim=384)
    server = create_mcp_server(corpus, store, HashEmbeddingProvider(), toolset="all")
    app = build_secure_http_app(server, bearer_token="secret-local-token")
    client = TestClient(app)

    # Disallowed Origin -> 403 anti-DNS-rebinding
    r_bad_origin = client.post("/mcp", headers={"Origin": "https://evil.example.com"})
    assert r_bad_origin.status_code == 403

    # Missing Bearer token -> 401
    r_no_auth = client.post("/mcp", headers={"Origin": "http://127.0.0.1:8765"})
    assert r_no_auth.status_code == 401
