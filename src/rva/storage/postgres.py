"""Primary production backend: PostgreSQL + pgvector (`psycopg` v3 + `pgvector`).

Architecture:
- Uses PostgreSQL `pgvector` HNSW cosine index (`vector_cosine_ops`) for semantic retrieval.
- Uses PostgreSQL weighted `tsvector` (`A` = heading_path, `B` = indexed_text) + `pg_trgm`
  trigram similarity / parameterized `ILIKE` for exact technical flags (`-sV`, `compress=zstd:3`).
- Stores doc_type-specific structured fields in `JSONB` with a GIN index for parameterized
  `query_records()` (fields strictly checked against `ALLOWED_RECORD_FIELDS`).
- Isolates corpora strictly via `corpus TEXT NOT NULL` on every table and query.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

import numpy as np
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from rva.storage.base import (
    ALLOWED_RECORD_FIELDS,
    ChunkRecord,
    DocumentRecord,
    IndexMeta,
    SearchHit,
)

_CORE_DOC_COLUMNS = frozenset({"status", "topic", "reviewed", "provenance", "trust"})
_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-.:=/]+")
_WORD_RE = re.compile(r"[A-Za-z0-9áéíóúüñÁÉÍÓÚÜÑ]+")
_STOPWORDS = frozenset(
    {
        "de",
        "del",
        "la",
        "las",
        "el",
        "los",
        "en",
        "un",
        "una",
        "con",
        "para",
        "por",
        "como",
        "cómo",
        "que",
        "qué",
        "the",
        "to",
        "on",
        "of",
        "in",
        "for",
        "how",
        "and",
        "or",
        "is",
        "are",
    }
)


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def build_safe_or_tsquery(query: str) -> str:
    """Build a syntax-safe PostgreSQL OR tsquery string from raw user/LLM text.

    Every emitted lexeme is strictly alphanumeric Unicode so `to_tsquery('simple', %s)`
    can never raise a syntax error on flags (`-sV`), options (`compress=zstd:3`), or quotes.
    """
    raw_words = _WORD_RE.findall(query.lower())
    terms: list[str] = []
    seen: set[str] = set()
    for word in raw_words:
        if len(word) < 2 or word in _STOPWORDS:
            continue
        if word not in seen:
            seen.add(word)
            terms.append(word)
        folded = _strip_accents(word)
        if folded != word and len(folded) >= 2 and folded not in seen:
            seen.add(folded)
            terms.append(folded)
    if not terms:
        # Fallback if query consisted solely of short tokens/stopwords
        for word in raw_words:
            if word and word not in seen:
                seen.add(word)
                terms.append(word)
    return " | ".join(terms[:24])


def to_numpy_vector(raw: Any) -> np.ndarray:
    """Convert pgvector.Vector (or array-like) cleanly to a float32 numpy ndarray."""
    if hasattr(raw, "to_numpy"):
        return raw.to_numpy().astype(np.float32)
    return np.asarray(raw, dtype=np.float32)


def build_postgres_schema_ddl(embed_dim: int = 384) -> list[str]:
    """Return idempotent PostgreSQL + pgvector DDL statements."""
    if not isinstance(embed_dim, int) or embed_dim <= 0 or embed_dim > 4096:
        raise ValueError(f"Invalid embedding dimension: {embed_dim}")
    return [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        "CREATE EXTENSION IF NOT EXISTS pg_trgm;",
        """
        CREATE TABLE IF NOT EXISTS rva_meta (
            corpus TEXT PRIMARY KEY,
            schema_version TEXT NOT NULL,
            embed_model TEXT NOT NULL,
            embed_model_revision TEXT NOT NULL,
            embed_dim INTEGER NOT NULL,
            chunker_version TEXT NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS rva_documents (
            id BIGSERIAL PRIMARY KEY,
            corpus TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            root TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            title TEXT NOT NULL,
            topic TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            status TEXT NOT NULL,
            superseded_by TEXT,
            reviewed BOOLEAN NOT NULL DEFAULT FALSE,
            provenance TEXT NOT NULL,
            trust TEXT NOT NULL,
            injection_suspected BOOLEAN NOT NULL DEFAULT FALSE,
            generated_by TEXT,
            doc_date DATE NOT NULL,
            updated DATE NOT NULL,
            tags TEXT[] NOT NULL DEFAULT '{}',
            sources TEXT[] NOT NULL DEFAULT '{}',
            related TEXT[] NOT NULL DEFAULT '{}',
            fields JSONB NOT NULL DEFAULT '{}'::jsonb,
            UNIQUE (corpus, rel_path)
        );
        """,
        f"""
        CREATE TABLE IF NOT EXISTS rva_chunks (
            id BIGSERIAL PRIMARY KEY,
            doc_id BIGINT NOT NULL REFERENCES rva_documents(id) ON DELETE CASCADE,
            corpus TEXT NOT NULL,
            heading_path TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            text TEXT NOT NULL,
            indexed_text TEXT NOT NULL,
            breadcrumb TEXT NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (
                setweight(to_tsvector('simple', coalesce(heading_path, '')), 'A') ||
                setweight(to_tsvector('simple', coalesce(indexed_text, '')), 'B')
            ) STORED,
            embedding vector({embed_dim}) NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_rva_docs_corpus_type ON rva_documents (corpus, doc_type, status);",
        "CREATE INDEX IF NOT EXISTS idx_rva_docs_fields_gin ON rva_documents USING GIN (fields);",
        "CREATE INDEX IF NOT EXISTS idx_rva_docs_tags_gin ON rva_documents USING GIN (tags);",
        "CREATE INDEX IF NOT EXISTS idx_rva_chunks_corpus ON rva_chunks (corpus, doc_id);",
        "CREATE INDEX IF NOT EXISTS idx_rva_chunks_tsv ON rva_chunks USING GIN (tsv);",
        "CREATE INDEX IF NOT EXISTS idx_rva_chunks_trgm ON rva_chunks USING GIN (indexed_text gin_trgm_ops);",
        "CREATE INDEX IF NOT EXISTS idx_rva_chunks_embedding_hnsw ON rva_chunks USING hnsw (embedding vector_cosine_ops);",
    ]


def build_query_records_sql(
    corpus: str,
    doc_type: str,
    *,
    filters: dict[str, Any] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    group_by: str | None = None,
    limit: int = 50,
) -> tuple[str, list[Any]]:
    """Build strictly parameterized PostgreSQL query over `rva_documents` + `fields` JSONB.

    Never interpolates user or LLM values into SQL; validates every field name against
    `ALLOWED_RECORD_FIELDS[doc_type]`.
    """
    allowed = ALLOWED_RECORD_FIELDS.get(doc_type)
    if allowed is None:
        raise ValueError(f"Unsupported doc_type for query_records: {doc_type!r}")

    where_clauses = ["corpus = %s", "doc_type = %s"]
    params: list[Any] = [corpus, doc_type]

    for key, val in (filters or {}).items():
        if key not in allowed:
            raise ValueError(
                f"Field {key!r} is not allowed for doc_type={doc_type!r}. "
                f"Allowed: {sorted(allowed)}"
            )
        if key in _CORE_DOC_COLUMNS:
            where_clauses.append(f"{key} = %s")
            params.append(val)
        elif key in ("services", "owners", "action_items", "related_rfcs", "techniques"):
            # JSONB array containment check (matches string item inside JSON array)
            where_clauses.append("(fields->%s) ? %s")
            params.extend([key, str(val)])
        else:
            where_clauses.append("(fields->>%s) = %s")
            params.extend([key, str(val)])

    if date_from:
        where_clauses.append("doc_date >= %s::date")
        params.append(date_from)
    if date_to:
        where_clauses.append("doc_date <= %s::date")
        params.append(date_to)

    where_sql = " AND ".join(where_clauses)
    safe_limit = max(1, min(int(limit), 500))

    if group_by:
        if group_by not in allowed:
            raise ValueError(
                f"group_by field {group_by!r} is not allowed for doc_type={doc_type!r}."
            )
        if group_by in _CORE_DOC_COLUMNS:
            group_expr = group_by
            sql = (
                f"SELECT {group_expr} AS group_key, COUNT(*) AS count "
                f"FROM rva_documents WHERE {where_sql} "
                f"GROUP BY {group_expr} ORDER BY count DESC LIMIT %s"
            )
            params.append(safe_limit)
        else:
            sql = (
                f"SELECT COALESCE(fields->>%s, '(none)') AS group_key, COUNT(*) AS count "
                f"FROM rva_documents WHERE {where_sql} "
                f"GROUP BY fields->>%s ORDER BY count DESC LIMIT %s"
            )
            params = [group_by, *params, group_by, safe_limit]
        return sql, params

    sql = (
        "SELECT rel_path, title, topic, doc_type, status, superseded_by, reviewed, "
        "provenance, trust, doc_date::text AS date, updated::text AS updated, fields "
        f"FROM rva_documents WHERE {where_sql} "
        "ORDER BY doc_date DESC, rel_path ASC LIMIT %s"
    )
    params.append(safe_limit)
    return sql, params


def _build_filter_clause(
    corpus: str,
    *,
    topic: str | None,
    doc_type: str | None,
    include_deprecated: bool,
    include_drafts: bool,
) -> tuple[str, list[Any]]:
    clauses = ["c.corpus = %s", "d.injection_suspected = FALSE"]
    params: list[Any] = [corpus]

    allowed_statuses = ["active"]
    if include_deprecated:
        allowed_statuses.extend(["deprecated", "superseded"])
    if include_drafts:
        allowed_statuses.append("draft")
    clauses.append("d.status = ANY(%s)")
    params.append(allowed_statuses)

    if topic:
        clauses.append("d.topic = %s")
        params.append(topic)
    if doc_type:
        clauses.append("d.doc_type = %s")
        params.append(doc_type)

    return " AND ".join(clauses), params


def _extract_literal_tokens(query: str) -> list[str]:
    """Extract tokens preserving CLI flags & options like `-sV` or `compress=zstd:3`."""
    return [tok for tok in _TOKEN_RE.findall(query) if len(tok) >= 2]


class PostgresStore:
    """PostgreSQL + pgvector implementation of `KnowledgeStore`."""

    def __init__(self, database_url: str, embed_dim: int = 384) -> None:
        self.database_url = database_url
        self.embed_dim = embed_dim
        self._conn: psycopg.Connection | None = None

    def _get_conn(self) -> psycopg.Connection:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(self.database_url, row_factory=dict_row, autocommit=False)
            # Register pgvector adapter once extension exists (re-registered in init_schema too)
            try:
                register_vector(self._conn)
            except Exception:
                self._conn.rollback()
        return self._conn

    def init_schema(self) -> None:
        conn = self._get_conn()
        with conn.cursor() as cur:
            for stmt in build_postgres_schema_ddl(self.embed_dim):
                cur.execute(stmt)
        conn.commit()
        register_vector(conn)

    def get_meta(self, corpus: str) -> IndexMeta | None:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM rva_meta WHERE corpus = %s", (corpus,))
            row = cur.fetchone()
        if not row:
            return None
        return IndexMeta(
            corpus=row["corpus"],
            schema_version=row["schema_version"],
            embed_model=row["embed_model"],
            embed_model_revision=row["embed_model_revision"],
            embed_dim=int(row["embed_dim"]),
            chunker_version=row["chunker_version"],
        )

    def set_meta(self, meta: IndexMeta) -> None:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rva_meta (
                    corpus, schema_version, embed_model, embed_model_revision,
                    embed_dim, chunker_version, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (corpus) DO UPDATE SET
                    schema_version = EXCLUDED.schema_version,
                    embed_model = EXCLUDED.embed_model,
                    embed_model_revision = EXCLUDED.embed_model_revision,
                    embed_dim = EXCLUDED.embed_dim,
                    chunker_version = EXCLUDED.chunker_version,
                    updated_at = NOW()
                """,
                (
                    meta.corpus,
                    meta.schema_version,
                    meta.embed_model,
                    meta.embed_model_revision,
                    meta.embed_dim,
                    meta.chunker_version,
                ),
            )
        conn.commit()

    def clear_corpus(self, corpus: str) -> None:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute("DELETE FROM rva_documents WHERE corpus = %s", (corpus,))
            cur.execute("DELETE FROM rva_meta WHERE corpus = %s", (corpus,))
        conn.commit()

    def get_document_hashes(self, corpus: str) -> dict[str, str]:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT rel_path, sha256 FROM rva_documents WHERE corpus = %s",
                (corpus,),
            )
            return {row["rel_path"]: row["sha256"] for row in cur.fetchall()}

    def upsert_document(self, doc: DocumentRecord, chunks: list[ChunkRecord]) -> int:
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rva_documents (
                    corpus, rel_path, root, sha256, title, topic, doc_type, status,
                    superseded_by, reviewed, provenance, trust, injection_suspected,
                    generated_by, doc_date, updated, tags, sources, related, fields
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s::date, %s::date, %s, %s, %s, %s::jsonb
                )
                ON CONFLICT (corpus, rel_path) DO UPDATE SET
                    root = EXCLUDED.root,
                    sha256 = EXCLUDED.sha256,
                    title = EXCLUDED.title,
                    topic = EXCLUDED.topic,
                    doc_type = EXCLUDED.doc_type,
                    status = EXCLUDED.status,
                    superseded_by = EXCLUDED.superseded_by,
                    reviewed = EXCLUDED.reviewed,
                    provenance = EXCLUDED.provenance,
                    trust = EXCLUDED.trust,
                    injection_suspected = EXCLUDED.injection_suspected,
                    generated_by = EXCLUDED.generated_by,
                    doc_date = EXCLUDED.doc_date,
                    updated = EXCLUDED.updated,
                    tags = EXCLUDED.tags,
                    sources = EXCLUDED.sources,
                    related = EXCLUDED.related,
                    fields = EXCLUDED.fields
                RETURNING id
                """,
                (
                    doc.corpus,
                    doc.rel_path,
                    doc.root,
                    doc.sha256,
                    doc.title,
                    doc.topic,
                    doc.doc_type,
                    doc.status,
                    doc.superseded_by,
                    doc.reviewed,
                    doc.provenance,
                    doc.trust,
                    doc.injection_suspected,
                    doc.generated_by,
                    doc.doc_date,
                    doc.updated,
                    doc.tags,
                    doc.sources,
                    doc.related,
                    json.dumps(doc.fields, ensure_ascii=False),
                ),
            )
            doc_id = int(cur.fetchone()["id"])
            cur.execute("DELETE FROM rva_chunks WHERE doc_id = %s", (doc_id,))
            for ch in chunks:
                cur.execute(
                    """
                    INSERT INTO rva_chunks (
                        doc_id, corpus, heading_path, start_line, end_line,
                        text, indexed_text, breadcrumb, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        doc_id,
                        doc.corpus,
                        ch.heading_path,
                        ch.start_line,
                        ch.end_line,
                        ch.text,
                        ch.indexed_text,
                        ch.breadcrumb,
                        Vector(np.asarray(ch.embedding, dtype=np.float32)),
                    ),
                )
        conn.commit()
        return doc_id

    def delete_documents(self, corpus: str, rel_paths: list[str]) -> int:
        if not rel_paths:
            return 0
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM rva_documents WHERE corpus = %s AND rel_path = ANY(%s)",
                (corpus, rel_paths),
            )
            deleted = cur.rowcount or 0
        conn.commit()
        return deleted

    def lexical_search(
        self,
        corpus: str,
        query: str,
        *,
        topic: str | None = None,
        doc_type: str | None = None,
        include_deprecated: bool = False,
        include_drafts: bool = False,
        top_k: int = 20,
    ) -> list[SearchHit]:
        where_sql, params = _build_filter_clause(
            corpus,
            topic=topic,
            doc_type=doc_type,
            include_deprecated=include_deprecated,
            include_drafts=include_drafts,
        )
        # Hybrid lexical match: syntax-safe OR tsquery over weighted tsvector
        # + pg_trgm word_similarity + literal ILIKE for CLI flags (`-sV`, `compress=zstd:3`).
        or_tsq = build_safe_or_tsquery(query)
        literal_tokens = _extract_literal_tokens(query)
        special_tokens = [t for t in literal_tokens if any(ch in t for ch in "-_=:/")]
        like_clauses: list[str] = []
        like_params: list[Any] = []
        for tok in special_tokens[:4]:
            escaped = tok.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like_clauses.append("c.indexed_text ILIKE %s ESCAPE '\\'")
            like_params.append(f"%{escaped}%")

        if not or_tsq and not like_clauses:
            return []

        match_parts: list[str] = []
        match_params: list[Any] = []
        if or_tsq:
            match_parts.append("c.tsv @@ to_tsquery('simple', %s)")
            match_params.append(or_tsq)
            rank_expr = "ts_rank_cd(c.tsv, to_tsquery('simple', %s))"
            rank_params: list[Any] = [or_tsq]
        else:
            rank_expr = "0.0"
            rank_params = []

        if like_clauses:
            match_parts.append(f"({' OR '.join(like_clauses)})")
            match_params.extend(like_params)

        match_parts.append("word_similarity(%s, c.indexed_text) >= 0.35")
        match_params.append(query)

        sql = f"""
            SELECT
                c.id AS chunk_id, c.doc_id, d.rel_path, d.title, d.topic, d.doc_type,
                d.status, d.superseded_by, d.reviewed, d.provenance, d.trust,
                c.heading_path, c.start_line, c.end_line, c.text,
                (
                    {rank_expr}
                    + 0.5 * word_similarity(%s, c.indexed_text)
                ) AS score
            FROM rva_chunks c
            JOIN rva_documents d ON d.id = c.doc_id
            WHERE {where_sql} AND ({' OR '.join(match_parts)})
            ORDER BY score DESC
            LIMIT %s
        """
        full_params = [*rank_params, query, *params, *match_params, top_k]
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, full_params)
            rows = cur.fetchall()
        return [self._row_to_hit(r, rank=idx) for idx, r in enumerate(rows, start=1)]

    def vector_search(
        self,
        corpus: str,
        query_vec: np.ndarray,
        *,
        topic: str | None = None,
        doc_type: str | None = None,
        include_deprecated: bool = False,
        include_drafts: bool = False,
        top_k: int = 20,
    ) -> list[SearchHit]:
        where_sql, params = _build_filter_clause(
            corpus,
            topic=topic,
            doc_type=doc_type,
            include_deprecated=include_deprecated,
            include_drafts=include_drafts,
        )
        vec = Vector(np.asarray(query_vec, dtype=np.float32))
        sql = f"""
            SELECT
                c.id AS chunk_id, c.doc_id, d.rel_path, d.title, d.topic, d.doc_type,
                d.status, d.superseded_by, d.reviewed, d.provenance, d.trust,
                c.heading_path, c.start_line, c.end_line, c.text,
                (1.0 - (c.embedding <=> %s)) AS score
            FROM rva_chunks c
            JOIN rva_documents d ON d.id = c.doc_id
            WHERE {where_sql}
            ORDER BY c.embedding <=> %s
            LIMIT %s
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, [vec, *params, vec, top_k])
            rows = cur.fetchall()
        return [self._row_to_hit(r, rank=idx) for idx, r in enumerate(rows, start=1)]

    def list_topics(
        self,
        corpus: str,
        *,
        doc_type: str | None = None,
        status: str | None = "active",
    ) -> list[dict[str, Any]]:
        clauses = ["corpus = %s", "injection_suspected = FALSE"]
        params: list[Any] = [corpus]
        if doc_type:
            clauses.append("doc_type = %s")
            params.append(doc_type)
        if status:
            clauses.append("status = %s")
            params.append(status)
        sql = (
            "SELECT topic, doc_type, COUNT(*) AS count "
            f"FROM rva_documents WHERE {' AND '.join(clauses)} "
            "GROUP BY topic, doc_type ORDER BY count DESC, topic ASC"
        )
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def list_documents(
        self,
        corpus: str,
        *,
        doc_type: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["corpus = %s"]
        params: list[Any] = [corpus]
        if doc_type:
            clauses.append("doc_type = %s")
            params.append(doc_type)
        if status:
            clauses.append("status = %s")
            params.append(status)
        sql = (
            "SELECT id, rel_path, root, sha256, title, topic, doc_type, status, "
            "superseded_by, reviewed, provenance, trust, injection_suspected, "
            "doc_date::text AS date, updated::text AS updated, tags, sources, related, fields "
            f"FROM rva_documents WHERE {' AND '.join(clauses)} ORDER BY rel_path ASC"
        )
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def query_records(
        self,
        corpus: str,
        doc_type: str,
        *,
        filters: dict[str, Any] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        group_by: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        sql, params = build_query_records_sql(
            corpus,
            doc_type,
            filters=filters,
            date_from=date_from,
            date_to=date_to,
            group_by=group_by,
            limit=limit,
        )
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def get_document_embeddings(
        self,
        corpus: str,
        *,
        doc_type: str | None = None,
        status: str | None = "active",
    ) -> dict[str, np.ndarray]:
        clauses = ["d.corpus = %s", "d.injection_suspected = FALSE"]
        params: list[Any] = [corpus]
        if doc_type:
            clauses.append("d.doc_type = %s")
            params.append(doc_type)
        if status:
            clauses.append("d.status = %s")
            params.append(status)
        sql = (
            "SELECT d.rel_path, AVG(c.embedding) AS avg_vec "
            "FROM rva_chunks c JOIN rva_documents d ON d.id = c.doc_id "
            f"WHERE {' AND '.join(clauses)} GROUP BY d.rel_path"
        )
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, params)
            out: dict[str, np.ndarray] = {}
            for row in cur.fetchall():
                v = to_numpy_vector(row["avg_vec"])
                norm = float(np.linalg.norm(v))
                out[row["rel_path"]] = v / norm if norm > 0 else v
            return out

    @staticmethod
    def _row_to_hit(row: dict[str, Any], *, rank: int) -> SearchHit:
        return SearchHit(
            chunk_id=int(row["chunk_id"]),
            doc_id=int(row["doc_id"]),
            rel_path=row["rel_path"],
            title=row["title"],
            topic=row["topic"],
            doc_type=row["doc_type"],
            status=row["status"],
            superseded_by=row["superseded_by"],
            reviewed=bool(row["reviewed"]),
            provenance=row["provenance"],
            trust=row["trust"],
            heading_path=row["heading_path"],
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            text=row["text"],
            score=float(row["score"] or 0.0),
            source_rank=rank,
        )

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            self._conn.close()
            self._conn = None
