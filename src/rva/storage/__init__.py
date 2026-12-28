"""Storage backend factory (100% PostgreSQL + pgvector)."""

from __future__ import annotations

from rva.config import CorpusProfile
from rva.storage.base import (
    ALLOWED_RECORD_FIELDS,
    SCHEMA_VERSION,
    ChunkRecord,
    DocumentRecord,
    IndexMeta,
    IndexStats,
    KnowledgeStore,
    SearchHit,
)
from rva.storage.postgres import PostgresStore, build_postgres_schema_ddl, build_query_records_sql


def build_store(corpus: CorpusProfile) -> PostgresStore:
    """Instantiate and initialize the PostgreSQL + pgvector store for a corpus profile."""
    if not corpus.database_url:
        raise ValueError(
            f"Corpus {corpus.name!r} requires DATABASE_URL (PostgreSQL + pgvector). "
            "Start Postgres with `docker compose up -d postgres` and set DATABASE_URL in .env."
        )
    store = PostgresStore(corpus.database_url, embed_dim=corpus.embed_dim)
    store.init_schema()
    return store


__all__ = [
    "ALLOWED_RECORD_FIELDS",
    "SCHEMA_VERSION",
    "ChunkRecord",
    "DocumentRecord",
    "IndexMeta",
    "IndexStats",
    "KnowledgeStore",
    "PostgresStore",
    "SearchHit",
    "build_postgres_schema_ddl",
    "build_query_records_sql",
    "build_store",
]
