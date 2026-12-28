"""Shared pytest fixtures for PostgreSQL + pgvector integration tests.

In CI (`CI=true`), PostgreSQL + pgvector MUST be reachable (fail hard if not).
Locally, if `docker compose up -d postgres` has not been started yet, DB integration
tests skip cleanly with an actionable hint while all pure unit tests still run.
"""

from __future__ import annotations

import os
import uuid

import psycopg
import pytest

from rva.storage.postgres import PostgresStore

DEFAULT_TEST_DB_URL = "postgresql://rva:rva_dev_password@127.0.0.1:5432/research_vault"


@pytest.fixture
def test_database_url() -> str:
    return os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL") or DEFAULT_TEST_DB_URL


@pytest.fixture
def pg_corpus_and_store(test_database_url: str):
    """Yield `(unique_corpus_name, PostgresStore)` backed by a real PostgreSQL + pgvector DB."""
    try:
        conn = psycopg.connect(test_database_url, connect_timeout=2)
        conn.close()
    except Exception as exc:
        if os.getenv("CI", "").lower() == "true":
            pytest.fail(
                f"PostgreSQL + pgvector must be running in CI at {test_database_url}: {exc}"
            )
        pytest.skip(
            f"PostgreSQL + pgvector not reachable at {test_database_url}. "
            "Start it with `docker compose up -d postgres` to run DB integration tests."
        )

    corpus_name = f"test_{uuid.uuid4().hex[:10]}"
    store = PostgresStore(test_database_url, embed_dim=384)
    store.init_schema()
    try:
        yield corpus_name, store
    finally:
        store.clear_corpus(corpus_name)
        store.close()
