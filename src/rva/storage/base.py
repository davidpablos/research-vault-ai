"""Storage protocol and shared records for the PostgreSQL + pgvector backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

SCHEMA_VERSION = "2.0.0"

# Strict allowlist of filterable fields per doc_type (LLM never writes raw SQL!)
ALLOWED_RECORD_FIELDS: dict[str, frozenset[str]] = {
    "incident": frozenset(
        {
            "incident_id",
            "services",
            "severity",
            "started_at",
            "resolved_at",
            "root_cause_category",
            "root_cause_summary",
            "action_items",
            "related_rfcs",
            "status",
            "topic",
        }
    ),
    "rfc": frozenset(
        {
            "rfc_id",
            "decision_status",
            "owners",
            "services",
            "decided_at",
            "status",
            "topic",
        }
    ),
    "adr": frozenset(
        {
            "rfc_id",
            "decision_status",
            "owners",
            "services",
            "decided_at",
            "status",
            "topic",
        }
    ),
    "initiative": frozenset(
        {
            "initiative_id",
            "owners",
            "services",
            "phase",
            "target_date",
            "related_rfcs",
            "status",
            "topic",
        }
    ),
    "brief": frozenset({"question", "status", "topic", "reviewed"}),
    "topic": frozenset({"status", "topic", "reviewed", "provenance"}),
    "cheatsheet": frozenset({"techniques", "status", "topic", "reviewed"}),
    "runbook": frozenset({"services", "status", "topic", "reviewed"}),
    "source": frozenset({"source_url", "fetcher_mode", "status", "topic", "trust"}),
}


@dataclass(frozen=True)
class IndexMeta:
    corpus: str
    schema_version: str
    embed_model: str
    embed_model_revision: str
    embed_dim: int
    chunker_version: str


@dataclass
class DocumentRecord:
    corpus: str
    rel_path: str
    root: str
    sha256: str
    title: str
    topic: str
    doc_type: str
    status: str
    superseded_by: str | None
    reviewed: bool
    provenance: str
    trust: str
    injection_suspected: bool
    generated_by: str | None
    doc_date: str
    updated: str
    tags: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    related: list[str] = field(default_factory=list)
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkRecord:
    heading_path: str
    start_line: int
    end_line: int
    text: str
    indexed_text: str
    breadcrumb: str
    embedding: np.ndarray


@dataclass
class SearchHit:
    chunk_id: int
    doc_id: int
    rel_path: str
    title: str
    topic: str
    doc_type: str
    status: str
    superseded_by: str | None
    reviewed: bool
    provenance: str
    trust: str
    heading_path: str
    start_line: int
    end_line: int
    text: str
    score: float
    source_rank: int = 0

    @property
    def citation(self) -> str:
        return f"{self.rel_path}#{self.heading_path} (L{self.start_line}-L{self.end_line})"


@dataclass
class IndexStats:
    corpus: str
    total_files: int
    indexed_files: int
    skipped_files: int
    deleted_files: int
    total_chunks: int
    full_reindex: bool


class KnowledgeStore(Protocol):
    """Unified persistence contract implemented by PostgresStore (PostgreSQL + pgvector)."""

    def init_schema(self) -> None: ...

    def get_meta(self, corpus: str) -> IndexMeta | None: ...

    def set_meta(self, meta: IndexMeta) -> None: ...

    def clear_corpus(self, corpus: str) -> None: ...

    def get_document_hashes(self, corpus: str) -> dict[str, str]: ...

    def upsert_document(self, doc: DocumentRecord, chunks: list[ChunkRecord]) -> int: ...

    def delete_documents(self, corpus: str, rel_paths: list[str]) -> int: ...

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
    ) -> list[SearchHit]: ...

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
    ) -> list[SearchHit]: ...

    def list_topics(
        self,
        corpus: str,
        *,
        doc_type: str | None = None,
        status: str | None = "active",
    ) -> list[dict[str, Any]]: ...

    def list_documents(
        self,
        corpus: str,
        *,
        doc_type: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]: ...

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
    ) -> list[dict[str, Any]]: ...

    def get_document_embeddings(
        self,
        corpus: str,
        *,
        doc_type: str | None = None,
        status: str | None = "active",
    ) -> dict[str, np.ndarray]: ...

    def close(self) -> None: ...
