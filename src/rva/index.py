"""Incremental Markdown indexer (`index.py`).

- Scans `read_roots` (never mutates them) + `write_root` (excluding `_inbox/`).
- Automatically triggers full reindex when `schema_version`, `embed_model`,
  `embed_model_revision`, or `chunker_version` changes in store metadata.
- Skips unchanged files via `sha256` and purges deleted files.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import frontmatter

from rva.catalog import EntityCatalog
from rva.chunker import CHUNKER_VERSION, chunk_markdown, compute_body_start_line
from rva.config import CorpusProfile
from rva.embeddings import EmbeddingProvider
from rva.schemas import parse_doc_frontmatter
from rva.storage.base import (
    SCHEMA_VERSION,
    ChunkRecord,
    DocumentRecord,
    IndexMeta,
    IndexStats,
    KnowledgeStore,
)

logger = logging.getLogger(__name__)

EXCLUDED_DIR_NAMES = frozenset({"_inbox", ".git", ".obsidian", ".trash", ".venv", "__pycache__"})


def discover_corpus_files(corpus: CorpusProfile) -> list[tuple[Path, Path, str]]:
    """Return `(root, abs_path, rel_path)` for every indexable `.md` file across corpus roots.

    Files inside `_inbox/`, `.obsidian/`, `.trash/`, `.git/` are never indexed.
    """
    seen_rel: dict[str, tuple[Path, Path, str]] = {}
    for root in corpus.all_roots:
        if not root.exists():
            continue
        root_resolved = root.resolve()
        for md_file in sorted(root_resolved.rglob("*.md")):
            rel_parts = md_file.relative_to(root_resolved).parts
            if any(part in EXCLUDED_DIR_NAMES or part.startswith(".") for part in rel_parts):
                continue
            rel_path = md_file.relative_to(root_resolved).as_posix()
            # If multiple roots could share a relative path, prefix with root name only on collision
            if rel_path in seen_rel and seen_rel[rel_path][1] != md_file.resolve():
                rel_path = f"{root_resolved.name}/{rel_path}"
            seen_rel[rel_path] = (root_resolved, md_file.resolve(), rel_path)
    return list(seen_rel.values())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class CorpusIndexer:
    """Indexes Markdown files from a CorpusProfile into PostgreSQL + pgvector."""

    def __init__(
        self,
        corpus: CorpusProfile,
        store: KnowledgeStore,
        embedder: EmbeddingProvider,
        catalog: EntityCatalog | None = None,
    ) -> None:
        self.corpus = corpus
        self.store = store
        self.embedder = embedder
        self.catalog = catalog or EntityCatalog.from_yaml(corpus.catalog_path)

    def expected_meta(self) -> IndexMeta:
        return IndexMeta(
            corpus=self.corpus.name,
            schema_version=SCHEMA_VERSION,
            embed_model=self.embedder.model_name,
            embed_model_revision=self.embedder.model_revision,
            embed_dim=self.embedder.dim,
            chunker_version=CHUNKER_VERSION,
        )

    def needs_full_reindex(self) -> bool:
        current = self.store.get_meta(self.corpus.name)
        return current != self.expected_meta()

    def index(self, *, force_full: bool = False) -> IndexStats:
        self.store.init_schema()
        full_reindex = force_full or self.needs_full_reindex()
        if full_reindex:
            logger.info("Full reindex triggered for corpus=%s", self.corpus.name)
            self.store.clear_corpus(self.corpus.name)

        existing_hashes = self.store.get_document_hashes(self.corpus.name)
        discovered = discover_corpus_files(self.corpus)
        discovered_rel_paths = {rel for _, _, rel in discovered}

        indexed_files = 0
        skipped_files = 0
        total_chunks = 0

        for root, abs_path, rel_path in discovered:
            raw_bytes = abs_path.read_bytes()
            digest = sha256_bytes(raw_bytes)
            if not full_reindex and existing_hashes.get(rel_path) == digest:
                skipped_files += 1
                continue

            raw_text = raw_bytes.decode("utf-8", errors="replace")
            try:
                post = frontmatter.loads(raw_text)
                raw_meta = dict(post.metadata) if post.metadata else None
                body = post.content
            except Exception:
                raw_meta = None
                body = raw_text

            fm = parse_doc_frontmatter(raw_meta, rel_path, body)
            body_start = compute_body_start_line(raw_text)
            chunks = chunk_markdown(
                body,
                title=fm.title,
                doc_type=fm.doc_type,
                body_start_line=body_start,
            )
            if not chunks:
                continue

            embeddings = self.embedder.embed_passages([c.indexed_text for c in chunks])
            chunk_records = [
                ChunkRecord(
                    heading_path=ch.heading_path,
                    start_line=ch.start_line,
                    end_line=ch.end_line,
                    text=ch.text,
                    indexed_text=ch.indexed_text,
                    breadcrumb=ch.breadcrumb,
                    embedding=embeddings[i],
                )
                for i, ch in enumerate(chunks)
            ]

            doc_rec = DocumentRecord(
                corpus=self.corpus.name,
                rel_path=rel_path,
                root=str(root),
                sha256=digest,
                title=fm.title,
                topic=self.catalog.normalize(fm.topic),
                doc_type=fm.doc_type,
                status=fm.status,
                superseded_by=fm.superseded_by,
                reviewed=fm.reviewed,
                provenance=fm.provenance,
                trust=fm.trust,
                injection_suspected=fm.injection_suspected,
                generated_by=fm.generated_by,
                doc_date=fm.date.isoformat(),
                updated=fm.updated.isoformat(),
                tags=list(fm.tags),
                sources=list(fm.sources),
                related=list(fm.related),
                fields=fm.extra_structured_fields(),
            )
            self.store.upsert_document(doc_rec, chunk_records)
            indexed_files += 1
            total_chunks += len(chunk_records)

        stale = sorted(set(existing_hashes) - discovered_rel_paths)
        deleted_files = self.store.delete_documents(self.corpus.name, stale)
        self.store.set_meta(self.expected_meta())

        return IndexStats(
            corpus=self.corpus.name,
            total_files=len(discovered),
            indexed_files=indexed_files,
            skipped_files=skipped_files,
            deleted_files=deleted_files,
            total_chunks=total_chunks,
            full_reindex=full_reindex,
        )
