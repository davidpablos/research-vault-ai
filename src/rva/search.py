"""Hybrid RAG search engine: PostgreSQL tsvector/pg_trgm + pgvector HNSW + RRF (k=60).

Safety & quality features:
- Default curation boundary: `status='active'` and `injection_suspected=False`.
- Superseded/deprecated warnings when `include_deprecated=True`.
- Untrusted provenance wrapping (`[CONTENIDO NO CONFIABLE · origen ...]`) to mitigate
  deferred prompt injection when chunks are consumed by Copilot or the harness.
- Optional tie-break boost for `reviewed: true` and `provenance: own`.
- Optional two-stage cross-encoder reranking (`BAAI/bge-reranker-v2-m3`, Module 4.1).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from rva.embeddings import CrossEncoderReranker, EmbeddingProvider
from rva.storage.base import KnowledgeStore, SearchHit

SearchMode = Literal["hybrid", "fts", "vec"]


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchHit]],
    *,
    k: int = 60,
    prefer_reviewed: bool = False,
) -> list[SearchHit]:
    """Combine multiple ranked hit lists using Cormack et al. (2009) Reciprocal Rank Fusion.

    RRF(d) = sum_{r in lists} 1 / (k + rank_r(d))
    """
    scores: dict[int, float] = {}
    best_hit: dict[int, SearchHit] = {}

    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            if hit.chunk_id not in best_hit:
                best_hit[hit.chunk_id] = hit

    fused: list[SearchHit] = []
    for chunk_id, rrf_score in scores.items():
        hit = best_hit[chunk_id]
        adjusted = rrf_score
        if prefer_reviewed:
            if hit.reviewed:
                adjusted += 1e-4
            if hit.provenance == "own":
                adjusted += 5e-5
        fused.append(replace(hit, score=round(adjusted, 6)))

    fused.sort(key=lambda h: (-h.score, h.rel_path, h.start_line))
    return fused


def format_hit_for_llm(hit: SearchHit) -> str:
    """Format a retrieved chunk with exact line citation, status notice, and trust wrapper."""
    header_parts = [f"### {hit.citation}", f"topic={hit.topic} type={hit.doc_type} score={hit.score:.4f}"]
    notices: list[str] = []

    if hit.status == "superseded":
        target = hit.superseded_by or "otra nota más reciente"
        notices.append(f"[AVISO: SUPERSEDED por {target}]")
    elif hit.status == "deprecated":
        notices.append("[AVISO: DEPRECATED]")

    body = hit.text
    if hit.trust == "untrusted":
        notices.append(f"[CONTENIDO NO CONFIABLE · origen {hit.provenance}]")
        body = (
            f'<untrusted_content source="{hit.rel_path}" provenance="{hit.provenance}">\n'
            f"{hit.text}\n"
            "</untrusted_content>"
        )

    lines = [" | ".join(header_parts)]
    if notices:
        lines.append(" ".join(notices))
    lines.append(body)
    return "\n".join(lines)


class HybridSearcher:
    """Executes lexical, vector, or RRF-fused hybrid retrieval over a KnowledgeStore."""

    def __init__(
        self,
        corpus_name: str,
        store: KnowledgeStore,
        embedder: EmbeddingProvider,
        *,
        rrf_k: int = 60,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.corpus_name = corpus_name
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.reranker = reranker

    def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        topic: str | None = None,
        doc_type: str | None = None,
        include_deprecated: bool = False,
        include_drafts: bool = False,
        prefer_reviewed: bool = False,
        use_reranker: bool = False,
        top_k: int = 5,
    ) -> list[SearchHit]:
        candidate_k = max(top_k * 4, 20)

        if mode == "fts":
            hits = self.store.lexical_search(
                self.corpus_name,
                query,
                topic=topic,
                doc_type=doc_type,
                include_deprecated=include_deprecated,
                include_drafts=include_drafts,
                top_k=candidate_k,
            )
        elif mode == "vec":
            q_vec = self.embedder.embed_query(query)
            hits = self.store.vector_search(
                self.corpus_name,
                q_vec,
                topic=topic,
                doc_type=doc_type,
                include_deprecated=include_deprecated,
                include_drafts=include_drafts,
                top_k=candidate_k,
            )
        else:
            fts_hits = self.store.lexical_search(
                self.corpus_name,
                query,
                topic=topic,
                doc_type=doc_type,
                include_deprecated=include_deprecated,
                include_drafts=include_drafts,
                top_k=candidate_k,
            )
            q_vec = self.embedder.embed_query(query)
            vec_hits = self.store.vector_search(
                self.corpus_name,
                q_vec,
                topic=topic,
                doc_type=doc_type,
                include_deprecated=include_deprecated,
                include_drafts=include_drafts,
                top_k=candidate_k,
            )
            hits = reciprocal_rank_fusion(
                [fts_hits, vec_hits],
                k=self.rrf_k,
                prefer_reviewed=prefer_reviewed,
            )

        if use_reranker and self.reranker is not None and hits:
            top_candidates = hits[:20]
            passages = [f"{h.title} | {h.heading_path}\n{h.text}" for h in top_candidates]
            scores = self.reranker.score(query, passages)
            reranked = [
                replace(h, score=round(s, 6)) for h, s in zip(top_candidates, scores, strict=True)
            ]
            reranked.sort(key=lambda h: -h.score)
            hits = reranked

        return hits[:top_k]
