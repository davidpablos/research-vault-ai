"""Living Layer-1 Retrieval Evaluation Gate over PostgreSQL + pgvector (`evals/test_retrieval.py`).

Compares `fts` (tsvector + pg_trgm), `vec` (pgvector HNSW), and `hybrid` (RRF) on
`evals/fixtures/` + `evals/retrieval.jsonl` and enforces Recall@5 / MRR regression thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path

from evals.metrics import abstention_rate, evaluate_retrieval_dataset
from rva.config import CorpusProfile
from rva.embeddings import HashEmbeddingProvider
from rva.index import CorpusIndexer
from rva.search import HybridSearcher
from rva.storage.postgres import PostgresStore


def test_retrieval_eval_gate_across_modes(
    tmp_path: Path,
    pg_corpus_and_store: tuple[str, PostgresStore],
) -> None:
    corpus_name, store = pg_corpus_and_store
    fixtures_dir = Path("evals/fixtures").resolve()
    dataset_path = Path("evals/retrieval.jsonl").resolve()
    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    profile = CorpusProfile(
        name=corpus_name,
        write_root=tmp_path / "w",
        read_roots=(fixtures_dir,),
        state_dir=tmp_path / "state",
        database_url=store.database_url,
        embed_model="hash-ngram-384",
    )
    profile.ensure_write_structure()
    embedder = HashEmbeddingProvider(dim=384)
    CorpusIndexer(profile, store, embedder).index()

    searcher = HybridSearcher(profile.name, store, embedder)
    metrics_by_mode: dict[str, dict] = {}
    for mode in ("fts", "vec", "hybrid"):
        eval_rows = []
        for c in cases:
            hits = searcher.search(c["query"], mode=mode, top_k=10)  # type: ignore[arg-type]
            retrieved = [(h.rel_path, h.heading_path) for h in hits]
            eval_rows.append((retrieved, c["expected"], c["kind"]))
        metrics_by_mode[mode] = evaluate_retrieval_dataset(eval_rows)

    # Regression gate: hybrid RRF over PostgreSQL + pgvector must pass Recall@5 and MRR thresholds
    assert metrics_by_mode["hybrid"]["recall_at_5"] >= 0.85
    assert metrics_by_mode["hybrid"]["mrr"] >= 0.70
    assert metrics_by_mode["fts"]["recall_at_5"] >= 0.70

    assert abstention_rate(["No tengo evidencia en el corpus sobre paella valenciana."]) == 1.0
