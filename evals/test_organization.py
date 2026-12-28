"""Living Organization Evaluation (`evals/test_organization.py`).

Evaluates 3-tier duplicate detection (MinHash/LSH + semantic cosine) precision/recall
over `evals/organization.jsonl`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rva.dedup import MinHashLSH, calibrate_threshold
from rva.embeddings import HashEmbeddingProvider


def test_organization_dedup_precision_and_recall() -> None:
    dataset = Path("evals/organization.jsonl")
    cases = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lsh = MinHashLSH(num_perm=128, bands=16, shingle_k=3)
    embedder = HashEmbeddingProvider(dim=384)
    scored: list[tuple[float, bool]] = []
    for case in cases:
        if case["kind"] != "dedup":
            continue
        sig_a = lsh.signature(case["text_a"])
        sig_b = lsh.signature(case["text_b"])
        mh_sim = lsh.estimate_jaccard(sig_a, sig_b)
        vecs = embedder.embed_passages([case["text_a"], case["text_b"]])
        cos_sim = float(np.dot(vecs[0], vecs[1]))
        scored.append((max(mh_sim, cos_sim), bool(case["expected_dup"])))

    grid = calibrate_threshold(scored, thresholds=[0.40, 0.55, 0.70])
    best = max(grid, key=lambda row: row["f1"])
    assert best["precision"] >= 0.90
    assert best["recall"] >= 0.90
