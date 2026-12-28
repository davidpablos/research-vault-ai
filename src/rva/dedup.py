"""3-tier duplicate detector (`dedup.py`): Exact SHA-256 + Hand-implemented MinHash/LSH + Semantic cosine.

Implemented from first principles (Leskovec et al., Mining of Massive Datasets ch. 3) so
every piece of shingling, permutation hashing, LSH banding, and threshold calibration is transparent.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

# Large Mersenne prime (2^61 - 1) for universal hashing h(x) = (a*x + b) % P
_MERSENNE_PRIME = (1 << 61) - 1
_WORD_RE = re.compile(r"[a-zA-Z0-9áéíóúüñ]+", re.IGNORECASE)


@dataclass(frozen=True)
class DuplicateMatch:
    source_a: str
    source_b: str
    tier: str  # exact | near_minhash | semantic
    score: float


def word_shingles(text: str, k: int = 3) -> set[str]:
    """Build k-word shingles from normalized text."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _shingle_hash(shingle: str) -> int:
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _MERSENNE_PRIME


class MinHashLSH:
    """Hand-implemented MinHash signature generator + LSH banding index."""

    def __init__(
        self,
        num_perm: int = 128,
        bands: int = 16,
        shingle_k: int = 3,
        seed: int = 42,
    ) -> None:
        if num_perm % bands != 0:
            raise ValueError(f"num_perm ({num_perm}) must be divisible by bands ({bands})")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.shingle_k = shingle_k

        rng = np.random.default_rng(seed)
        # Universal hash coefficients: a in [1, P-1], b in [0, P-1]
        self._a = rng.integers(1, (1 << 31) - 1, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, (1 << 31) - 1, size=num_perm, dtype=np.uint64)
        self._signatures: dict[str, np.ndarray] = {}
        self._buckets: list[dict[bytes, list[str]]] = [{} for _ in range(bands)]

    def signature(self, text: str) -> np.ndarray:
        """Compute a `num_perm`-length MinHash signature over word shingles."""
        shingles = word_shingles(text, k=self.shingle_k)
        if not shingles:
            return np.full(self.num_perm, _MERSENNE_PRIME, dtype=np.uint64)

        hashes = np.array([_shingle_hash(s) for s in shingles], dtype=np.uint64)
        # Broadcast: (num_shingles, 1) * (1, num_perm) -> min over shingles
        # Compute in Python int-safe vectorized arithmetic modulo 2^61-1 via uint64-safe reduction
        sig = np.full(self.num_perm, _MERSENNE_PRIME, dtype=np.uint64)
        a_list = [int(x) for x in self._a]
        b_list = [int(x) for x in self._b]
        for h in hashes.tolist():
            vals = np.array(
                [(a * h + b) % _MERSENNE_PRIME for a, b in zip(a_list, b_list, strict=True)],
                dtype=np.uint64,
            )
            np.minimum(sig, vals, out=sig)
        return sig

    @staticmethod
    def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float(np.mean(sig_a == sig_b))

    def add(self, doc_id: str, text: str) -> np.ndarray:
        sig = self.signature(text)
        self._signatures[doc_id] = sig
        for band_idx in range(self.bands):
            start = band_idx * self.rows
            band_key = sig[start : start + self.rows].tobytes()
            bucket = self._buckets[band_idx].setdefault(band_key, [])
            if doc_id not in bucket:
                bucket.append(doc_id)
        return sig

    def query(self, text: str, *, threshold: float = 0.55) -> list[tuple[str, float]]:
        sig = self.signature(text)
        candidates: set[str] = set()
        for band_idx in range(self.bands):
            start = band_idx * self.rows
            band_key = sig[start : start + self.rows].tobytes()
            candidates.update(self._buckets[band_idx].get(band_key, []))

        hits: list[tuple[str, float]] = []
        for cid in sorted(candidates):
            sim = self.estimate_jaccard(sig, self._signatures[cid])
            if sim >= threshold:
                hits.append((cid, round(sim, 4)))
        hits.sort(key=lambda kv: -kv[1])
        return hits


def detect_duplicates(
    documents: dict[str, str],
    *,
    embeddings: dict[str, np.ndarray] | None = None,
    minhash_threshold: float = 0.55,
    semantic_threshold: float = 0.88,
) -> list[DuplicateMatch]:
    """Run 3-tier deduplication (exact sha256 -> MinHash/LSH -> semantic cosine)."""
    matches: list[DuplicateMatch] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_pair(a: str, b: str, tier: str, score: float) -> None:
        key = (min(a, b), max(a, b))
        if key not in seen_pairs and a != b:
            seen_pairs.add(key)
            matches.append(DuplicateMatch(key[0], key[1], tier, round(score, 4)))

    # Tier 1: Exact SHA-256
    by_hash: dict[str, list[str]] = {}
    for doc_id, text in sorted(documents.items()):
        h = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
        by_hash.setdefault(h, []).append(doc_id)
    for ids in by_hash.values():
        if len(ids) > 1:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    _add_pair(ids[i], ids[j], "exact", 1.0)

    # Tier 2: Near-duplicate MinHash + LSH
    lsh = MinHashLSH(num_perm=128, bands=16, shingle_k=3)
    for doc_id, text in sorted(documents.items()):
        for other_id, sim in lsh.query(text, threshold=minhash_threshold):
            _add_pair(doc_id, other_id, "near_minhash", sim)
        lsh.add(doc_id, text)

    # Tier 3: Semantic cosine similarity between document vectors
    if embeddings:
        doc_ids = sorted(embeddings)
        if len(doc_ids) >= 2:
            mat = np.vstack([embeddings[d] for d in doc_ids]).astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            mat = mat / norms
            sim_mat = mat @ mat.T
            n = len(doc_ids)
            for i in range(n):
                for j in range(i + 1, n):
                    sim = float(sim_mat[i, j])
                    if sim >= semantic_threshold:
                        _add_pair(doc_ids[i], doc_ids[j], "semantic", sim)

    return matches


def calibrate_threshold(
    labeled_pairs: list[tuple[float, bool]],
    thresholds: list[float] | None = None,
) -> list[dict[str, float]]:
    """Compute precision/recall/F1 across thresholds for dedup calibration (evals)."""
    grid = thresholds or [round(0.4 + 0.05 * i, 2) for i in range(12)]
    results: list[dict[str, float]] = []
    for thr in grid:
        tp = sum(1 for score, is_dup in labeled_pairs if score >= thr and is_dup)
        fp = sum(1 for score, is_dup in labeled_pairs if score >= thr and not is_dup)
        fn = sum(1 for score, is_dup in labeled_pairs if score < thr and is_dup)
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        results.append(
            {
                "threshold": thr,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )
    return results
