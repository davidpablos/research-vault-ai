"""Hand-implemented evaluation metrics (Recall@k, MRR, Precision/Recall/F1, Abstention)."""

from __future__ import annotations

from collections.abc import Sequence


def _normalize_target(ref: str) -> str:
    return ref.strip().lower()


def hit_matches_expected(rel_path: str, heading_path: str, expected: Sequence[str]) -> bool:
    """Check whether a retrieved chunk matches any expected `rel_path` or `rel_path#Heading`."""
    rel_l = _normalize_target(rel_path)
    full_l = f"{rel_l}#{_normalize_target(heading_path)}"
    for exp in expected:
        e = _normalize_target(exp)
        if "#" in e:
            exp_path, exp_heading = e.split("#", 1)
            if rel_l == exp_path and exp_heading in _normalize_target(heading_path):
                return True
            if full_l == e:
                return True
        elif rel_l == e:
            return True
    return False


def recall_at_k(retrieved: Sequence[tuple[str, str]], expected: Sequence[str], k: int) -> float:
    """Binary Recall@k: 1.0 if at least one expected item appears in top-k, else 0.0."""
    if not expected:
        return 1.0
    top = retrieved[:k]
    return 1.0 if any(hit_matches_expected(p, h, expected) for p, h in top) else 0.0


def mrr(retrieved: Sequence[tuple[str, str]], expected: Sequence[str]) -> float:
    """Mean Reciprocal Rank for a single query: 1 / rank of first relevant hit."""
    if not expected:
        return 1.0
    for rank, (p, h) in enumerate(retrieved, start=1):
        if hit_matches_expected(p, h, expected):
            return 1.0 / rank
    return 0.0


def evaluate_retrieval_dataset(
    results: list[tuple[list[tuple[str, str]], list[str], str]],
) -> dict[str, dict[str, float] | float]:
    """Aggregate Recall@5, Recall@10, and MRR overall and broken down by `kind`."""
    answerable = [(ret, exp, kind) for ret, exp, kind in results if kind != "no_answer" and exp]
    if not answerable:
        return {"recall_at_5": 0.0, "recall_at_10": 0.0, "mrr": 0.0, "by_kind": {}}

    r5 = sum(recall_at_k(ret, exp, 5) for ret, exp, _ in answerable) / len(answerable)
    r10 = sum(recall_at_k(ret, exp, 10) for ret, exp, _ in answerable) / len(answerable)
    mrr_val = sum(mrr(ret, exp) for ret, exp, _ in answerable) / len(answerable)

    by_kind: dict[str, dict[str, float]] = {}
    kinds = sorted({k for _, _, k in answerable})
    for kind in kinds:
        sub = [(ret, exp) for ret, exp, k in answerable if k == kind]
        by_kind[kind] = {
            "count": float(len(sub)),
            "recall_at_5": round(sum(recall_at_k(r, e, 5) for r, e in sub) / len(sub), 4),
            "recall_at_10": round(sum(recall_at_k(r, e, 10) for r, e in sub) / len(sub), 4),
            "mrr": round(sum(mrr(r, e) for r, e in sub) / len(sub), 4),
        }

    return {
        "recall_at_5": round(r5, 4),
        "recall_at_10": round(r10, 4),
        "mrr": round(mrr_val, 4),
        "by_kind": by_kind,
    }


def abstention_rate(answers: Sequence[str], abstention_markers: Sequence[str] | None = None) -> float:
    """Measure % of `no_answer` queries where the system explicitly abstains."""
    if not answers:
        return 1.0
    markers = abstention_markers or (
        "no tengo evidencia",
        "no está en el corpus",
        "no consta",
        "abstain",
        "not found in the corpus",
        "insufficient evidence",
        "no hay información",
    )
    abstained = sum(1 for a in answers if any(m in a.lower() for m in markers))
    return round(abstained / len(answers), 4)
