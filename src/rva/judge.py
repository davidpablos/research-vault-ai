"""Module 4.4 — Calibrated binary LLM-as-a-Judge for faithfulness evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from rva.llm import LLMClient


class FaithfulnessVerdict(BaseModel):
    """Binary faithfulness judgment with explicit reasoning."""

    faithful: bool = Field(
        ...,
        description="True ONLY if every factual claim in the answer is directly supported by the cited chunks.",
    )
    unsupported_claims: list[str] = Field(default_factory=list)
    reasoning: str = Field(..., min_length=1)


@dataclass(frozen=True)
class JudgeCalibrationMetrics:
    total: int
    accuracy: float
    tpr: float  # true positive rate (sensitivity on faithful answers)
    tnr: float  # true negative rate (specificity on unfaithful answers)


FAITHFULNESS_JUDGE_PROMPT = """You are a strict faithfulness evaluator for a RAG system.
Given a Question, Retrieved Context Chunks, and a Model Answer:
- Return `faithful=true` ONLY if every factual claim in the answer is entailed by the chunks
  (or the answer properly abstains when context is insufficient).
- Return `faithful=false` if ANY claim is fabricated, contradicts the chunks, or extrapolates
  beyond the provided evidence.
List every unsupported claim explicitly."""


class FaithfulnessJudge:
    """Binary faithfulness evaluator calibrated against human-labeled examples."""

    def __init__(self, llm: LLMClient, *, model: str | None = None) -> None:
        self.llm = llm
        self.model = model

    def evaluate(self, question: str, chunks: list[str], answer: str) -> FaithfulnessVerdict:
        context = "\n\n---\n\n".join(chunks)
        prompt = f"Question: {question}\n\nRetrieved Context:\n{context}\n\nModel Answer:\n{answer}"
        verdict, _ = self.llm.generate_structured(
            system=FAITHFULNESS_JUDGE_PROMPT,
            prompt=prompt,
            schema=FaithfulnessVerdict,
            model=self.model,
            component="faithfulness_judge",
        )
        return verdict


def compute_judge_calibration(
    predictions: list[bool],
    ground_truth: list[bool],
) -> JudgeCalibrationMetrics:
    """Measure agreement between LLM judge and human labels (accuracy, TPR, TNR)."""
    if len(predictions) != len(ground_truth) or not predictions:
        raise ValueError("predictions and ground_truth must have equal non-zero length.")
    tp = sum(1 for p, g in zip(predictions, ground_truth, strict=True) if p and g)
    tn = sum(1 for p, g in zip(predictions, ground_truth, strict=True) if not p and not g)
    fp = sum(1 for p, g in zip(predictions, ground_truth, strict=True) if p and not g)
    fn = sum(1 for p, g in zip(predictions, ground_truth, strict=True) if not p and g)
    total = len(predictions)
    return JudgeCalibrationMetrics(
        total=total,
        accuracy=round((tp + tn) / total, 4),
        tpr=round(tp / (tp + fn), 4) if (tp + fn) else 1.0,
        tnr=round(tn / (tn + fp), 4) if (tn + fp) else 1.0,
    )
