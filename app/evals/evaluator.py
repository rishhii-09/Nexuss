"""Compose metric results for a single model response."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.evals.dataset import EvalCase
from app.evals.metrics import (
    MetricResult,
    answer_correctness,
    answer_relevancy,
    cost_usd,
    faithfulness,
    hallucination,
    latency_ms,
    toxicity,
)


@dataclass
class CaseResult:
    model: str
    provider: str
    case_id: str
    status: str
    faithfulness: MetricResult
    answer_relevancy: MetricResult
    answer_correctness: MetricResult
    hallucination: MetricResult
    toxicity: MetricResult
    latency: MetricResult
    cost: MetricResult
    error: str | None = None
    unavailable: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        metrics = {
            "faithfulness": self.faithfulness.as_dict(),
            "answer_relevancy": self.answer_relevancy.as_dict(),
            "answer_correctness": self.answer_correctness.as_dict(),
            "hallucination": self.hallucination.as_dict(),
            "toxicity": self.toxicity.as_dict(),
            "latency_ms": self.latency.as_dict(),
            "cost_usd": self.cost.as_dict(),
        }
        return {
            "model": self.model,
            "provider": self.provider,
            "case_id": self.case_id,
            "status": self.status,
            "metrics": metrics,
            "error": self.error,
            "unavailable": self.unavailable,
        }


def _unavailable_map(*results: MetricResult) -> dict[str, str]:
    return {
        result.name: result.reason
        for result in results
        if result.status in {"not_applicable", "unavailable"}
    }


def evaluate_response(
    case: EvalCase,
    answer: str,
    *,
    model: str,
    provider: str,
    latency_ms_value: float | None,
    cost_value: float | None,
    usage_present: bool,
    status: str = "ok",
    error: str | None = None,
) -> CaseResult:
    """Score one generated answer. Missing metrics do not fail the evaluation."""
    faith = faithfulness(answer, case.context)
    relevancy = answer_relevancy(case.question, answer)
    correctness = answer_correctness(answer, case.expected)
    halluc = hallucination(answer, case.context, case.expected)
    toxic = toxicity(answer)
    latency = latency_ms(latency_ms_value)
    cost = cost_usd(cost_value, usage_present=usage_present)
    return CaseResult(
        model=model,
        provider=provider,
        case_id=case.id,
        status=status,
        faithfulness=faith,
        answer_relevancy=relevancy,
        answer_correctness=correctness,
        hallucination=halluc,
        toxicity=toxic,
        latency=latency,
        cost=cost,
        error=error,
        unavailable=_unavailable_map(faith, relevancy, correctness, halluc, toxic, latency, cost),
    )
