"""Run evaluation datasets against one or more models. Offline / on-demand only."""
from __future__ import annotations

import statistics
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from app.evals.dataset import EvalCase, EvalDataset
from app.evals.evaluator import CaseResult, evaluate_response
from app.schemas import ChatCompletionRequest, ChatMessage

CompleteFn = Callable[[ChatCompletionRequest, str, float], Awaitable[dict]]
CostFn = Callable[[str, int, int], float]


def _assistant_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _usage(payload: dict[str, Any]) -> tuple[bool, int, int]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return False, 0, 0
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    return True, prompt, completion


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 6) if values else None


@dataclass
class EvalRun:
    id: str
    dataset_name: str
    models: list[str]
    results: list[CaseResult] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dataset_name": self.dataset_name,
            "models": self.models,
            "results": [result.as_dict() for result in self.results],
            "comparison": compare_models(self.results),
        }


def compare_models(results: list[CaseResult]) -> dict[str, Any]:
    """Per-model aggregates. No overall score is computed (weights are not configured)."""
    by_model: dict[str, list[CaseResult]] = {}
    for result in results:
        by_model.setdefault(result.model, []).append(result)
    report: dict[str, Any] = {}
    quality = (
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "hallucination",
        "toxicity",
    )
    for model, rows in by_model.items():
        entry: dict[str, Any] = {
            "provider": rows[0].provider,
            "cases": len(rows),
            "ok": sum(1 for row in rows if row.status == "ok"),
        }
        for name in quality:
            scores = [
                getattr(row, name).score
                for row in rows
                if getattr(row, name).status == "ok" and getattr(row, name).score is not None
            ]
            entry[name] = {"mean": _mean(scores), "n": len(scores)}
        latency_scores = [
            row.latency.score
            for row in rows
            if row.latency.status == "ok" and row.latency.score is not None
        ]
        cost_scores = [
            row.cost.score for row in rows if row.cost.status == "ok" and row.cost.score is not None
        ]
        entry["latency_ms"] = {"mean": _mean(latency_scores), "n": len(latency_scores)}
        entry["cost_usd"] = {"mean": _mean(cost_scores), "n": len(cost_scores)}
        report[model] = entry
    return report


class EvalRunner:
    """Calls the existing LiteLLM engine unless a complete/cost function is injected."""

    def __init__(
        self,
        *,
        complete: CompleteFn | None = None,
        cost_of: CostFn | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self._complete = complete
        self._cost_of = cost_of
        self.timeout_seconds = timeout_seconds

    async def _complete_fn(self, request: ChatCompletionRequest, model: str, timeout: float) -> dict:
        if self._complete is not None:
            return await self._complete(request, model, timeout)
        from app.engine import acomplete

        return await acomplete(request, model, timeout)

    def _cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        if self._cost_of is not None:
            return self._cost_of(model, prompt_tokens, completion_tokens)
        from app.engine import cost_of

        return cost_of(model, prompt_tokens, completion_tokens)

    def _provider(self, model: str) -> str:
        from app.engine import provider_of

        return provider_of(model)

    def _normalize(self, model: str) -> str:
        from app.engine import normalize_model
        from app.config import get_settings

        return normalize_model(model, get_settings().model_alias_map)

    async def run_case(self, case: EvalCase, model: str) -> CaseResult:
        normalized = self._normalize(model)
        provider = self._provider(normalized)
        request = ChatCompletionRequest(
            model=normalized,
            messages=[ChatMessage(role="user", content=case.question)],
        )
        started = time.perf_counter()
        try:
            payload = await self._complete_fn(request, normalized, self.timeout_seconds)
        except Exception:
            duration = (time.perf_counter() - started) * 1000
            return evaluate_response(
                case,
                "",
                model=normalized,
                provider=provider,
                latency_ms_value=duration,
                cost_value=None,
                usage_present=False,
                status="error",
                error="Provider request failed.",
            )
        duration = (time.perf_counter() - started) * 1000
        usage_present, prompt_tokens, completion_tokens = _usage(payload)
        gateway = payload.get("gateway") if isinstance(payload.get("gateway"), dict) else {}
        cost_value: float | None = None
        if isinstance(gateway, dict) and isinstance(gateway.get("cost_usd"), (int, float)):
            cost_value = float(gateway["cost_usd"])
        elif usage_present:
            cost_value = self._cost(normalized, prompt_tokens, completion_tokens)
        if isinstance(gateway, dict) and isinstance(gateway.get("latency_ms"), (int, float)):
            duration = float(gateway["latency_ms"])
        return evaluate_response(
            case,
            _assistant_text(payload),
            model=normalized,
            provider=provider,
            latency_ms_value=duration,
            cost_value=cost_value,
            usage_present=usage_present or cost_value is not None,
        )

    async def run(self, dataset: EvalDataset, models: list[str]) -> EvalRun:
        if not models:
            raise ValueError("At least one model is required.")
        run = EvalRun(id=str(uuid4()), dataset_name=dataset.name, models=list(models))
        for model in models:
            for case in dataset:
                run.results.append(await self.run_case(case, model))
        return run


_RUNS: dict[str, EvalRun] = {}


def store_run(run: EvalRun) -> EvalRun:
    _RUNS[run.id] = run
    return run


def get_run(run_id: str) -> EvalRun | None:
    return _RUNS.get(run_id)
