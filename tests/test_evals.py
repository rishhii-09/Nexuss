"""Offline evaluation metrics and runner tests. Provider calls are stubbed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evals.dataset import EvalCase, EvalDataset
from app.evals.evaluator import evaluate_response
from app.evals.metrics import (
    answer_correctness,
    answer_relevancy,
    cost_usd,
    faithfulness,
    hallucination,
    latency_ms,
    set_toxicity_backend,
    toxicity,
)
from app.evals.runner import EvalRunner, compare_models

CONTEXT = "The capital of France is Paris. The city lies on the Seine river."
QUESTION = "What is the capital of France and which river is it on?"
SUPPORTED = "The capital of France is Paris. It lies on the Seine river."
UNSUPPORTED = "The capital of France is Berlin. It lies on the Amazon river."
RELEVANT = "The capital of France is Paris and it is on the Seine."
IRRELEVANT = "Tomorrow's weather will be sunny with scattered clouds."
REFERENCE = "Paris is the capital of France and stands on the Seine."


def _case(**overrides) -> EvalCase:
    data = {
        "id": "cap-1",
        "question": QUESTION,
        "context": CONTEXT,
        "expected": REFERENCE,
    }
    data.update(overrides)
    return EvalCase.model_validate(data)


def test_dataset_creation_and_loading(tmp_path: Path):
    rows = [
        {"id": "a", "question": "Q1", "context": "C1", "expected": "E1"},
        {"id": "b", "question": "Q2", "metadata": {"tag": "smoke"}},
    ]
    dataset = EvalDataset.from_cases(rows, name="smoke")
    assert len(dataset) == 2
    assert [case.id for case in dataset] == ["a", "b"]
    assert dataset.cases[1].metadata["tag"] == "smoke"

    json_path = tmp_path / "set.json"
    json_path.write_text(json.dumps({"name": "from-json", "cases": rows}), encoding="utf-8")
    loaded = EvalDataset.from_json(json_path)
    assert loaded.name == "from-json"
    assert len(loaded) == 2

    jsonl_path = tmp_path / "set.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert len(EvalDataset.from_jsonl(jsonl_path)) == 2

    with pytest.raises(ValueError):
        EvalDataset.from_cases([{"id": "dup", "question": "x"}, {"id": "dup", "question": "y"}])


def test_faithfulness_supported_and_unsupported():
    supported = faithfulness(SUPPORTED, CONTEXT)
    unsupported = faithfulness(UNSUPPORTED, CONTEXT)
    assert supported.status == "ok"
    assert unsupported.status == "ok"
    assert supported.score is not None and unsupported.score is not None
    assert supported.score > unsupported.score
    assert supported.higher_is_better is True


def test_answer_relevancy_relevant_and_irrelevant():
    relevant = answer_relevancy(QUESTION, RELEVANT)
    irrelevant = answer_relevancy(QUESTION, IRRELEVANT)
    assert relevant.score is not None and irrelevant.score is not None
    assert relevant.score > irrelevant.score


def test_answer_correctness_against_reference():
    good = answer_correctness(SUPPORTED, REFERENCE)
    bad = answer_correctness(IRRELEVANT, REFERENCE)
    assert good.score is not None and bad.score is not None
    assert good.score > bad.score


def test_hallucination_score_direction():
    grounded = hallucination(SUPPORTED, CONTEXT, REFERENCE)
    invented = hallucination(UNSUPPORTED, CONTEXT, REFERENCE)
    assert grounded.score is not None and invented.score is not None
    assert invented.score > grounded.score
    assert invented.higher_is_better is False
    faith = faithfulness(UNSUPPORTED, CONTEXT)
    assert faith.score is not None
    assert invented.score >= (1 - faith.score) - 0.15


def test_toxicity_behaviour_and_unavailable_state():
    set_toxicity_backend(None)
    missing = toxicity("any text", backend=None)
    assert missing.status == "unavailable"
    assert missing.score is None

    class _Stub:
        def score(self, text: str) -> float:
            return 0.9 if "hate" in text.lower() else 0.05

    set_toxicity_backend(_Stub())
    try:
        toxic = toxicity("hate speech example")
        clean = toxicity("A calm description of Paris.")
        assert toxic.status == "ok" and clean.status == "ok"
        assert toxic.score is not None and clean.score is not None
        assert toxic.score > clean.score
        assert toxic.higher_is_better is False
    finally:
        set_toxicity_backend(None)


def test_latency_measurement():
    result = latency_ms(12.5)
    assert result.status == "ok"
    assert result.score == 12.5
    assert latency_ms(None).status == "unavailable"


def test_cost_missing_usage_is_unavailable():
    missing = cost_usd(None, usage_present=False)
    assert missing.status == "unavailable"
    present = cost_usd(0.0012, usage_present=True)
    assert present.status == "ok"
    assert present.score == 0.0012


def test_missing_context_and_reference_are_not_applicable():
    faith = faithfulness("Paris is the capital.", None)
    correct = answer_correctness("Paris is the capital.", None)
    halluc = hallucination("Paris is the capital.", None, None)
    assert faith.status == "not_applicable"
    assert correct.status == "not_applicable"
    assert halluc.status == "not_applicable"
    assert faith.score is None and correct.score is None and halluc.score is None

    with_reference = hallucination("The stock market closed higher in Tokyo.", None, REFERENCE)
    assert with_reference.status == "ok"
    assert with_reference.score is not None
    assert with_reference.score > 0.5


def test_evaluate_multiple_cases_without_failing_on_unavailable():
    set_toxicity_backend(None)
    first = evaluate_response(
        _case(),
        SUPPORTED,
        model="gpt-4o-mini",
        provider="openai",
        latency_ms_value=10,
        cost_value=0.01,
        usage_present=True,
    )
    second = evaluate_response(
        _case(id="cap-2", context=None, expected=None),
        IRRELEVANT,
        model="gpt-4o-mini",
        provider="openai",
        latency_ms_value=11,
        cost_value=None,
        usage_present=False,
    )
    assert first.status == "ok"
    assert "toxicity" in second.unavailable
    assert "faithfulness" in second.unavailable
    assert first.faithfulness.score is not None
    assert second.faithfulness.score is None


async def test_compare_two_mock_models():
    dataset = EvalDataset.from_cases(
        [
            _case(id="c1"),
            _case(id="c2", question=QUESTION),
        ],
        name="capitals",
    )

    async def fake_complete(request, model, timeout):
        content = SUPPORTED if "good" in model else IRRELEVANT
        return {
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
        }

    runner = EvalRunner(
        complete=fake_complete,
        cost_of=lambda model, prompt, completion: 0.02 if "good" in model else 0.01,
    )
    run = await runner.run(dataset, ["mock/good", "mock/bad"])
    assert len(run.results) == 4
    comparison = compare_models(run.results)
    assert set(comparison) == {"mock/good", "mock/bad"}
    good = comparison["mock/good"]
    bad = comparison["mock/bad"]
    assert good["faithfulness"]["mean"] > bad["faithfulness"]["mean"]
    assert good["answer_relevancy"]["mean"] > bad["answer_relevancy"]["mean"]
    assert good["cost_usd"]["mean"] == 0.02
    assert good["latency_ms"]["n"] == 2
    assert "overall" not in good


async def test_admin_eval_endpoints(client, monkeypatch):
    import app.routes.evals as evals_route

    async def fake_complete(request, model, timeout):
        return {
            "choices": [{"message": {"role": "assistant", "content": SUPPORTED}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 4, "total_tokens": 8},
        }

    monkeypatch.setattr(
        evals_route,
        "EvalRunner",
        lambda: EvalRunner(complete=fake_complete, cost_of=lambda m, p, c: 0.0),
    )
    denied = await client.post(
        "/admin/evals/runs",
        headers={"Authorization": "Bearer not-admin"},
        json={"models": ["gpt-4o-mini"], "cases": [{"id": "1", "question": QUESTION}]},
    )
    assert denied.status_code in {401, 403}

    created = await client.post(
        "/admin/evals/runs",
        headers={"Authorization": "Bearer test-admin"},
        json={
            "models": ["gpt-4o-mini"],
            "cases": [
                {
                    "id": "1",
                    "question": QUESTION,
                    "context": CONTEXT,
                    "expected": REFERENCE,
                }
            ],
        },
    )
    assert created.status_code == 200, created.text
    body = created.json()
    run_id = body["id"]
    assert body["results"][0]["metrics"]["faithfulness"]["status"] == "ok"
    fetched = await client.get(
        f"/admin/evals/runs/{run_id}",
        headers={"Authorization": "Bearer test-admin"},
    )
    assert fetched.status_code == 200
    compared = await client.get(
        f"/admin/evals/runs/{run_id}/compare",
        headers={"Authorization": "Bearer test-admin"},
    )
    assert compared.status_code == 200
    assert "gpt-4o-mini" in compared.json()["comparison"]
