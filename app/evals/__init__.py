"""Offline LLM evaluation and model comparison."""
from app.evals.dataset import EvalCase, EvalDataset
from app.evals.evaluator import CaseResult, evaluate_response
from app.evals.runner import EvalRun, EvalRunner, compare_models

__all__ = [
    "CaseResult",
    "EvalCase",
    "EvalDataset",
    "EvalRun",
    "EvalRunner",
    "compare_models",
    "evaluate_response",
]
