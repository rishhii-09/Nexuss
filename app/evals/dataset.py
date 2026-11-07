"""Reusable offline evaluation cases and dataset loading."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """One prompt to score against a model response.

    ``context`` is optional retrieved/grounding text. ``expected`` is an optional
    reference answer. Neither is required for every metric.
    """

    id: str
    question: str
    context: str | None = None
    expected: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalDataset:
    def __init__(self, cases: list[EvalCase], *, name: str = "dataset") -> None:
        if not cases:
            raise ValueError("Evaluation dataset must contain at least one case.")
        ids = [case.id for case in cases]
        if len(ids) != len(set(ids)):
            raise ValueError("Evaluation case ids must be unique.")
        self.name = name
        self.cases = list(cases)

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)

    @classmethod
    def from_cases(
        cls,
        rows: list[EvalCase | dict[str, Any]],
        *,
        name: str = "dataset",
    ) -> EvalDataset:
        cases = [row if isinstance(row, EvalCase) else EvalCase.model_validate(row) for row in rows]
        return cls(cases, name=name)

    @classmethod
    def from_json(cls, path: str | Path) -> EvalDataset:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            name = str(payload.get("name") or Path(path).stem)
            rows = payload.get("cases") or payload.get("test_cases") or []
        elif isinstance(payload, list):
            name = Path(path).stem
            rows = payload
        else:
            raise ValueError("Eval dataset JSON must be a list or an object with cases.")
        if not isinstance(rows, list):
            raise ValueError("Eval dataset cases must be a list.")
        return cls.from_cases(rows, name=name)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> EvalDataset:
        rows: list[dict[str, Any]] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
        return cls.from_cases(rows, name=Path(path).stem)
