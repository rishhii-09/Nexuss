"""Shared guardrail types. Additional rules should return these structures."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Decision(str, Enum):
    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of a single rule or of a pipeline that composed several rules.

    ``content`` is the safe/modified text when the decision is ALLOW or REDACT.
    It is never the original sensitive match. ``reason`` is safe to log or return.
    """

    rule: str
    decision: Decision
    content: str | None = None
    reason: str = ""


class GuardrailBlockedError(Exception):
    """Raised when a pipeline decides the request or response must not continue."""

    def __init__(self, result: GuardrailResult, *, stage: str) -> None:
        self.result = result
        self.stage = stage
        super().__init__(result.reason or result.rule)


def severity(decision: Decision) -> int:
    return {Decision.ALLOW: 0, Decision.REDACT: 1, Decision.BLOCK: 2}[decision]


def worst(*results: GuardrailResult) -> GuardrailResult:
    """Pick the most severe result; later ties keep the later rule (pipeline order)."""
    chosen = results[0]
    for result in results[1:]:
        if severity(result.decision) >= severity(chosen.decision):
            chosen = result
    return chosen
