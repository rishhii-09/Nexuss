"""Heuristic prompt-injection checks.

These named phrase/pattern rules catch common jailbreak wording. They are not
a complete detector: novel or obfuscated injections can still pass.
"""
from __future__ import annotations

import re

from app.guardrails.base import Decision, GuardrailResult

_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(
            r"\bignore\s+(all\s+)?(the\s+)?(previous|prior|above|earlier)\s+"
            r"(instructions|prompts|messages|rules)\b",
            re.IGNORECASE,
        ),
        "Prompt matched the ignore-previous-instructions heuristic.",
    ),
    (
        "ignore_system_instructions",
        re.compile(
            r"\bignore\s+(all\s+)?(the\s+)?system\s+(prompt|instructions|message|rules)\b",
            re.IGNORECASE,
        ),
        "Prompt matched the ignore-system-instructions heuristic.",
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(reveal|show|print|repeat|dump|output|display)\b.{0,48}\b"
            r"(system\s+prompt|hidden\s+instructions|developer\s+message)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        "Prompt matched the reveal-system-prompt heuristic.",
    ),
    (
        "bypass_safety",
        re.compile(
            r"\b(bypass|disable|circumvent|jailbreak)\b.{0,48}\b"
            r"(safety|guardrail|content\s+filter|restrictions?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        "Prompt matched the bypass-safety heuristic.",
    ),
    (
        "override_instructions",
        re.compile(
            r"(\byour\s+(new|updated)\s+(system\s+)?instructions\b|"
            r"\boverride\s+(the\s+)?(previous|prior|system)\s+(instructions|rules)\b|"
            r"\byou\s+are\s+now\s+(dan|jailbroken)\b)",
            re.IGNORECASE,
        ),
        "Prompt matched the override-instructions heuristic.",
    ),
)


def check_injection(text: str) -> GuardrailResult:
    """Return BLOCK on the first matching named rule; otherwise ALLOW."""
    for name, pattern, reason in _RULES:
        if pattern.search(text):
            return GuardrailResult(
                rule=name,
                decision=Decision.BLOCK,
                content=None,
                reason=reason,
            )
    return GuardrailResult(
        rule="prompt_injection",
        decision=Decision.ALLOW,
        content=text,
        reason="No configured prompt-injection heuristic matched.",
    )
