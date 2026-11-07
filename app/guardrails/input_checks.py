"""Input pipeline: size checks, injection heuristics, and PII policy."""
from __future__ import annotations

from typing import Any, Literal

from app.guardrails.base import Decision, GuardrailBlockedError, GuardrailResult
from app.guardrails.injection import check_injection
from app.guardrails.pii import detect_pii, redact_pii
from app.schemas import ChatCompletionRequest, ChatMessage

Policy = Literal["allow", "redact", "block"]


def message_text(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "\n".join(parts)


def prompt_text(request: ChatCompletionRequest) -> str:
    return "\n".join(message_text(message.content) for message in request.messages)


def _rewrite_content(
    content: str | list[dict[str, Any]] | None, rewriter
) -> str | list[dict[str, Any]] | None:
    if content is None:
        return None
    if isinstance(content, str):
        return rewriter(content)
    rewritten: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            rewritten.append({**part, "text": rewriter(part["text"])})
        else:
            rewritten.append(part)
    return rewritten


def _with_redacted_messages(request: ChatCompletionRequest) -> ChatCompletionRequest:
    messages: list[ChatMessage] = []
    for message in request.messages:
        data = message.model_dump()
        data["content"] = _rewrite_content(message.content, redact_pii)
        messages.append(ChatMessage(**data))
    return request.model_copy(update={"messages": messages})


def check_input(
    request: ChatCompletionRequest,
    *,
    enabled: bool,
    max_prompt_chars: int,
    injection_policy: Policy,
    pii_policy: Policy,
) -> tuple[ChatCompletionRequest, GuardrailResult]:
    """Validate and optionally rewrite ``request`` before it reaches a provider."""
    if not enabled:
        return request, GuardrailResult(
            rule="guardrails_disabled",
            decision=Decision.ALLOW,
            content=prompt_text(request),
            reason="Guardrails are disabled.",
        )

    text = prompt_text(request)
    if not text.strip():
        result = GuardrailResult(
            rule="empty_prompt",
            decision=Decision.BLOCK,
            reason="Prompt is empty.",
        )
        raise GuardrailBlockedError(result, stage="input")
    if len(text) > max_prompt_chars:
        result = GuardrailResult(
            rule="oversized_prompt",
            decision=Decision.BLOCK,
            reason="Prompt exceeds the configured maximum size.",
        )
        raise GuardrailBlockedError(result, stage="input")

    if injection_policy != "allow":
        injection = check_injection(text)
        if injection.decision is Decision.BLOCK:
            raise GuardrailBlockedError(injection, stage="input")

    if pii_policy == "allow":
        return request, GuardrailResult(
            rule="input",
            decision=Decision.ALLOW,
            content=text,
            reason="Input passed configured checks.",
        )

    matches = detect_pii(text)
    if not matches:
        return request, GuardrailResult(
            rule="input_pii",
            decision=Decision.ALLOW,
            content=text,
            reason="No configured PII patterns matched.",
        )
    if pii_policy == "block":
        result = GuardrailResult(
            rule="input_pii",
            decision=Decision.BLOCK,
            reason="Prompt contained configured sensitive patterns.",
        )
        raise GuardrailBlockedError(result, stage="input")

    redacted_request = _with_redacted_messages(request)
    return redacted_request, GuardrailResult(
        rule="input_pii",
        decision=Decision.REDACT,
        content=prompt_text(redacted_request),
        reason="Prompt PII was replaced with placeholders.",
    )
