"""Inspect provider responses for leaked credentials and configured PII."""
from __future__ import annotations

import copy
import json
from typing import Any, Literal

from app.guardrails.base import Decision, GuardrailBlockedError, GuardrailResult
from app.guardrails.pii import detect_pii, redact_pii

Policy = Literal["allow", "redact", "block"]


def _choice_text(choice: dict[str, Any]) -> str:
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    delta = choice.get("delta") or {}
    delta_content = delta.get("content")
    return delta_content if isinstance(delta_content, str) else ""


def response_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    return "\n".join(_choice_text(choice) for choice in choices if isinstance(choice, dict))


def _rewrite_choice(choice: dict[str, Any]) -> dict[str, Any]:
    message = choice.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        message["content"] = redact_pii(message["content"])
    elif isinstance(message, dict) and isinstance(message.get("content"), list):
        rewritten = []
        for part in message["content"]:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                rewritten.append({**part, "text": redact_pii(part["text"])})
            else:
                rewritten.append(part)
        message["content"] = rewritten
    delta = choice.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
        delta["content"] = redact_pii(delta["content"])
    return choice


def check_output(
    payload: dict[str, Any],
    *,
    enabled: bool,
    pii_policy: Policy,
) -> tuple[dict[str, Any], GuardrailResult]:
    """Return a possibly rewritten copy of ``payload``. Metadata is preserved."""
    if not enabled or pii_policy == "allow":
        return payload, GuardrailResult(
            rule="output",
            decision=Decision.ALLOW,
            content=None,
            reason="Output guardrails skipped.",
        )

    text = response_text(payload)
    matches = detect_pii(text)
    if not matches:
        return payload, GuardrailResult(
            rule="output_pii",
            decision=Decision.ALLOW,
            content=text,
            reason="No configured output PII or credentials matched.",
        )
    if pii_policy == "block":
        result = GuardrailResult(
            rule="output_pii",
            decision=Decision.BLOCK,
            reason="Model output contained configured sensitive patterns.",
        )
        raise GuardrailBlockedError(result, stage="output")

    rewritten = copy.deepcopy(payload)
    for choice in rewritten.get("choices") or []:
        if isinstance(choice, dict):
            _rewrite_choice(choice)
    return rewritten, GuardrailResult(
        rule="output_pii",
        decision=Decision.REDACT,
        content=response_text(rewritten),
        reason="Output PII was replaced with placeholders.",
    )


def stream_delta_text(chunks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str):
                parts.append(content)
            message = choice.get("message") or {}
            message_content = message.get("content")
            if isinstance(message_content, str):
                parts.append(message_content)
    return "".join(parts)


def parse_sse_chunks(lines: list[str]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for line in lines:
        payload = line.strip()
        if not payload.startswith("data:"):
            continue
        data = payload[5:].strip()
        if data == "[DONE]":
            continue
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            chunks.append(parsed)
    return chunks


def rewrite_sse_lines(lines: list[str], redacted_text: str) -> list[str]:
    """Replace streamed assistant text with one redacted content chunk.

    Original chunk metadata (id, model, usage) is kept when present. Incremental
    deltas are collapsed because placeholders cannot be aligned to token splits.
    """
    chunks = parse_sse_chunks(lines)
    template = next((chunk for chunk in chunks if chunk.get("choices")), {})
    usage_chunk = next((chunk for chunk in reversed(chunks) if chunk.get("usage")), None)
    content_chunk = {
        "id": template.get("id", "chatcmpl-guardrail"),
        "object": template.get("object", "chat.completion.chunk"),
        "created": template.get("created", 0),
        "model": template.get("model", ""),
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": redacted_text},
                "finish_reason": "stop",
            }
        ],
    }
    if "gateway" in template:
        content_chunk["gateway"] = template["gateway"]
    out = [f"data: {json.dumps(content_chunk)}\n\n"]
    if usage_chunk is not None:
        out.append(f"data: {json.dumps({'choices': [], 'usage': usage_chunk['usage']})}\n\n")
    out.append("data: [DONE]\n\n")
    return out
