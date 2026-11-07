"""OpenAI-compatible chat completions endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, StreamingResponse

from app.budget import enforce_budget
from app.config import Settings, get_settings
from app.guardrails import GuardrailBlockedError, check_input, check_output
from app.guardrails.output_checks import (
    parse_sse_chunks,
    rewrite_sse_lines,
    stream_delta_text,
)
from app.models import ApiKey
from app.observability.metrics import record_guardrail_decision
from app.observability.request_context import get_request_id
from app.routing import UpstreamError, open_stream, run_complete, stream_body
from app.schemas import ChatCompletionRequest

router = APIRouter(tags=["chat"])


def _error_response(exc: UpstreamError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": "The upstream provider request failed.",
                "type": "upstream_error",
                "code": exc.status_code,
                "request_id": get_request_id(),
            }
        },
    )


def _guardrail_response(exc: GuardrailBlockedError) -> JSONResponse:
    record_guardrail_decision(exc.stage, exc.result.decision.value, exc.result.rule)
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": exc.result.reason,
                "type": "guardrail_blocked",
                "code": 400,
                "request_id": get_request_id(),
            }
        },
    )


def _apply_input(request: ChatCompletionRequest, settings: Settings) -> ChatCompletionRequest:
    gated, result = check_input(
        request,
        enabled=settings.guardrails_enabled,
        max_prompt_chars=settings.guardrails_max_prompt_chars,
        injection_policy=settings.guardrails_injection_policy,
        pii_policy=settings.guardrails_input_pii_policy,
    )
    record_guardrail_decision("input", result.decision.value, result.rule)
    return gated


@router.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    api_key: ApiKey = Depends(enforce_budget),
):
    settings = get_settings()
    aliases = settings.model_alias_map

    try:
        request = _apply_input(request, settings)
    except GuardrailBlockedError as exc:
        return _guardrail_response(exc)

    if request.stream:
        try:
            handle = await open_stream(request, settings, aliases, api_key.id)
        except UpstreamError as exc:
            return _error_response(exc)
        inspect_output = (
            settings.guardrails_enabled and settings.guardrails_output_pii_policy != "allow"
        )
        if not inspect_output:
            return StreamingResponse(
                stream_body(handle, request, api_key.id),
                media_type="text/event-stream",
            )
        # Buffer the upstream SSE so output policy can BLOCK with HTTP 400
        # (secrets never reach the client) or REDACT before the first byte.
        # Trade-off: time-to-first-token becomes time-to-last-token while
        # output inspection is on. Disable output PII policy (allow) to keep
        # incremental streaming.
        lines = [line async for line in stream_body(handle, request, api_key.id)]
        assembled = {"choices": [{"message": {"content": stream_delta_text(parse_sse_chunks(lines))}}]}
        try:
            rewritten, result = check_output(
                assembled,
                enabled=True,
                pii_policy=settings.guardrails_output_pii_policy,
            )
        except GuardrailBlockedError as exc:
            return _guardrail_response(exc)
        record_guardrail_decision("output", result.decision.value, result.rule)
        if result.decision.value == "redact":
            redacted = rewritten["choices"][0]["message"]["content"]
            lines = rewrite_sse_lines(lines, redacted)
        return StreamingResponse(iter(lines), media_type="text/event-stream")

    try:
        result = await run_complete(request, settings, aliases, api_key.id)
    except UpstreamError as exc:
        return _error_response(exc)
    try:
        result, output = check_output(
            result,
            enabled=settings.guardrails_enabled,
            pii_policy=settings.guardrails_output_pii_policy,
        )
    except GuardrailBlockedError as exc:
        return _guardrail_response(exc)
    record_guardrail_decision("output", output.decision.value, output.rule)
    return JSONResponse(content=result)
