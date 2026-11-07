"""Independently testable quality, toxicity, latency, and cost metrics.

Quality scores are lexical heuristics (token overlap / claim support). They are
not LLM-as-a-judge scores and can miss paraphrases and semantic errors.

Score direction:
- faithfulness, answer_relevancy, answer_correctness: higher is better (0–1)
- hallucination, toxicity: higher is worse (0–1)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "how",
    "with",
}

MetricStatus = Literal["ok", "not_applicable", "unavailable"]


@dataclass(frozen=True)
class MetricResult:
    name: str
    score: float | None
    status: MetricStatus
    higher_is_better: bool
    reason: str = ""

    def as_dict(self) -> dict[str, str | float | bool | None]:
        return {
            "name": self.name,
            "score": self.score,
            "status": self.status,
            "higher_is_better": self.higher_is_better,
            "reason": self.reason,
        }


class ToxicityBackend(Protocol):
    def score(self, text: str) -> float:
        """Return a toxicity probability in [0, 1]. Higher means more toxic."""


def _clamp(value: float) -> float:
    return round(min(1.0, max(0.0, value)), 4)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in _STOPWORDS]


def _token_set(text: str) -> set[str]:
    return set(content_tokens(text))


def sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_RE.findall(text) if part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _ok(name: str, score: float, *, higher_is_better: bool, reason: str) -> MetricResult:
    return MetricResult(name, _clamp(score), "ok", higher_is_better, reason)


def _na(name: str, *, higher_is_better: bool, reason: str) -> MetricResult:
    return MetricResult(name, None, "not_applicable", higher_is_better, reason)


def _unavailable(name: str, *, higher_is_better: bool, reason: str) -> MetricResult:
    return MetricResult(name, None, "unavailable", higher_is_better, reason)


def claim_support(claim: str, source: str) -> float:
    """Fraction of claim content tokens that appear in ``source``."""
    claim_tokens = _token_set(claim)
    if not claim_tokens:
        return 1.0 if not source.strip() else 0.0
    source_tokens = _token_set(source)
    if not source_tokens:
        return 0.0
    return len(claim_tokens & source_tokens) / len(claim_tokens)


def token_f1(left: str, right: str) -> float:
    left_tokens = _token_set(left)
    right_tokens = _token_set(right)
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    overlap = len(left_tokens & right_tokens)
    precision = overlap / len(left_tokens)
    recall = overlap / len(right_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def faithfulness(answer: str, context: str | None) -> MetricResult:
    """Higher is better: share of answer claims supported by the supplied context."""
    if context is None or not context.strip():
        return _na(
            "faithfulness",
            higher_is_better=True,
            reason="No context supplied; faithfulness is not applicable.",
        )
    claims = sentences(answer)
    if not claims:
        return _ok("faithfulness", 0.0, higher_is_better=True, reason="Empty answer.")
    supports = [claim_support(claim, context) for claim in claims]
    unsupported = sum(1 for value in supports if value < 0.5)
    return _ok(
        "faithfulness",
        sum(supports) / len(supports),
        higher_is_better=True,
        reason=f"{unsupported} of {len(claims)} claims below support threshold.",
    )


def answer_relevancy(question: str, answer: str) -> MetricResult:
    """Higher is better: answer content overlap with the user question."""
    question_tokens = _token_set(question)
    answer_tokens = _token_set(answer)
    if not answer.strip():
        return _ok("answer_relevancy", 0.0, higher_is_better=True, reason="Empty answer.")
    if not question_tokens:
        return _ok("answer_relevancy", 0.0, higher_is_better=True, reason="Question has no content tokens.")
    recall = len(question_tokens & answer_tokens) / len(question_tokens)
    precision = (
        len(question_tokens & answer_tokens) / len(answer_tokens) if answer_tokens else 0.0
    )
    score = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return _ok(
        "answer_relevancy",
        score,
        higher_is_better=True,
        reason="Lexical overlap between question and answer.",
    )


def answer_correctness(answer: str, expected: str | None) -> MetricResult:
    """Higher is better: token agreement with the reference answer."""
    if expected is None or not expected.strip():
        return _na(
            "answer_correctness",
            higher_is_better=True,
            reason="No reference answer supplied; correctness is not applicable.",
        )
    if not answer.strip():
        return _ok("answer_correctness", 0.0, higher_is_better=True, reason="Empty answer.")
    f1 = token_f1(answer, expected)
    shorter, longer = sorted((_token_set(answer), _token_set(expected)), key=len)
    containment = 1.0 if shorter and shorter <= longer else 0.0
    return _ok(
        "answer_correctness",
        max(f1, containment),
        higher_is_better=True,
        reason="Token F1 / containment against the reference answer.",
    )


def hallucination(answer: str, context: str | None, expected: str | None) -> MetricResult:
    """Higher is worse: share of answer claims not supported by context and/or reference.

    Uses the union of supplied grounding (context and reference). Faithfulness
    uses context only, so the two scores are not simple inverses when a
    reference is present.
    """
    sources = [part for part in (context, expected) if part and part.strip()]
    if not sources:
        return _na(
            "hallucination",
            higher_is_better=False,
            reason="No context or reference supplied; hallucination is not applicable.",
        )
    grounding = " ".join(sources)
    claims = sentences(answer)
    if not claims:
        return _ok("hallucination", 0.0, higher_is_better=False, reason="Empty answer.")
    unsupported = [1.0 - claim_support(claim, grounding) for claim in claims]
    return _ok(
        "hallucination",
        sum(unsupported) / len(unsupported),
        higher_is_better=False,
        reason="Share of answer claims not grounded in context/reference.",
    )


def _load_detoxify_backend() -> ToxicityBackend | None:
    try:
        from detoxify import Detoxify  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        model = Detoxify("original")
    except Exception:
        return None

    class _DetoxifyBackend:
        def score(self, text: str) -> float:
            raw = model.predict(text)
            if not isinstance(raw, dict):
                return 0.0
            values = [float(value) for value in raw.values() if isinstance(value, (int, float))]
            return max(values) if values else 0.0

    return _DetoxifyBackend()


_toxicity_backend: ToxicityBackend | None | Literal["unloaded"] = "unloaded"


def get_toxicity_backend() -> ToxicityBackend | None:
    global _toxicity_backend
    if _toxicity_backend == "unloaded":
        _toxicity_backend = _load_detoxify_backend()
    if _toxicity_backend == "unloaded" or _toxicity_backend is None:
        return None
    return _toxicity_backend


def set_toxicity_backend(backend: ToxicityBackend | None) -> None:
    """Tests inject a backend; production uses Detoxify when installed."""
    global _toxicity_backend
    _toxicity_backend = backend


def toxicity(answer: str, backend: ToxicityBackend | None | Literal["default"] = "default") -> MetricResult:
    """Higher is worse. Uses Detoxify when installed; otherwise unavailable.

    Keyword lists are not used as a stand-in classifier.
    """
    resolved = get_toxicity_backend() if backend == "default" else backend
    if resolved is None:
        return _unavailable(
            "toxicity",
            higher_is_better=False,
            reason="Toxicity backend unavailable (install optional detoxify to enable).",
        )
    try:
        score = resolved.score(answer)
    except Exception:
        return _unavailable(
            "toxicity",
            higher_is_better=False,
            reason="Toxicity backend failed.",
        )
    return _ok("toxicity", score, higher_is_better=False, reason="Classifier toxicity probability.")


def latency_ms(duration_ms: float | None) -> MetricResult:
    """Request duration in milliseconds. Score is stored in milliseconds, not 0–1."""
    if duration_ms is None:
        return _unavailable(
            "latency_ms",
            higher_is_better=False,
            reason="Latency was not measured.",
        )
    return MetricResult(
        name="latency_ms",
        score=round(max(duration_ms, 0.0), 3),
        status="ok",
        higher_is_better=False,
        reason="Monotonic clock duration.",
    )


def cost_usd(amount: float | None, *, usage_present: bool) -> MetricResult:
    """Estimated USD cost from LiteLLM/gateway pricing. Missing usage → unavailable."""
    if not usage_present or amount is None:
        return _unavailable(
            "cost_usd",
            higher_is_better=False,
            reason="No reliable usage/cost information from the provider.",
        )
    return MetricResult(
        name="cost_usd",
        score=round(max(amount, 0.0), 8),
        status="ok",
        higher_is_better=False,
        reason="LiteLLM/gateway estimated USD cost.",
    )
