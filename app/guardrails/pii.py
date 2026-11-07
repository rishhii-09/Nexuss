"""Detect and redact common PII and credential patterns without logging matches."""
from __future__ import annotations

import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
)
# Grouped digits with separators; Luhn is applied before treating as a card.
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ \-]?){13,19}(?!\d)")
# Require a typical phone shape so short IDs and years are ignored.
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s./-]?)?(?:\(?\d{3}\)?[\s./-]?)\d{3}[\s./-]?\d{4}(?!\d)"
)
_API_KEY_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token)\b\s*[:=]\s*"
        r"['\"]?[A-Za-z0-9_\-]{16,}"
    ),
)

_PLACEHOLDERS = {
    "email": "[EMAIL]",
    "phone": "[PHONE]",
    "card": "[CARD]",
    "api_key": "[API_KEY]",
}


@dataclass(frozen=True)
class PiiMatch:
    """Span of a finding. The matched value is intentionally omitted."""

    kind: str
    start: int
    end: int


def luhn_valid(digits: str) -> bool:
    """Return True when ``digits`` passes the Luhn checksum."""
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    alternate = False
    for char in reversed(digits):
        number = ord(char) - 48
        if alternate:
            number *= 2
            if number > 9:
                number -= 9
        total += number
        alternate = not alternate
    return total % 10 == 0


def _overlaps(start: int, end: int, taken: list[tuple[int, int]]) -> bool:
    return any(start < existing_end and end > existing_start for existing_start, existing_end in taken)


def detect_emails(text: str) -> list[PiiMatch]:
    return [PiiMatch("email", m.start(), m.end()) for m in _EMAIL_RE.finditer(text)]


def detect_cards(text: str) -> list[PiiMatch]:
    matches: list[PiiMatch] = []
    for match in _CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if luhn_valid(digits):
            matches.append(PiiMatch("card", match.start(), match.end()))
    return matches


def detect_api_keys(text: str) -> list[PiiMatch]:
    matches: list[PiiMatch] = []
    taken: list[tuple[int, int]] = []
    for pattern in _API_KEY_PATTERNS:
        for match in pattern.finditer(text):
            if _overlaps(match.start(), match.end(), taken):
                continue
            taken.append((match.start(), match.end()))
            matches.append(PiiMatch("api_key", match.start(), match.end()))
    matches.sort(key=lambda item: item.start)
    return matches


def detect_phones(text: str) -> list[PiiMatch]:
    matches: list[PiiMatch] = []
    for match in _PHONE_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 10 <= len(digits) <= 15 and not luhn_valid(digits):
            matches.append(PiiMatch("phone", match.start(), match.end()))
    return matches


def detect_pii(text: str, *, include_api_keys: bool = True) -> list[PiiMatch]:
    """Find PII spans. Cards and keys are claimed first so phones skip those digits."""
    matches: list[PiiMatch] = []
    taken: list[tuple[int, int]] = []
    detectors = [detect_cards, detect_emails]
    if include_api_keys:
        detectors.append(detect_api_keys)
    detectors.append(detect_phones)
    for detector in detectors:
        for match in detector(text):
            if _overlaps(match.start, match.end, taken):
                continue
            taken.append((match.start, match.end))
            matches.append(match)
    matches.sort(key=lambda item: item.start)
    return matches


def redact_pii(text: str, matches: list[PiiMatch] | None = None, *, include_api_keys: bool = True) -> str:
    """Replace findings with placeholders. Matched values are not returned or logged."""
    if matches is None:
        matches = detect_pii(text, include_api_keys=include_api_keys)
    if not matches:
        return text
    parts: list[str] = []
    cursor = 0
    for match in matches:
        parts.append(text[cursor : match.start])
        parts.append(_PLACEHOLDERS[match.kind])
        cursor = match.end
    parts.append(text[cursor:])
    return "".join(parts)
