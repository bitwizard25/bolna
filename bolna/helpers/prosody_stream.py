"""Streaming prosody, pause, and spoken-normalization engine for Bolna voice agents.

Two core responsibilities inside the live call pipeline:
1. Caller-driven turn prosody (`infer_caller_prosody`): detects caller distress/urgency
   from the user turn so empathetic turns open with a brief breath pause and calmer pace,
   while normal turns run at default speed with zero added latency.
2. Agent-driven streaming segmentation (`ProsodyStreamProcessor`): processes LLM text
   chunks incrementally, holding back only incomplete boundary tokens (such as split
   Indian rupee amounts `₹1,24,500`, split booking IDs `BK-9482-731`, or `[pause:...]`),
   emitting TTS-ready `ProsodySegment`s with clean `display_text` for transcripts and
   `ConversationHistory` so nothing about tone or spoken expansions leaks into history.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

_DISTRESS_PATTERNS = (
    re.compile(r"\blost\s+my\s+job\b", re.IGNORECASE),
    re.compile(r"\blaid\s+off\b", re.IGNORECASE),
    re.compile(r"\bcan(?:'|no)?t\s+pay\b", re.IGNORECASE),
    re.compile(r"\bunable\s+to\s+pay\b", re.IGNORECASE),
    re.compile(r"\bno\s+income\b", re.IGNORECASE),
    re.compile(r"\bsalary\s+(?:is\s+)?delayed\b", re.IGNORECASE),
    re.compile(r"\bmedical\s+emergency\b", re.IGNORECASE),
    re.compile(r"\bfamily\s+emergency\b", re.IGNORECASE),
)

_URGENCY_PATTERNS = (
    re.compile(r"\bi(?:'m|\s+am)\s+driving\b", re.IGNORECASE),
    re.compile(r"\bmake\s+it\s+quick\b", re.IGNORECASE),
    re.compile(r"\bin\s+a\s+hurry\b", re.IGNORECASE),
)

_PROSODY_TAG_RE = re.compile(r"\[(?:pause:\d+ms|speed:[0-9.]+|tone:[a-z_]+)\]\s*", re.IGNORECASE)
_RUPEE_RE = re.compile(r"(?:₹|Rs\.?\s*)(\d[\d,]*(?:\.\d{1,2})?)\b")
_BOOKING_ID_RE = re.compile(r"\b([A-Z]{2,5}(?:-[A-Z0-9]{2,6}){1,4})\b")
_SENTENCE_BREAK_RE = re.compile(r"^(.*?[.?!।॥]+)(?:\s+(.*))?$", re.DOTALL)

# Trailing incomplete tokens that must wait for the next chunk before emitting:
# - partial rupee amount like "₹", "₹1,", "₹1,24", "Rs.", "Rs. 12"
# - partial booking/reference ID like "BK-", "BK-94", "BK-9482-"
# - partial prosody tag like "[pau"
_INCOMPLETE_TAIL_RE = re.compile(
    r"(?:"
    r"\[[^\]]*$"
    r"|(?:₹|Rs\.?)\s*[\d,]*\.?\d*$"
    r"|[A-Z]{2,5}(?:-[A-Z0-9]{0,6})+$"
    r")$"
)


@dataclass(frozen=True)
class TurnProsody:
    tone: str = "neutral"
    speed: float = 1.0
    pause_before_ms: int = 0
    empathy_pause_after_ms: int = 0


@dataclass(frozen=True)
class ProsodySegment:
    """One speakable unit emitted from the streaming LLM output."""

    display_text: str
    spoken_text: str
    speed: float = 1.0
    pause_before_ms: int = 0
    pause_after_ms: int = 0


def infer_caller_prosody(user_text: str | None) -> TurnProsody:
    """Infer turn-level prosody from the caller's latest utterance."""
    if not user_text:
        return TurnProsody()
    if any(p.search(user_text) for p in _DISTRESS_PATTERNS):
        return TurnProsody(
            tone="empathetic",
            speed=0.86,
            pause_before_ms=350,
            empathy_pause_after_ms=500,
        )
    if any(p.search(user_text) for p in _URGENCY_PATTERNS):
        return TurnProsody(
            tone="brisk",
            speed=1.10,
            pause_before_ms=0,
            empathy_pause_after_ms=0,
        )
    return TurnProsody()


def strip_prosody_tags(text: str) -> str:
    """Remove any internal prosody markers so transcripts and history stay clean."""
    if not text:
        return ""
    cleaned = _PROSODY_TAG_RE.sub("", text)
    return re.sub(r" {2,}", " ", cleaned).strip()


_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _two_digits(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] if ones == 0 else f"{_TENS[tens]}-{_ONES[ones]}"


def _three_digits(n: int) -> str:
    hundreds, rem = divmod(n, 100)
    parts: list[str] = []
    if hundreds:
        parts.append(f"{_ONES[hundreds]} hundred")
    if rem:
        parts.append(_two_digits(rem))
    return " ".join(parts) if parts else "zero"


def indian_number_to_words(n: int) -> str:
    """Convert a non-negative integer into Indian numbering words (crore/lakh/thousand)."""
    if n == 0:
        return "zero"
    parts: list[str] = []
    crores, rem = divmod(n, 10_000_000)
    if crores:
        parts.append(f"{indian_number_to_words(crores)} crore")
    lakhs, rem = divmod(rem, 100_000)
    if lakhs:
        parts.append(f"{_two_digits(lakhs)} lakh")
    thousands, rem = divmod(rem, 1_000)
    if thousands:
        parts.append(f"{_two_digits(thousands)} thousand")
    if rem:
        parts.append(_three_digits(rem))
    return " ".join(parts)


def format_rupees_spoken(amount_str: str) -> str:
    """Format an Indian rupee amount string (e.g. '1,24,500' or '8,500.50') into spoken words."""
    raw = amount_str.replace(",", "")
    if "." in raw:
        whole_s, paise_s = raw.split(".", 1)
        paise_s = (paise_s + "0")[:2]
    else:
        whole_s, paise_s = raw, ""
    whole = int(whole_s) if whole_s else 0
    unit = "rupee" if whole == 1 else "rupees"
    spoken = f"{indian_number_to_words(whole)} {unit}"
    if paise_s and int(paise_s) > 0:
        paise = int(paise_s)
        spoken += f" and {_two_digits(paise)} paise"
    return spoken


def format_id_groups_spoken(identifier: str) -> list[str]:
    """Split a booking/reference ID (e.g. 'BK-9482-731') into clear spaced groups."""
    groups: list[str] = []
    for part in identifier.split("-"):
        groups.append(" ".join(list(part)))
    return groups


def _has_special_entity(text: str) -> bool:
    return bool(_RUPEE_RE.search(text) or _BOOKING_ID_RE.search(text))


class ProsodyStreamProcessor:
    """Incrementally turns streamed LLM chunks into prosody-aware TTS segments."""

    def __init__(self, turn_prosody: TurnProsody | None = None):
        self.turn_prosody = turn_prosody or TurnProsody()
        self._buffer = ""
        self._emitted_any = False
        self._first_sentence_done = False

    def reset(self, turn_prosody: TurnProsody | None = None) -> None:
        if turn_prosody is not None:
            self.turn_prosody = turn_prosody
        self._buffer = ""
        self._emitted_any = False
        self._first_sentence_done = False

    def feed(self, chunk: str, final: bool = False) -> list[ProsodySegment]:
        if chunk:
            self._buffer += chunk
        if not self._buffer:
            return []

        if final:
            ready = self._buffer
            self._buffer = ""
        else:
            ready, self._buffer = self._split_ready(self._buffer)

        if not ready:
            return []

        clean_ready = strip_prosody_tags(ready)
        if not clean_ready:
            return []

        return self._segment_text(clean_ready)

    def _split_ready(self, text: str) -> tuple[str, str]:
        """Emit as much as possible immediately while holding only incomplete boundary tokens."""
        m = _INCOMPLETE_TAIL_RE.search(text)
        if m:
            cut = m.start()
            return text[:cut], text[cut:]
        return text, ""

    def _segment_text(self, text: str) -> list[ProsodySegment]:
        segments: list[ProsodySegment] = []
        # For empathetic turns, split off the first sentence so we can insert an intentional pause after it.
        if (
            self.turn_prosody.tone == "empathetic"
            and not self._first_sentence_done
            and self.turn_prosody.empathy_pause_after_ms > 0
        ):
            m = _SENTENCE_BREAK_RE.match(text.lstrip())
            if m:
                first_sent = m.group(1).strip()
                rest = (m.group(2) or "").strip()
                self._first_sentence_done = True
                segments.extend(
                    self._emit_with_entities(
                        first_sent,
                        base_speed=self.turn_prosody.speed,
                        first_pause_before_ms=self._consume_initial_pause(),
                        trailing_pause_ms=self.turn_prosody.empathy_pause_after_ms,
                    )
                )
                if rest:
                    segments.extend(
                        self._emit_with_entities(
                            rest,
                            base_speed=min(0.92, self.turn_prosody.speed + 0.04),
                            first_pause_before_ms=0,
                            trailing_pause_ms=0,
                        )
                    )
                return segments

        base_speed = self.turn_prosody.speed
        if self.turn_prosody.tone == "empathetic" and self._first_sentence_done:
            base_speed = min(0.92, self.turn_prosody.speed + 0.04)

        segments.extend(
            self._emit_with_entities(
                text,
                base_speed=base_speed,
                first_pause_before_ms=self._consume_initial_pause(),
                trailing_pause_ms=0,
            )
        )
        return segments

    def _consume_initial_pause(self) -> int:
        if not self._emitted_any:
            self._emitted_any = True
            return self.turn_prosody.pause_before_ms
        return 0

    def _emit_with_entities(
        self,
        text: str,
        *,
        base_speed: float,
        first_pause_before_ms: int,
        trailing_pause_ms: int,
    ) -> list[ProsodySegment]:
        if not _has_special_entity(text):
            return [
                ProsodySegment(
                    display_text=text,
                    spoken_text=text,
                    speed=base_speed,
                    pause_before_ms=first_pause_before_ms,
                    pause_after_ms=trailing_pause_ms,
                )
            ]

        # Collect non-overlapping entity spans (rupee amounts and structured booking IDs).
        matches: list[tuple[int, int, str, str]] = []
        for m in _RUPEE_RE.finditer(text):
            matches.append((m.start(), m.end(), "rupee", m.group(1)))
        for m in _BOOKING_ID_RE.finditer(text):
            matches.append((m.start(), m.end(), "id", m.group(1)))
        matches.sort(key=lambda item: item[0])

        out: list[ProsodySegment] = []
        cursor = 0
        for start, end, kind, val in matches:
            if start < cursor:
                continue
            prefix = text[cursor:start].strip()
            if prefix:
                out.append(
                    ProsodySegment(
                        display_text=prefix,
                        spoken_text=prefix,
                        speed=base_speed,
                        pause_before_ms=first_pause_before_ms if not out else 0,
                        pause_after_ms=0,
                    )
                )
            raw_token = text[start:end]
            if kind == "rupee":
                out.append(
                    ProsodySegment(
                        display_text=raw_token,
                        spoken_text=format_rupees_spoken(val),
                        speed=min(base_speed, 0.88),
                        pause_before_ms=first_pause_before_ms if (not out and first_pause_before_ms > 0) else 80,
                        pause_after_ms=140,
                    )
                )
            else:
                groups = format_id_groups_spoken(val)
                for idx, grp in enumerate(groups):
                    out.append(
                        ProsodySegment(
                            display_text=raw_token if idx == 0 else "",
                            spoken_text=grp,
                            speed=min(base_speed, 0.88),
                            pause_before_ms=(first_pause_before_ms if (not out and first_pause_before_ms > 0) else 80) if idx == 0 else 0,
                            pause_after_ms=140 if idx == len(groups) - 1 else 120,
                        )
                    )
            cursor = end

        suffix = text[cursor:].strip()
        if suffix:
            out.append(
                ProsodySegment(
                    display_text=suffix,
                    spoken_text=suffix,
                    speed=base_speed,
                    pause_before_ms=first_pause_before_ms if not out else 0,
                    pause_after_ms=trailing_pause_ms,
                )
            )
        elif out and trailing_pause_ms > 0:
            last = out[-1]
            out[-1] = ProsodySegment(
                display_text=last.display_text,
                spoken_text=last.spoken_text,
                speed=last.speed,
                pause_before_ms=last.pause_before_ms,
                pause_after_ms=max(last.pause_after_ms, trailing_pause_ms),
            )

        return out
