"""Delivery scores per question, computed in Python (board box "Scoring + critique").

Every score is 1-5 and comes from something measured:

| Score       | Measured                                              | 5 when                    |
| ----------- | ----------------------------------------------------- | ------------------------- |
| length      | seconds of speech (question + follow-up)              | 30-120 s                  |
| pace        | words per minute while speaking                       | 110-170 wpm               |
| fillers     | filler words per minute (the LLM finds them, Python counts) | under 2 per minute  |
| eye_contact | share of frames looking at Furhat                     | 50-85 % (staring is not the goal) |
| smiling     | share of frames smiling (above the talking baseline)  | 10-60 %                   |
| composure   | share of frames not nervous or tense                  | 5 at 100 %, 1 at 0 %      |
| head        | head movement (std of yaw and pitch, degrees)         | under 3 degrees           |

The bands are first guesses (11 Dec), like the perception thresholds: change
them here. Webcam scores are missing (None) without a webcam or a face.
Furhat's speech recogniser often drops "um" and "uh", so filler counts are a
lower bound.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

# (low, high, step): 5 inside [low, high], one point less per `step` outside, at least 1.
LENGTH_BAND = (30.0, 120.0, 15.0)  # seconds
PACE_BAND = (110.0, 170.0, 20.0)  # words per minute
EYE_CONTACT_BAND = (0.50, 0.85, 0.10)
SMILING_BAND = (0.10, 0.60, 0.10)
FILLERS_PER_MINUTE = (2.0, 4.0, 6.0, 9.0)  # upper limits for 5, 4, 3, 2
HEAD_MOVEMENT_DEG = (3.0, 6.0, 10.0, 15.0)  # upper limits for 5, 4, 3, 2
MIN_FRAMES = 5  # fewer webcam frames than this: no webcam scores


def band_score(value: float, low: float, high: float, step: float) -> int:
    """5 inside the band, one point less per ``step`` outside it, at least 1."""
    if low <= value <= high:
        return 5
    distance = low - value if value < low else value - high
    return max(1, 5 - math.ceil(distance / step - 1e-9))


def ladder_score(value: float, limits: tuple[float, float, float, float]) -> int:
    """5 below the first limit, 4 below the second, ... 1 above the last."""
    for score, limit in zip((5, 4, 3, 2), limits):
        if value < limit:
            return score
    return 1


def count_fillers(text: str, fillers: dict[str, int] | list[str]) -> int:
    """How many filler words there are. The LLM says which words were fillers and
    how often (it can tell "like" the filler from "like" the verb); Python checks
    that each one really occurs that often in the text and caps it there."""
    if isinstance(fillers, list):
        fillers = {f: 10**6 for f in fillers}
    total = 0
    for phrase, claimed in fillers.items():
        phrase = str(phrase).strip().lower()
        if not phrase:
            continue
        found = len(re.findall(rf"(?<![\w']){re.escape(phrase)}(?![\w'])", text.lower()))
        try:
            claimed = int(claimed)
        except (TypeError, ValueError):
            claimed = found
        total += min(found, max(claimed, 0))
    return total


@dataclass
class Delivery:
    """What was measured for one question and the scores from it."""

    seconds: float
    words: int
    words_per_minute: float | None
    filler_count: int | None = None
    fillers_per_minute: float | None = None
    eye_contact: float | None = None  # share of frames
    smiling: float | None = None
    composure: float | None = None
    head_movement: float | None = None  # degrees
    frames: int = 0
    scores: dict[str, int | None] | None = None

    def as_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        """For the LLM prompts: plain words, webcam numbers marked as uncertain."""
        parts = [f"spoke for {self.seconds:.0f} seconds ({self.words} words"]
        if self.words_per_minute:
            parts[0] += f", {self.words_per_minute:.0f} words per minute"
        parts[0] += ")"
        if self.eye_contact is not None:
            parts.append(
                f"webcam estimate (uncertain): looked at the interviewer {self.eye_contact:.0%} of the time, "
                f"smiled {self.smiling:.0%} of the time, composed or confident {self.composure:.0%} of the time"
            )
        return "; ".join(parts)


def _std(values: list[float]) -> float:
    values = [v for v in values if v is not None and not math.isnan(v)]
    if len(values) < 2:
        return math.nan
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def measure(texts: list[str], seconds: float, frames: list[dict]) -> Delivery:
    """Measure one question's answers. ``frames``: `PerceptionTimeline.frame_details`
    while the person spoke (all answers to the question)."""
    words = sum(len(t.split()) for t in texts)
    wpm = words / seconds * 60 if seconds >= 3 else None
    delivery = Delivery(seconds=round(seconds, 1), words=words,
                        words_per_minute=round(wpm, 1) if wpm else None, frames=len(frames))
    if len(frames) >= MIN_FRAMES:
        n = len(frames)
        delivery.eye_contact = round(sum(f["eye_contact"] for f in frames) / n, 3)
        delivery.smiling = round(sum(f["smiling"] for f in frames) / n, 3)
        delivery.composure = round(sum(f["state"] in ("composed", "confident") for f in frames) / n, 3)
        movement = max(_std([f["head_yaw"] for f in frames]), _std([f["head_pitch"] for f in frames]))
        delivery.head_movement = None if math.isnan(movement) else round(movement, 2)
    delivery.scores = score(delivery)
    return delivery


def add_fillers(delivery: Delivery, texts: list[str], fillers: dict[str, int] | list[str]) -> Delivery:
    """Add the filler count once the LLM's content assessment is back."""
    delivery.filler_count = sum(count_fillers(t, fillers) for t in texts)
    minutes = delivery.seconds / 60
    delivery.fillers_per_minute = round(delivery.filler_count / minutes, 2) if minutes >= 0.05 else None
    delivery.scores = score(delivery)
    return delivery


def score(d: Delivery) -> dict[str, int | None]:
    return {
        "length": band_score(d.seconds, *LENGTH_BAND),
        "pace": band_score(d.words_per_minute, *PACE_BAND) if d.words_per_minute else None,
        "fillers": ladder_score(d.fillers_per_minute, FILLERS_PER_MINUTE)
        if d.fillers_per_minute is not None else None,
        "eye_contact": band_score(d.eye_contact, *EYE_CONTACT_BAND) if d.eye_contact is not None else None,
        "smiling": band_score(d.smiling, *SMILING_BAND) if d.smiling is not None else None,
        "composure": 1 + round(4 * d.composure) if d.composure is not None else None,
        "head": ladder_score(d.head_movement, HEAD_MOVEMENT_DEG) if d.head_movement is not None else None,
    }


def mean_score(scores: dict[str, int | None] | None) -> float | None:
    values = [v for v in (scores or {}).values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(sum(values) / len(values), 1) if values else None
