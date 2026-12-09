"""Emotion labels and the interview states they map to (project specification).

The emotion head (Tea's, trained on FER2013) predicts 7 emotions. The dialogue
works with 4 interview states:

    fear, sad, surprise -> nervous      neutral -> composed
    happy               -> confident    angry, disgust -> tense

Below a confidence threshold the state defaults to composed, because a weak
guess should not make Furhat treat the person as nervous (spec, issue 1).
"""

from __future__ import annotations

from enum import StrEnum

# Output order of the trained head. Must match TeasTest/ML.py and EmotionRecognizer.py.
EMOTIONS: tuple[str, ...] = ("neutral", "happy", "sad", "surprise", "fear", "disgust", "angry")


class AffectState(StrEnum):
    NERVOUS = "nervous"
    COMPOSED = "composed"
    CONFIDENT = "confident"
    TENSE = "tense"


EMOTION_TO_STATE: dict[str, AffectState] = {
    "fear": AffectState.NERVOUS,
    "sad": AffectState.NERVOUS,
    "surprise": AffectState.NERVOUS,
    "neutral": AffectState.COMPOSED,
    "happy": AffectState.CONFIDENT,
    "angry": AffectState.TENSE,
    "disgust": AffectState.TENSE,
}

# First guess: 7 classes average to ~0.14 each, so 0.4 is a clear winner.
# Calibrate on the group's own webcam recordings.
DEFAULT_CONFIDENCE_THRESHOLD = 0.4


def to_state(emotion: str, confidence: float, threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> AffectState:
    if confidence < threshold:
        return AffectState.COMPOSED
    return EMOTION_TO_STATE.get(emotion, AffectState.COMPOSED)
