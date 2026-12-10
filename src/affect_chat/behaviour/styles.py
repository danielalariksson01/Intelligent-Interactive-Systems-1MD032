"""Furhat's behaviour per affect state: the "Affect state" table from the
dialogue design (board box "Behaviour per affect").

| State     | Pacing                              | Gestures                              | Gaze                         | Tone                     |
| --------- | ----------------------------------- | ------------------------------------- | ---------------------------- | ------------------------ |
| nervous   | sentences <= 15 words, 1 s pauses   | Nod while listening, Smile first      | steady, soft glances away    | warm, reassuring         |
| composed  | normal                              | occasional Nod                        | steady                       | neutral, professional    |
| confident | compact, no pauses                  | BrowRaise on challenge, Thoughtful    | direct                       | direct, crisp, probing   |
| tense     | sentences <= 15 words, 1 s pauses   | Smile, fewer gestures                 | steady, short glances away   | calm, de-escalating      |

Nudge (interview): what Furhat says when the person stays silent after a question:
nervous "Take your time, there's no rush.", composed "Take a moment if you need
to.", confident "Whenever you're ready.", tense "That's okay. Let's take it one
step at a time."

Pacing: neither Furhat API has a speech-rate control, so "slower" means shorter
sentences sent one by one with a pause between them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from affect_chat.perception.affect import AffectState


@dataclass(frozen=True)
class BehaviourStyle:
    state: AffectState
    max_sentence_words: int | None  # split longer sentences; also told to the LLM
    sentence_pause: float  # seconds between separately spoken sentences
    gesture_before_reply: str | None  # before Furhat answers (free chat)
    gesture_before_ask: str | None  # before a question (interview)
    gesture_before_followup: str | None  # before a follow-up (interview)
    listen_nod_interval: float | None  # nod at most every N s while the user talks
    glance_interval: float | None  # soft glance away at most every N s while listening
    tone: str  # how the LLM should word things
    followup_style: str  # "supportive" | "neutral" | "challenging" (interview)
    nudge: str  # said when the person is silent after a question (interview)

    def describe(self) -> str:
        parts = []
        if self.gesture_before_reply:
            parts.append(self.gesture_before_reply.lower())
        if self.max_sentence_words:
            parts.append(f"sentences <= {self.max_sentence_words} words")
        if self.sentence_pause:
            parts.append(f"{self.sentence_pause:g} s pauses")
        if self.listen_nod_interval:
            parts.append(f"nods every {self.listen_nod_interval:g} s")
        if self.glance_interval:
            parts.append("glances away")
        return f"{self.state}: " + (", ".join(parts) if parts else "neutral")

    def llm_instruction(self) -> str:
        """The tone line given to the LLM for one reply."""
        length = f" Keep each sentence under {self.max_sentence_words} words." if self.max_sentence_words else ""
        return f"{self.tone}{length}"


STYLES: dict[AffectState, BehaviourStyle] = {
    AffectState.NERVOUS: BehaviourStyle(
        state=AffectState.NERVOUS, max_sentence_words=15, sentence_pause=1.0,
        gesture_before_reply="Smile", gesture_before_ask="Smile", gesture_before_followup="Smile",
        listen_nod_interval=6.0, glance_interval=12.0,
        tone='Be warm and reassuring, e.g. "No rush", "That\'s a good start".',
        followup_style="supportive",
        nudge="Take your time, there's no rush.",
    ),
    AffectState.COMPOSED: BehaviourStyle(
        state=AffectState.COMPOSED, max_sentence_words=None, sentence_pause=0.0,
        gesture_before_reply=None, gesture_before_ask=None, gesture_before_followup=None,
        listen_nod_interval=15.0, glance_interval=None,
        tone="Be neutral and professional.",
        followup_style="neutral",
        nudge="Take a moment if you need to.",
    ),
    AffectState.CONFIDENT: BehaviourStyle(
        state=AffectState.CONFIDENT, max_sentence_words=None, sentence_pause=0.0,
        gesture_before_reply="Thoughtful", gesture_before_ask=None, gesture_before_followup="BrowRaise",
        listen_nod_interval=None, glance_interval=None,
        tone="Be direct and crisp, with less praise, and probe a little deeper.",
        followup_style="challenging",
        nudge="Whenever you're ready.",
    ),
    AffectState.TENSE: BehaviourStyle(
        state=AffectState.TENSE, max_sentence_words=15, sentence_pause=1.0,
        gesture_before_reply="Smile", gesture_before_ask="Smile", gesture_before_followup=None,
        listen_nod_interval=None, glance_interval=15.0,
        tone='Be calm and de-escalating, e.g. "Let\'s take that one step at a time".',
        followup_style="neutral",
        nudge="That's okay. Let's take it one step at a time.",
    ),
}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str, max_words: int | None = None) -> list[str]:
    """Split into sentences; break sentences longer than ``max_words`` at commas,
    then hard-wrap any clause that is still too long."""
    sentences = [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]
    if max_words is None:
        return sentences
    out: list[str] = []
    for sentence in sentences:
        if len(sentence.split()) <= max_words:
            out.append(sentence)
            continue
        chunk: list[str] = []
        for part in re.split(r"(?<=,)\s+", sentence):
            if chunk and len(" ".join([*chunk, part]).split()) > max_words:
                out.append(" ".join(chunk))
                chunk = []
            chunk.append(part)
        if chunk:
            out.append(" ".join(chunk))
    wrapped: list[str] = []
    for piece in out:
        tokens = piece.split()
        wrapped.extend(" ".join(tokens[i:i + max_words]) for i in range(0, len(tokens), max_words))
    return wrapped
