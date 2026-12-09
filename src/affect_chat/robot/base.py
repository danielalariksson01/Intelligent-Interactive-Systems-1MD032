"""What a dialogue (free chat today, the interview state machine later) can ask
the robot to do. Turn-based: every call does one thing and returns when done.

`FurhatRobot` implements this for the Virtual Furhat; `ConsoleRobot` and
`ScriptedRobot` implement it for working and testing without Furhat.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

# Why listening ended. The first four come from Furhat's `response.listen.end`.
SPEECH_END = "speech_end"  # the user spoke and then went quiet
SILENCE = "silence_timeout"  # nobody started speaking in time
STOPPED = "stopped"  # stop_listening() was called
ROBOT_SPEAK = "robot_speak"  # Furhat started speaking
MAX_DURATION = "max_duration"  # the answer ran past max_seconds
ERROR = "error"


@dataclass(frozen=True)
class ListenSettings:
    """How long to wait. Override per call, e.g. longer pauses for interview answers."""

    no_speech_timeout: float = 8.0  # give up if nobody starts speaking within this
    end_speech_timeout: float = 1.2  # this much silence ends the utterance
    max_seconds: float = 180.0  # hard cap on one utterance


@dataclass
class Heard:
    """One user utterance, as recognised by Furhat's built-in ASR.

    Times are wall-clock seconds (``time.time()``), so later they can be lined
    up with webcam perception timestamps. ``speech_ended_at`` is when the user
    stopped talking, not when Furhat finished waiting out the silence.
    """

    text: str
    cause: str
    listen_started_at: float
    speech_started_at: float | None = None
    speech_ended_at: float | None = None
    # True if Furhat never said when speech began, so the start was estimated
    # from the number of words (see FurhatRobot.listen).
    start_estimated: bool = False

    @property
    def is_silence(self) -> bool:
        return not self.text.strip()

    @property
    def duration(self) -> float | None:
        if self.speech_started_at is None or self.speech_ended_at is None:
            return None
        return max(0.0, self.speech_ended_at - self.speech_started_at)


# Optional callback for live text while the user talks (e.g. to nod).
PartialHandler = Callable[[str], Awaitable[None]]


class Robot(Protocol):
    async def connect(self) -> None: ...

    async def disconnect(self) -> None: ...

    async def say(self, text: str) -> None:
        """Speak and return when the utterance is finished."""
        ...

    async def listen(
        self, settings: ListenSettings | None = None, on_partial: PartialHandler | None = None
    ) -> Heard:
        """Listen for one utterance and return what was heard (text may be empty)."""
        ...

    async def stop_speaking(self) -> None: ...

    async def gesture(self, name: str) -> None:
        """Start a gesture (e.g. "Nod", "Smile") without waiting for it to finish."""
        ...

    async def look_at(self, x: float, y: float, z: float) -> None:
        """Turn the head towards a point (metres: x right, y up, z forward)."""
        ...

    async def look_at_user(self) -> None: ...
