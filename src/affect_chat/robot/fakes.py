"""Stand-ins for Furhat, for working and testing without the Virtual Furhat.

- `ConsoleRobot`: prints what Furhat would say; you type what you would say.
  An empty line counts as silence.
- `ScriptedRobot`: replays prepared answers instantly and records every call.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable

from affect_chat.robot.base import (
    SILENCE,
    SPEECH_END,
    Heard,
    ListenSettings,
    PartialHandler,
)


class ConsoleRobot:
    def __init__(self, show_gestures: bool = True) -> None:
        self.show_gestures = show_gestures

    async def connect(self) -> None:
        print("[console robot] Type what you would say. Empty line = silence. Ctrl+C quits.\n")

    async def disconnect(self) -> None:
        pass

    async def say(self, text: str) -> None:
        if text.strip():
            print(f"FURHAT: {text}")

    async def listen(
        self, settings: ListenSettings | None = None, on_partial: PartialHandler | None = None
    ) -> Heard:
        started = time.time()
        text = await asyncio.to_thread(input, "YOU:    ")
        if not text.strip():
            return Heard("", SILENCE, started)
        if on_partial is not None:
            await on_partial(text)
        return Heard(text, SPEECH_END, started, started, time.time())

    async def stop_speaking(self) -> None:
        pass

    async def gesture(self, name: str) -> None:
        if self.show_gestures:
            print(f"        *{name}*")

    async def look_at(self, x: float, y: float, z: float) -> None:
        pass

    async def look_at_user(self) -> None:
        pass


class ScriptedRobot:
    """Answers each listen() with the next prepared reply ("" = silence).

    ``actions`` records every call as ``(kind, value)`` so tests can check them.
    """

    def __init__(self, replies: Iterable[str], seconds_per_word: float = 0.4) -> None:
        self.replies = list(replies)
        self.seconds_per_word = seconds_per_word
        self.actions: list[tuple[str, str]] = []

    async def connect(self) -> None:
        self.actions.append(("connect", ""))

    async def disconnect(self) -> None:
        self.actions.append(("disconnect", ""))

    async def say(self, text: str) -> None:
        self.actions.append(("say", text))

    async def listen(
        self, settings: ListenSettings | None = None, on_partial: PartialHandler | None = None
    ) -> Heard:
        self.actions.append(("listen", ""))
        now = time.time()
        text = self.replies.pop(0) if self.replies else ""
        if not text:
            return Heard("", SILENCE, now)
        if on_partial is not None:
            await on_partial(text)
        return Heard(text, SPEECH_END, now, now, now + len(text.split()) * self.seconds_per_word)

    async def stop_speaking(self) -> None:
        self.actions.append(("stop", ""))

    async def gesture(self, name: str) -> None:
        self.actions.append(("gesture", name))

    async def look_at(self, x: float, y: float, z: float) -> None:
        self.actions.append(("look", f"{x},{y},{z}"))

    async def look_at_user(self) -> None:
        self.actions.append(("look", "user"))

    def said(self) -> list[str]:
        return [value for kind, value in self.actions if kind == "say"]
