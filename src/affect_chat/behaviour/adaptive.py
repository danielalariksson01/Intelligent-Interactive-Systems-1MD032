"""Turns the affect styles into robot actions, using the webcam timeline.

- Before replying: the style comes from how the person seemed *while saying*
  their last utterances (`update(summary)`); Furhat makes that style's gesture
  and speaks in its pacing. The style is sticky: it only changes once
  ``switch_after`` utterances in a row point to the same new state, so one odd
  reading does not flip Furhat between warm and challenging. The first reading
  is taken as it is.
- While listening: nods and soft glances follow the person's *live* state (the
  last 2 s). They only happen while the person is talking: if Furhat sends live
  text, nodding stops when it stops; if it sends none, nodding starts after a
  short delay (``fallback_start``) as a best guess.
- Encouragement while listening: if the person looks away from Furhat for most
  of the last 2 s while talking (calibrated only), Furhat smiles, at most every
  ``encourage_interval`` seconds. Spoken encouragement would cut off Furhat's
  listening, so it is kept non-verbal; the interview says its nudge only when
  the person stays silent.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from affect_chat.behaviour.styles import STYLES, BehaviourStyle, split_sentences
from affect_chat.perception.affect import AffectState
from affect_chat.perception.timeline import PerceptionTimeline, Summary
from affect_chat.robot.base import PartialHandler, Robot


class AdaptiveBehaviour:
    def __init__(
        self,
        robot: Robot,
        timeline: PerceptionTimeline,
        pause_scale: float = 1.0,  # 0 in tests
        glance_position: tuple[float, float, float] = (0.4, -0.15, 1.0),
        glance_seconds: float = 1.0,
        fallback_start: float = 2.0,  # no live text: assume talking after this long
        tick: float = 0.5,
        switch_after: int = 2,  # utterances in a row before the style changes
        encourage_interval: float = 10.0,
    ) -> None:
        self.robot = robot
        self.timeline = timeline
        self.pause_scale = pause_scale
        self.glance_position = glance_position
        self.glance_seconds = glance_seconds
        self.fallback_start = fallback_start
        self.tick = tick
        self.switch_after = switch_after
        self.encourage_interval = encourage_interval
        self.state: AffectState | None = None  # the sticky state behind the current style
        self._candidate: AffectState | None = None  # a new state seen in the last utterance(s) ...
        self._candidate_count = 0  # ... and how many in a row
        self.actions: list[tuple[float, str]] = []  # (time, what) for logs and tests

    # ------------------------------------------------------------------ styles

    @staticmethod
    def style_for(summary: Summary | None) -> BehaviourStyle:
        return STYLES[summary.state] if summary is not None else STYLES[AffectState.COMPOSED]

    def update(self, summary: Summary | None) -> BehaviourStyle:
        """Add how the person seemed in one utterance; returns the (sticky) style to use."""
        if summary is not None:
            seen = summary.state
            if self.state is None:
                self.state = seen
            elif seen is self.state:
                self._candidate, self._candidate_count = None, 0
            else:
                if seen is self._candidate:
                    self._candidate_count += 1
                else:
                    self._candidate, self._candidate_count = seen, 1
                if self._candidate_count >= self.switch_after:
                    self._note(f"style {self.state} -> {seen}")
                    self.state, self._candidate, self._candidate_count = seen, None, 0
        return STYLES[self.state or AffectState.COMPOSED]

    def live_style(self) -> BehaviourStyle:
        return self.style_for(self.timeline.current(speaking=True))

    # ---------------------------------------------------------------- speaking

    async def before_reply(self, style: BehaviourStyle) -> None:
        await self.robot.look_at_user()
        if style.gesture_before_reply:
            self._note(f"gesture {style.gesture_before_reply}")
            await self.robot.gesture(style.gesture_before_reply)

    async def speak(self, text: str, style: BehaviourStyle) -> list[str]:
        """Say ``text`` in the style's pacing; returns the pieces as spoken."""
        pieces = split_sentences(text, style.max_sentence_words)
        if style.sentence_pause <= 0 or len(pieces) <= 1:
            await self.robot.say(" ".join(pieces))
            return [" ".join(pieces)]
        for i, piece in enumerate(pieces):
            if i:
                await asyncio.sleep(style.sentence_pause * self.pause_scale)
            await self.robot.say(piece)
        return pieces

    # --------------------------------------------------------------- listening

    @asynccontextmanager
    async def listening(self) -> AsyncIterator[PartialHandler]:
        """Wrap a robot.listen() call: yields the on_partial handler to pass to it,
        and nods / glances in the background while the person talks."""
        started = time.monotonic()
        seen = {"partial": None}  # time of the last live text, if any

        async def on_partial(_: str) -> None:
            seen["partial"] = time.monotonic()

        def talking(now: float) -> bool:
            if seen["partial"] is not None:
                return now - seen["partial"] < 2.0
            return now - started >= self.fallback_start * max(self.pause_scale, 0.01)

        async def companion() -> None:
            last_nod = last_glance = last_encourage = time.monotonic()
            while True:
                await asyncio.sleep(self.tick * max(self.pause_scale, 0.01))
                now = time.monotonic()
                if not talking(now):
                    continue
                live = self.timeline.current(speaking=True)  # only used while they talk
                style = self.style_for(live)
                scale = max(self.pause_scale, 0.01)
                if live is not None and live.looking_away and                         now - last_encourage >= self.encourage_interval * scale:
                    last_encourage = now
                    self._note("encourage (looking away)")
                    await self.robot.gesture("Smile")
                if style.listen_nod_interval and now - last_nod >= style.listen_nod_interval * scale:
                    last_nod = now
                    self._note(f"nod ({style.state})")
                    await self.robot.gesture("Nod")
                if style.glance_interval and now - last_glance >= style.glance_interval * scale:
                    last_glance = now
                    self._note(f"glance away ({style.state})")
                    await self._glance()

        task = asyncio.create_task(companion())
        try:
            yield on_partial
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            await self.robot.look_at_user()

    async def _glance(self) -> None:
        await self.robot.look_at(*self.glance_position)
        await asyncio.sleep(self.glance_seconds * self.pause_scale)
        await self.robot.look_at_user()

    def _note(self, what: str) -> None:
        self.actions.append((time.time(), what))
