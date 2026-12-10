"""Free conversation with Furhat, answered by an LLM.

Written as a `StateMachine` so it doubles as an example of how the interview
state machine will drive the robot:

    greet -> listen -> respond -> listen -> ... -> goodbye -> done
"""

from __future__ import annotations

import asyncio
import logging
import re
import time

from affect_chat.behaviour import AdaptiveBehaviour
from affect_chat.dialogue.base import StateMachine
from affect_chat.llm import ChatModel, clean_for_speech
from affect_chat.perception.timeline import SMOOTHING_SECONDS, PerceptionTimeline, Summary
from affect_chat.robot.base import Heard, ListenSettings

logger = logging.getLogger(__name__)

_QUIT = re.compile(r"\b(good ?bye|bye bye|stop (the )?(chat|conversation)|end (the )?(chat|conversation))\b", re.IGNORECASE)


class FreeChat(StateMachine):
    start = "greet"

    def __init__(
        self,
        model: ChatModel,
        greeting: str = "Hi, I'm Furhat. What would you like to talk about?",
        listen_settings: ListenSettings | None = None,
        max_silences: int = 3,
        echo: bool = True,
        perception: PerceptionTimeline | None = None,
        calibration_seconds: float = 4.0,
        behaviour: AdaptiveBehaviour | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.greeting = greeting
        self.listen_settings = listen_settings or ListenSettings(no_speech_timeout=10.0)
        self.max_silences = max_silences
        self.echo = echo  # print the conversation in the terminal
        self.heard: Heard | None = None
        self.silences = 0
        self.transcript: list[tuple[str, str]] = []  # ("furhat" | "user", text)
        # Webcam perception (optional). Not sent to Gemini yet: printed and kept per utterance.
        self.perception = perception
        self.affect_log: list[dict] = []  # one entry per user utterance
        self.calibration_seconds = calibration_seconds
        self.last_summary: Summary | None = None
        # Adaptive behaviour per affect (optional, --adaptive). Every use is in an
        # `if self.behaviour` block, so it can be removed without touching the rest.
        self.behaviour = behaviour

    async def _say(self, text: str) -> None:
        self.transcript.append(("furhat", text))
        if self.echo:
            print(f"FURHAT: {text}")
        await self.robot.say(text)

    # ------------------------------------------------------------------ states

    async def greet(self) -> str:
        await self.robot.look_at_user()
        if self.perception is not None and self.perception.calibration is None:
            return "calibrate"
        await self._say(self.greeting)
        return "listen"

    async def calibrate(self) -> str:
        """Record a few seconds of the person relaxed and looking at Furhat as their
        baseline, so emotion and eye contact are judged relative to it."""
        await self._say("Hi, I'm Furhat. Before we talk, please relax and look at my face for a few seconds.")
        start = time.time()
        await asyncio.sleep(self.calibration_seconds)
        calibration = self.perception.calibrate(start, time.time())
        if calibration is None:
            print("        calibration: too few face frames, using uncalibrated rules")
            await self._say("I couldn't quite see your face, but let's talk anyway. What's on your mind?")
        else:
            print(f"        calibration: {calibration.describe()}")
            if warning := self.perception.jitter_warning():
                print(f"        note: {warning}")
            await self._say("Thank you! What would you like to talk about?")
        return "listen"

    async def listen(self) -> str:
        if self.behaviour:  # nods and glances while the person talks
            async with self.behaviour.listening() as on_partial:
                self.heard = await self.robot.listen(self.listen_settings, on_partial)
        else:
            self.heard = await self.robot.listen(self.listen_settings)
        if self.heard.is_silence:
            self.silences += 1
            if self.silences >= self.max_silences:
                return "goodbye"
            if self.silences == self.max_silences - 1:
                await self._say("Are you still there? Just say goodbye when you want to stop.")
            return "listen"
        self.silences = 0
        self.transcript.append(("user", self.heard.text))
        if self.echo:
            approx = "~" if self.heard.start_estimated else ""
            print(f"YOU:    {self.heard.text}   ({approx}{self.heard.duration or 0:.1f} s)")
        self._note_affect()
        return "goodbye" if _QUIT.search(self.heard.text) else "respond"

    def _note_affect(self) -> None:
        """What the webcam saw while the user was speaking this utterance."""
        if self.perception is None:
            return
        start = self.heard.speech_started_at or self.heard.listen_started_at
        end = self.heard.speech_ended_at or start
        # A short reply ("yes") may hold no webcam frame at a few frames per second:
        # look at least SMOOTHING_SECONDS back from the end, like Tea's sliding window.
        start = min(start, end - SMOOTHING_SECONDS)
        cal = self.perception.calibration
        if cal is not None and cal.speaking_probs is None:  # first utterance: the talking baseline
            if self.perception.calibrate_speaking(start, end) is not None:
                print(f"        {self.perception.calibration.describe_speaking()}")
        summary = self.perception.summary(start, end, speaking=True)
        self.last_summary = summary
        self.affect_log.append({"text": self.heard.text, "start": start, "end": end,
                                "perception": summary.as_dict() if summary else None})
        print(f"        seemed: {summary.describe() if summary else 'no face seen'}")

    async def respond(self) -> str:
        style = None
        if self.behaviour:  # style from how the person seemed while saying this
            style = self.behaviour.update(self.last_summary)
            print(f"        style: {style.describe()}")
            await self.behaviour.before_reply(style)
        try:
            if style:
                reply = await self.model.reply(self.heard.text, style=style.llm_instruction())
            else:
                reply = await self.model.reply(self.heard.text)
            answer = clean_for_speech(reply)
        except Exception as error:  # noqa: BLE001 - any LLM failure keeps the chat going
            logger.warning("LLM failed: %s", error)
            answer = ""
        answer = answer or "Sorry, I lost my train of thought. Could you say that again?"
        if style:  # paced: short sentences with pauses for nervous / tense
            self.transcript.append(("furhat", answer))
            if self.echo:
                print(f"FURHAT: {answer}")
            await self.behaviour.speak(answer, style)
        else:
            await self._say(answer)
        return "listen"

    async def goodbye(self) -> str:
        await self.robot.gesture("Smile")
        await self._say("It was nice talking to you. Goodbye!")
        return "done"
