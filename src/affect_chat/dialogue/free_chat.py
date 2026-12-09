"""Free conversation with Furhat, answered by an LLM.

Written as a `StateMachine` so it doubles as an example of how the interview
state machine will drive the robot:

    greet -> listen -> respond -> listen -> ... -> goodbye -> done
"""

from __future__ import annotations

import logging
import re

from affect_chat.dialogue.base import StateMachine
from affect_chat.llm import ChatModel, clean_for_speech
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

    async def _say(self, text: str) -> None:
        self.transcript.append(("furhat", text))
        if self.echo:
            print(f"FURHAT: {text}")
        await self.robot.say(text)

    # ------------------------------------------------------------------ states

    async def greet(self) -> str:
        await self.robot.look_at_user()
        await self._say(self.greeting)
        return "listen"

    async def listen(self) -> str:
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
            print(f"YOU:    {self.heard.text}   ({self.heard.duration or 0:.1f} s)")
        return "goodbye" if _QUIT.search(self.heard.text) else "respond"

    async def respond(self) -> str:
        try:
            answer = clean_for_speech(await self.model.reply(self.heard.text))
        except Exception as error:  # noqa: BLE001 - any LLM failure keeps the chat going
            logger.warning("LLM failed: %s", error)
            answer = ""
        await self._say(answer or "Sorry, I lost my train of thought. Could you say that again?")
        return "listen"

    async def goodbye(self) -> str:
        await self.robot.gesture("Smile")
        await self._say("It was nice talking to you. Goodbye!")
        return "done"
