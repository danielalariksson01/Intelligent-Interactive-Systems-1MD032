"""How a dialogue plugs into the robot (pipeline board box: "State machine").

A dialogue is anything with ``async run(robot)``. Inside, it drives the robot
turn by turn: ``await robot.say(...)``, ``heard = await robot.listen()``.

`StateMachine` is a small base class for the interview state machine to come:
write one async method per state; each does its work and returns the name of
the next state. `FreeChat` (free_chat.py) is a working example.

    class Interview(StateMachine):
        start = "greeting"

        async def greeting(self) -> str:
            await self.robot.say("Hi! Ready to begin?")
            heard = await self.robot.listen()
            return "question" if not heard.is_silence else "greeting"

        async def question(self) -> str:
            ...
            return "done"

    await run_dialogue(Interview(), FurhatRobot())
"""

from __future__ import annotations

import logging
from typing import Protocol

from affect_chat.robot.base import Robot

logger = logging.getLogger(__name__)


class Dialogue(Protocol):
    async def run(self, robot: Robot) -> None: ...


class StateMachine:
    start: str = ""
    end: str = "done"
    max_steps: int = 10_000  # guard against a state that loops forever by mistake

    def __init__(self) -> None:
        self.robot: Robot | None = None
        self.trace: list[str] = []  # every state visited, in order (handy in tests)

    async def run(self, robot: Robot) -> None:
        if not self.start:
            raise ValueError(f"{type(self).__name__} must set `start` to its first state")
        self.robot = robot
        state = self.start
        while state != self.end:
            if len(self.trace) >= self.max_steps:
                raise RuntimeError(f"Stopped after {self.max_steps} steps; is a state looping?")
            handler = getattr(self, state, None)
            if handler is None:
                raise ValueError(f"{type(self).__name__} has no state method {state!r}")
            self.trace.append(state)
            logger.info("state: %s", state)
            state = await handler()


async def run_dialogue(dialogue: Dialogue, robot: Robot) -> None:
    """Connect, run the dialogue, and always disconnect afterwards."""
    await robot.connect()
    try:
        await dialogue.run(robot)
    finally:
        await robot.disconnect()
