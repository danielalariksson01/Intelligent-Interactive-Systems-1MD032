"""Furhat side of the pipeline: speaking, listening (built-in ASR) and gestures.

Pipeline board boxes: "FurhatRobot adapter (Realtime API)" and "Virtual Furhat".
"""

from affect_chat.robot.base import Heard, ListenSettings, Robot
from affect_chat.robot.fakes import ConsoleRobot, ScriptedRobot
from affect_chat.robot.furhat import FurhatRobot, FurhatSettings

__all__ = [
    "ConsoleRobot",
    "FurhatRobot",
    "FurhatSettings",
    "Heard",
    "ListenSettings",
    "Robot",
    "ScriptedRobot",
]
