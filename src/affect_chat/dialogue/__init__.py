"""Dialogue side of the pipeline (board box: "State machine (in control)").

`StateMachine` + `run_dialogue` are how a dialogue drives the robot.
`FreeChat` is the first dialogue: open conversation answered by Gemini.
The interview state machine goes here next.
"""

from affect_chat.dialogue.base import Dialogue, StateMachine, run_dialogue
from affect_chat.dialogue.free_chat import FreeChat

__all__ = ["Dialogue", "FreeChat", "StateMachine", "run_dialogue"]
