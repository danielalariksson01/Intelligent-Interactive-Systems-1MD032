"""Dialogue side of the pipeline (board box: "State machine (in control)").

`StateMachine` + `run_dialogue` are how a dialogue drives the robot.
`FreeChat` is an open conversation answered by Gemini; `Interview` is the
interview coach, adapting to how the person seems.
"""

from affect_chat.dialogue.base import Dialogue, StateMachine, run_dialogue
from affect_chat.dialogue.free_chat import FreeChat
from affect_chat.dialogue.interview import (
    INTERVIEW_PROMPT,
    QUESTIONS,
    Interview,
    InterviewQuestion,
    InterviewSettings,
)

__all__ = ["INTERVIEW_PROMPT", "QUESTIONS", "Dialogue", "FreeChat", "Interview", "InterviewQuestion", "InterviewSettings",
           "StateMachine", "run_dialogue"]
