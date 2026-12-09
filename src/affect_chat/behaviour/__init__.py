"""Behaviour per affect (board box "Behaviour per affect").

`STYLES` is the dialogue design's table (pacing, gestures, gaze, tone per
interview state); the interview state machine will reuse it. `AdaptiveBehaviour`
applies it with the webcam timeline. FreeChat uses it only when created with
``behaviour=`` (``chat_with_furhat.py --adaptive``).
"""

from affect_chat.behaviour.adaptive import AdaptiveBehaviour
from affect_chat.behaviour.styles import STYLES, BehaviourStyle, split_sentences

__all__ = ["STYLES", "AdaptiveBehaviour", "BehaviourStyle", "split_sentences"]
