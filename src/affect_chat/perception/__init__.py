"""Perception side of the pipeline, built from Tea's TeasTest scripts.

Board boxes: Webcam -> Face crop (RetinaFace) -> DINOv3 (7 emotions) and
OpenFace (gaze + head pose) -> Smoothing -> AffectTimeline.

`Perception` runs the webcam in a background thread and fills a
`PerceptionTimeline`; the dialogue asks the timeline for a `Summary` over a
time window (e.g. one answer). The heavy libraries (torch, transformers,
OpenFace) are only imported when `Perception` loads its models.
"""

from affect_chat.perception.affect import EMOTIONS, AffectState, to_state
from affect_chat.perception.runner import Perception
from affect_chat.perception.timeline import Observation, PerceptionTimeline, Summary

__all__ = [
    "EMOTIONS",
    "AffectState",
    "Observation",
    "Perception",
    "PerceptionTimeline",
    "Summary",
    "to_state",
]
