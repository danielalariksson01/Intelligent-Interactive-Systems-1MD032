"""Perception side of the pipeline (not built yet).

Board boxes: Webcam -> Face crop -> DINOv3 (7 emotions) and OpenFace (gaze +
head pose) -> Smoothing over 1-2 s. The output will be a shared, thread-safe
timeline of timestamped affect states (time.time()), which the dialogue reads
using the `Heard.speech_started_at` / `speech_ended_at` times of each answer.
"""
