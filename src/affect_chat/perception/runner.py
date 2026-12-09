"""Runs the webcam pipeline in a background thread and fills the shared timeline.

    webcam frame -> largest face (RetinaFace) -> emotion probabilities (DINOv3 + head)
                                              -> gaze, eye contact, head pose (OpenFace)
                 -> Observation -> PerceptionTimeline

    timeline = PerceptionTimeline()
    with Perception(timeline) as perception:      # loads models, opens the webcam
        ...                                       # the dialogue reads timeline.summary(a, b)

Models load in the calling thread (OpenFace changes the working directory while
loading); only the frame loop runs in the background. Each Observation records
its latency from frame capture, for the spec's 500 ms target.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Self

from affect_chat.perception.timeline import Observation, PerceptionTimeline

logger = logging.getLogger(__name__)


def choose_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class Perception:
    def __init__(
        self,
        timeline: PerceptionTimeline | None = None,
        camera_index: int = 0,
        device: str | None = None,
        weights_dir: Path | None = None,
        head_path: Path | None = None,
        keep_preview: bool = False,
        *,
        face_finder=None,
        classifier=None,
        cue_analyzer=None,
        camera=None,
    ) -> None:
        self.timeline = timeline if timeline is not None else PerceptionTimeline()
        self.camera_index = camera_index
        self.device = device
        self.weights_dir = weights_dir
        self.head_path = head_path
        self.keep_preview = keep_preview
        # Components can be passed in (tests); otherwise load() builds the real ones.
        self.face_finder = face_finder
        self.classifier = classifier
        self.cue_analyzer = cue_analyzer
        self.camera = camera
        self.frames_read = 0
        self.frames_with_face = 0
        self.errors = 0
        self.last_error: Exception | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._preview_lock = threading.Lock()
        self._preview = None

    # ------------------------------------------------------------------ setup

    def load(self) -> None:
        """Load the models (slow the first time: downloads weights and DINOv3)."""
        if self.face_finder and self.classifier and self.cue_analyzer:
            return
        from affect_chat.perception import weights
        from affect_chat.perception.cues import CueAnalyzer
        from affect_chat.perception.emotion import EmotionClassifier
        from affect_chat.perception.faces import FaceFinder

        device = self.device or choose_device()
        openface_dir = weights.openface_weights(self.weights_dir)
        print(f"Loading perception models on {device} ...")
        self.face_finder = self.face_finder or FaceFinder(openface_dir, device=device)
        self.cue_analyzer = self.cue_analyzer or CueAnalyzer(openface_dir, device=device)
        self.classifier = self.classifier or EmotionClassifier(weights.emotion_head(self.head_path), device=device)

    def open_camera(self) -> None:
        if self.camera is not None:
            return
        import cv2

        self.camera = cv2.VideoCapture(self.camera_index)
        if not self.camera.isOpened():
            raise RuntimeError(f"Could not open webcam {self.camera_index}. Is another program using it?")
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep frames fresh: low latency

    def start(self) -> Perception:
        self.load()
        self.open_camera()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="perception", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self.camera is not None and hasattr(self.camera, "release"):
            self.camera.release()
            self.camera = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ---------------------------------------------------------------- the loop

    def process(self, frame, captured_at: float) -> Observation | None:
        """One frame -> one Observation for the largest face (None if no face)."""
        face = self.face_finder.largest(frame)
        if face is None:
            return None
        probs = self.classifier.predict([face.image])[0]
        cues = self.cue_analyzer.analyze(frame, face)
        return Observation(t=captured_at, probs=probs, latency=time.time() - captured_at, box=face.box, **cues)

    def _loop(self) -> None:
        failed_reads = 0
        while not self._stop.is_set():
            ok, frame = self.camera.read()
            captured_at = time.time()
            if not ok:
                failed_reads += 1
                if failed_reads >= 50:
                    self.last_error = RuntimeError("The webcam stopped delivering frames")
                    logger.error("%s", self.last_error)
                    return
                time.sleep(0.05)
                continue
            failed_reads = 0
            self.frames_read += 1
            obs = None
            try:
                obs = self.process(frame, captured_at)
            except Exception as error:  # noqa: BLE001 - one bad frame must not stop perception
                self.errors += 1
                self.last_error = error
                if self.errors in (1, 10, 100):
                    logger.warning("Perception failed on a frame (%d so far): %s", self.errors, error)
            if obs is not None:
                self.frames_with_face += 1
                self.timeline.push(obs)
            if self.keep_preview:
                with self._preview_lock:
                    self._preview = (frame, obs)

    def preview(self):
        """The latest (frame, observation) for a preview window, read from the main thread."""
        with self._preview_lock:
            return self._preview

    def stats(self) -> dict:
        lat = sorted(self.timeline.latencies())
        within = sum(v <= 0.5 for v in lat)
        return {
            "frames_read": self.frames_read,
            "frames_with_face": self.frames_with_face,
            "errors": self.errors,
            "latency_median_ms": round(1000 * lat[len(lat) // 2]) if lat else None,
            "latency_p90_ms": round(1000 * lat[int(len(lat) * 0.9)]) if lat else None,
            "share_within_500ms": round(within / len(lat), 3) if lat else None,
        }
