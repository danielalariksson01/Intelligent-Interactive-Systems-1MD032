"""Face detection with OpenFace's RetinaFace (from TeasTest/PreprocessFromCam.py).

Board boxes: "Webcam" -> "Face crop".
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

THRESHOLD = 0.8  # Tea, task 1: real faces scored >= 0.907, false positives <= 0.716
FACE_SIZE = 224  # same size as the crops the emotion head was built for


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in the frame
    score: float
    landmarks: np.ndarray  # (5, 2): left eye, right eye, nose, left/right mouth corner
    image: object  # 224x224 RGB PIL image of the face

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.box
        return (x2 - x1) * (y2 - y1)


class FaceFinder:
    def __init__(self, weights_dir: Path, device: str = "cpu", threshold: float = THRESHOLD) -> None:
        import torch
        from openface.face_detection import FaceDetector

        class FrameFaceDetector(FaceDetector):
            # OpenFace only reads image files; this lets it take a webcam frame (BGR array).
            def preprocess_image(self, frame, resize=1.0):
                import cv2

                img = np.float32(frame)
                if resize != 1:
                    img = cv2.resize(img, None, fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)
                img -= (104, 117, 123)
                img = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
                return img, frame

        # RetinaFace also loads ./weights/mobilenetV1X0.25_pretrain.tar relative to the
        # working directory, so build it from the folder that contains weights/.
        # chdir is process-wide: construct this before starting any other threads.
        weights_dir = Path(weights_dir).resolve()
        if weights_dir.name != "weights":
            raise ValueError(f"OpenFace weights must be in a folder named 'weights', not {weights_dir}")
        with contextlib.chdir(weights_dir.parent):
            self.detector = FrameFaceDetector(
                str(weights_dir / "Alignment_RetinaFace.pth"), device=device, confidence_threshold=threshold
            )

    def find(self, frame: np.ndarray) -> list[Face]:
        """Every face above the threshold in a BGR frame."""
        import cv2
        from PIL import Image

        dets, _ = self.detector.detect_faces(frame)
        h, w = frame.shape[:2]
        faces = []
        for det in dets:
            x1, y1, x2, y2 = det[:4].astype(int)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            faces.append(Face(
                box=(int(x1), int(y1), int(x2), int(y2)),
                score=float(det[4]),
                landmarks=det[5:15].reshape(5, 2),
                image=Image.fromarray(crop).resize((FACE_SIZE, FACE_SIZE)),
            ))
        return faces

    def largest(self, frame: np.ndarray) -> Face | None:
        """The user: the largest face in the frame."""
        faces = self.find(frame)
        return max(faces, key=lambda f: f.area) if faces else None
