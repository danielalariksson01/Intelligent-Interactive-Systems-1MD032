"""Non-verbal cues: gaze, eye contact and head pose (from TeasTest/NonVerbalCues.py).

Board box: "OpenFace: gaze + head pose".
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

EYE_CONTACT_DEG = 10  # gaze within +-10 degrees of the camera counts as eye contact

# A generic 3D face (mm) for the 5 RetinaFace points: x right, y down, z away from
# the camera. Matching it to the 2D points with solvePnP gives the head rotation.
FACE_3D = np.array([
    [-32, -35, 30],  # left eye (image left)
    [32, -35, 30],  # right eye
    [0, 0, 0],  # nose tip
    [-26, 32, 25],  # left mouth corner
    [26, 32, 25],  # right mouth corner
], dtype=np.float64)


def head_pose(landmarks: np.ndarray, frame_shape) -> tuple[float, float, float] | None:
    """Head rotation (yaw, pitch, roll) in degrees. (0, 0, 0) = facing the camera."""
    import cv2

    h, w = frame_shape[:2]
    camera = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)  # approximate webcam
    ok, rvec, _ = cv2.solvePnP(FACE_3D, landmarks.astype(np.float64), camera, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    pitch, yaw, roll = cv2.RQDecomp3x3(cv2.Rodrigues(rvec)[0])[0]
    return float(yaw), float(pitch), float(roll)


class CueAnalyzer:
    def __init__(self, weights_dir: Path, device: str = "cpu", eye_contact_deg: float = EYE_CONTACT_DEG) -> None:
        import torch
        from openface.multitask_model import MultitaskPredictor

        self.torch = torch
        self.eye_contact_deg = eye_contact_deg
        self.mtl = MultitaskPredictor(str(Path(weights_dir) / "MTL_backbone.pth"), device=device)

    def gaze(self, frame: np.ndarray, box) -> tuple[float, float]:
        """Gaze (yaw, pitch) in degrees from OpenFace's multitask model. (0, 0) = at the camera."""
        x1, y1, x2, y2 = box
        with self.torch.inference_mode():
            _, gaze_out, _ = self.mtl.predict(frame[y1:y2, x1:x2])
        yaw, pitch = gaze_out[0].cpu().numpy()
        return math.degrees(yaw), math.degrees(pitch)

    def analyze(self, frame: np.ndarray, face) -> dict:
        gaze_yaw, gaze_pitch = self.gaze(frame, face.box)
        pose = head_pose(face.landmarks, frame.shape) or (math.nan, math.nan, math.nan)
        return {
            "gaze_yaw": gaze_yaw,
            "gaze_pitch": gaze_pitch,
            "eye_contact": abs(gaze_yaw) < self.eye_contact_deg and abs(gaze_pitch) < self.eye_contact_deg,
            "head_yaw": pose[0],
            "head_pitch": pose[1],
            "head_roll": pose[2],
        }
