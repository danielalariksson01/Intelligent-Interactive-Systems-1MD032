"""Non-verbal cues from OpenFace for a face found by PreprocessFromCam: gaze direction, eye contact and head pose."""
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from openface.multitask_model import MultitaskPredictor

from PreprocessFromCam import device

WEIGHTS_DIR = Path(__file__).parent / "weights"  # OpenFace weights, next to this file
EYE_CONTACT_DEG = 10      # gaze within +-10 degrees of the camera counts as eye contact

mtl = MultitaskPredictor(str(WEIGHTS_DIR / "MTL_backbone.pth"), device=device)

# A generic 3D face (mm) for the 5 RetinaFace points, x right, y down, z away from the camera.
# Matching it to the 2D points with solvePnP gives the head rotation.
FACE_3D = np.array([
    [-32, -35, 30],   # left eye (image left)
    [32, -35, 30],    # right eye
    [0, 0, 0],        # nose tip
    [-26, 32, 25],    # left mouth corner
    [26, 32, 25],     # right mouth corner
], dtype=np.float64)


def gaze(frame, box):
    """Gaze direction (yaw, pitch) in degrees from OpenFace's multitask model. (0, 0) = looking at the camera."""
    x1, y1, x2, y2 = box
    with torch.inference_mode():
        _, gaze_out, _ = mtl.predict(frame[y1:y2, x1:x2])
    yaw, pitch = gaze_out[0].cpu().numpy()
    return math.degrees(yaw), math.degrees(pitch)


def head_pose(landmarks, frame_shape):
    """Head rotation (yaw, pitch, roll) in degrees from the 5 facial points. (0, 0, 0) = facing the camera."""
    h, w = frame_shape[:2]
    camera = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)  # approximate webcam
    ok, rvec, _ = cv2.solvePnP(FACE_3D, landmarks.astype(np.float64), camera, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    pitch, yaw, roll = cv2.RQDecomp3x3(cv2.Rodrigues(rvec)[0])[0]
    return yaw, pitch, roll


def analyze(frame, face):
    """All cues for one face from extract_faces()."""
    gaze_yaw, gaze_pitch = gaze(frame, face["box"])
    pose = head_pose(face["landmarks"], frame.shape) or (np.nan, np.nan, np.nan)
    return {"gaze_yaw": gaze_yaw, "gaze_pitch": gaze_pitch,
            "eye_contact": abs(gaze_yaw) < EYE_CONTACT_DEG and abs(gaze_pitch) < EYE_CONTACT_DEG,
            "head_yaw": pose[0], "head_pitch": pose[1], "head_roll": pose[2]}
