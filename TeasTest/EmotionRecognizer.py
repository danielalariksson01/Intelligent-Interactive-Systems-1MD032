"""Live emotion recognition: face from PreprocessFromCam -> DINOv3 patches -> trained head (from ML.py) -> emotion.
Run directly to open the webcam and log emotion + non-verbal cues (NonVerbalCues.py), summarised every 2 seconds."""
import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

from PreprocessFromCam import device, extract_faces

MODEL_FILE = Path(__file__).parent / "emotion_head.pt"  # saved by ML.py
HF_REPO = "TeaEdelborg/emotion-head"  # trained head on Hugging Face Hub, used if MODEL_FILE is missing
LOG_DIR = Path(__file__).parent / "logs"
EMOTIONS = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]  # same order as in ML.py
DINO_NAME = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
WINDOW = 2.0  # seconds: frames are summarised over this window and one row is logged per window

# DINOv3 (frozen) and the trained head
processor = AutoImageProcessor.from_pretrained(DINO_NAME)
dino = AutoModel.from_pretrained(DINO_NAME).to(device).eval()
skip = 1 + dino.config.num_register_tokens  # CLS + register tokens come before the patches
if not MODEL_FILE.exists():  # not trained locally: download the shared head instead
    from huggingface_hub import hf_hub_download
    MODEL_FILE = Path(hf_hub_download(HF_REPO, "emotion_head.pt"))
head = torch.jit.load(str(MODEL_FILE), map_location=device).eval()


@torch.inference_mode()
def predict_emotions(faces):
    """faces: list of 224x224 RGB PIL images -> list of (emotion, confidence, {emotion: probability})."""
    if not faces:
        return []
    faces = [f.convert("L").convert("RGB") for f in faces]  # grayscale, like the FER2013 training images
    inputs = processor(images=faces, return_tensors="pt").to(device)
    patches = dino(**inputs).last_hidden_state[:, skip:]  # (B, 196, 384), same as in ML.py
    probs = head(patches.float()).softmax(dim=1).cpu()

    results = []
    for p in probs:
        i = int(p.argmax())
        results.append((EMOTIONS[i], float(p[i]), dict(zip(EMOTIONS, p.tolist()))))
    return results


class SlidingWindow:
    """Keeps the frames from the last WINDOW seconds and summarises them."""
    def __init__(self):
        self.frames = deque()  # (time, emotion probabilities, non-verbal cues)

    def add(self, t, probs, cues):
        self.frames.append((t, probs, cues))

    def summary(self, now):
        while self.frames and self.frames[0][0] < now - WINDOW:  # drop frames older than the window
            self.frames.popleft()
        if not self.frames:
            return None
        # emotion: average the probabilities over the window, then take the most likely emotion
        probs = np.mean([[p[e] for e in EMOTIONS] for _, p, _ in self.frames], axis=0)
        i = int(probs.argmax())
        # non-verbal: average angles, eye contact = share of the frames with eye contact
        cues = [c for _, _, c in self.frames]
        angles = {k: float(np.nanmean([c[k] for c in cues]))
                  for k in ["gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch", "head_roll"]}
        return {"emotion": EMOTIONS[i], "confidence": float(probs[i]),
                "eye_contact_ratio": float(np.mean([c["eye_contact"] for c in cues])),
                **angles, "frames": len(self.frames)}


if __name__ == "__main__":
    from NonVerbalCues import analyze

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
    fields = ["timestamp", "seconds", "emotion", "confidence", "eye_contact_ratio", "gaze_yaw", "gaze_pitch",
              "head_yaw", "head_pitch", "head_roll", "frames"]
    window = SlidingWindow()
    session_frames = session_contact = 0

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("Could not open the webcam")
    print(f"Running on {device}, logging every {WINDOW:g} s to {log_path}. Press q to quit")

    start = last_log = time.time()
    with open(log_path, "w", newline="") as log_file:
        log = csv.DictWriter(log_file, fieldnames=fields)
        log.writeheader()

        while True:
            ok, frame = cam.read()
            if not ok:
                break
            now = time.time()

            faces = extract_faces(frame)
            if faces:
                # the user = the largest face in the picture
                face = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
                _, _, probs = predict_emotions([face["face"]])[0]
                cues = analyze(frame, face)
                window.add(now, probs, cues)
                session_frames += 1
                session_contact += cues["eye_contact"]
                x1, y1, x2, y2 = face["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            summary = window.summary(now)
            if summary:
                # show the smoothed values from the last 2 seconds
                info = [f"{summary['emotion']} {summary['confidence']:.0%}",
                        f"eye contact: {summary['eye_contact_ratio']:.0%}",
                        f"gaze yaw/pitch: {summary['gaze_yaw']:.0f} / {summary['gaze_pitch']:.0f}",
                        f"head yaw/pitch/roll: {summary['head_yaw']:.0f} / {summary['head_pitch']:.0f} / "
                        f"{summary['head_roll']:.0f}"]
                for i, text in enumerate(info):
                    cv2.putText(frame, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # one log row every WINDOW seconds (nothing is logged while no face is visible)
            if now - last_log >= WINDOW:
                last_log = now
                if summary:
                    row = {k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}
                    log.writerow({"timestamp": datetime.now().isoformat(timespec="milliseconds"),
                                  "seconds": round(now - start, 1), **row})
                    log_file.flush()  # so the log is complete even if the program crashes

            cv2.imshow("emotion", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cam.release()
    cv2.destroyAllWindows()
    if session_frames:
        print(f"Eye contact during the whole session: {session_contact / session_frames:.0%}")
    print(f"Log saved to {log_path}")
