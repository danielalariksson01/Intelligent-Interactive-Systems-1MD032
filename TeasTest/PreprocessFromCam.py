import contextlib
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from openface.face_detection import FaceDetector

WEIGHTS_DIR = Path(__file__).parent / "weights"  # OpenFace weights, next to this file
THRESHOLD = 0.8      # from task 1: real faces scored >= 0.907, false positives <= 0.716
FACE_SIZE = 224      # same size as the DiffusionEmotion_S crops the model is trained on
device = "cuda" if torch.cuda.is_available() else "cpu"


# OpenFace only accepts a file path, so let it take a webcam frame (numpy array, BGR) as well
def preprocess_frame(self, frame, resize=1.0):
    img = np.float32(frame)
    if resize != 1:
        img = cv2.resize(img, None, fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)
    img -= (104, 117, 123)
    img = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
    return img, frame

FaceDetector.preprocess_image = preprocess_frame

with contextlib.chdir(WEIGHTS_DIR.parent):  # RetinaFace also loads ./weights/mobilenetV1X0.25_pretrain.tar
    detector = FaceDetector(str(WEIGHTS_DIR / "Alignment_RetinaFace.pth"), device=device,
                            confidence_threshold=THRESHOLD)


def extract_faces(frame):
    """Return every face above THRESHOLD as a dict: box, score, 5 landmarks and the face as a 224x224 RGB image."""
    dets, _ = detector.detect_faces(frame)
    h, w = frame.shape[:2]
    faces = []
    for det in dets:
        x1, y1, x2, y2 = det[:4].astype(int)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        faces.append({"box": (x1, y1, x2, y2), "score": float(det[4]),
                      "landmarks": det[5:15].reshape(5, 2),  # left eye, right eye, nose, left/right mouth corner
                      "face": Image.fromarray(crop).resize((FACE_SIZE, FACE_SIZE))})
    return faces


if __name__ == "__main__":
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("Could not open the webcam")

    print("Press q to quit")
    while True:
        ok, frame = cam.read()
        if not ok:
            break

        faces = extract_faces(frame)
        for f in faces:
            x1, y1, x2, y2 = f["box"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{f['score']:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("webcam", frame)

        if faces:  # show the extracted face, the largest one if there are several
            largest = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
            cv2.imshow("face", cv2.cvtColor(np.array(largest["face"]), cv2.COLOR_RGB2BGR))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()
