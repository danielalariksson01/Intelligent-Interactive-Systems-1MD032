"""Test the webcam perception on its own: a window with your face, emotion,
interview state, eye contact and head pose, plus a CSV log every 2 seconds.
The integrated version of TeasTest/EmotionRecognizer.py.

    python scripts/run_perception.py              # q = stop, c = calibrate again
    python scripts/run_perception.py --no-window  # terminal only

The first seconds calibrate: relax and look at the spot you will look at during
the conversation (e.g. Furhat's window). After that, emotion and eye contact are
judged relative to this baseline.

At the end it prints the latency figures for the spec's 500 ms target.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affect_chat.llm.gemini import load_env
from affect_chat.perception import Perception, PerceptionTimeline

FIELDS = ["timestamp", "seconds", "calibrated", "state", "emotion", "confidence", "shift_emotion", "shift",
          "eye_contact_ratio", "gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch", "head_roll", "frames"]


def draw(frame, obs, summary, notice: str | None = None) -> None:
    import cv2

    h = frame.shape[0]
    if notice:
        cv2.putText(frame, notice, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

    if obs is not None and obs.box is not None:
        x1, y1, x2, y2 = obs.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    if summary is None:
        cv2.putText(frame, "no face", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return
    if summary.calibrated:
        first = f"{summary.state}: {summary.shift_emotion} {summary.shift:+.0%} vs baseline"
    else:
        first = f"{summary.state}: {summary.emotion} {summary.confidence:.0%} (not calibrated)"
    lines = [
        first,
        f"eye contact: {summary.eye_contact_ratio:.0%}",
        f"gaze yaw/pitch: {summary.gaze_yaw:.0f} / {summary.gaze_pitch:.0f}",
        f"head yaw/pitch/roll: {summary.head_yaw:.0f} / {summary.head_pitch:.0f} / {summary.head_roll:.0f}",
    ]
    if obs is not None:
        lines.append(f"latency: {obs.latency * 1000:.0f} ms")
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--head", type=Path, default=None, help="Local emotion_head.pt (default: Tea's from Hugging Face)")
    parser.add_argument("--window-seconds", type=float, default=2.0, help="Smoothing and logging window")
    parser.add_argument("--eye-contact-deg", type=float, default=None,
                        help="Gaze tolerance around the calibrated spot (default 4)")
    parser.add_argument("--calibrate-seconds", type=float, default=4.0,
                        help="Length of the baseline recording at the start (0 = no calibration)")
    args = parser.parse_args()

    load_env(ROOT / ".env")  # HF_TOKEN for the gated DINOv3 model
    timeline = PerceptionTimeline()
    if args.eye_contact_deg is not None:
        timeline.eye_contact_deg = args.eye_contact_deg
    perception = Perception(timeline, camera_index=args.camera, head_path=args.head,
                            keep_preview=not args.no_window).start()

    log_dir = ROOT / "artifacts" / "perception"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
    print(f"Logging every {args.window_seconds:g} s to {log_path}. "
          + ("Press Ctrl+C to stop." if args.no_window else "Press q in the window to stop."))

    start = last_log = time.time()
    # Calibration window: starts 1 s in, so the first frames after opening the camera are skipped.
    calib = (start + 1.0, start + 1.0 + args.calibrate_seconds) if args.calibrate_seconds > 0 else None
    if calib:
        print(f"Calibrating for {args.calibrate_seconds:g} s: relax and look where you will look during the chat.")
    try:
        with open(log_path, "w", newline="") as log_file:
            log = csv.DictWriter(log_file, fieldnames=FIELDS, extrasaction="ignore")
            log.writeheader()
            while perception.running:
                now = time.time()
                notice = None
                if calib and now < calib[1]:
                    notice = f"Calibrating: relax, look here ({calib[1] - now:.0f} s)"
                elif calib:
                    result = timeline.calibrate(*calib)
                    if result is None:
                        print("Calibration: too few face frames, trying again.")
                        calib = (now, now + args.calibrate_seconds)
                    else:
                        print(f"Calibration: {result.describe()}")
                        if warning := timeline.jitter_warning():
                            print(f"Note: {warning}")
                        calib = None
                summary = timeline.current(args.window_seconds, now)
                if now - last_log >= args.window_seconds:
                    last_log = now
                    if summary:
                        row = {k: round(v, 3) if isinstance(v, float) else v for k, v in summary.as_dict().items()}
                        log.writerow({"timestamp": datetime.now().isoformat(timespec="milliseconds"),
                                      "seconds": round(now - start, 1), **row})
                        log_file.flush()
                        if args.no_window:
                            print(summary.describe())
                if args.no_window:
                    time.sleep(0.05)
                    continue
                import cv2

                latest = perception.preview()
                if latest is not None:
                    frame, obs = latest
                    frame = frame.copy()
                    draw(frame, obs, summary, notice)
                    cv2.imshow("perception", frame)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c") and args.calibrate_seconds > 0:
                    calib = (time.time(), time.time() + args.calibrate_seconds)
    except KeyboardInterrupt:
        pass
    finally:
        perception.stop()
        if not args.no_window:
            import cv2

            cv2.destroyAllWindows()
    if perception.last_error:
        print(f"Last error: {perception.last_error}")
    print(f"Stats: {perception.stats()}")
    print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
