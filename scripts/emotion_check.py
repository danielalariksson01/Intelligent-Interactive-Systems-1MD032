"""Measure what the emotion model does with *your* face: does talking alone look like a smile?

    python scripts/emotion_check.py            # about 45 s, follow the instructions in the terminal

Five short phases (sit as in the interview, look at the screen):

    1 silent    neutral face, mouth closed       -> the silent baseline
    2 talking   read the text aloud, neutral     -> the talking baseline
    3 smile     smile, mouth closed
    4 smile+talk read the text aloud while smiling
    5 talking   read the text aloud, neutral (again: is it stable?)

For each phase it prints the average probability per emotion and what the
timeline makes of it against the silent baseline (the old rule) and against the
talking baseline (the new one). If "talking" reads as smiling against the
silent baseline but not against the talking one, the open mouth was the cause.
Use the numbers to set ``happy_margin`` / ``shift_margin`` in perception/timeline.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affect_chat.llm.gemini import load_env
from affect_chat.perception import EMOTIONS, Perception, PerceptionTimeline

TEXT = ("The meeting was moved to Thursday afternoon. Please bring the report and the budget "
        "for the second quarter. We will go through the numbers and decide on the next steps.")

PHASES = [  # (name, seconds, instruction)
    ("silent", 6, "Sit still, neutral face, mouth closed, look at the screen."),
    ("talking", 12, f"Read aloud with a NEUTRAL face:\n    {TEXT}"),
    ("smile", 6, "Smile naturally, mouth closed, don't talk."),
    ("smile+talk", 12, f"Read aloud again while SMILING:\n    {TEXT}"),
    ("talking again", 12, f"Read aloud once more with a NEUTRAL face:\n    {TEXT}"),
]
SETTLE = 1.0  # skip the first second of each phase (moving into position)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--head", type=Path, default=None, help="Local emotion_head.pt (default: from Hugging Face)")
    args = parser.parse_args()

    load_env(ROOT / ".env")
    timeline = PerceptionTimeline()
    perception = Perception(timeline, camera_index=args.camera, head_path=args.head).start()
    windows: dict[str, tuple[float, float]] = {}
    try:
        time.sleep(2.0)  # camera warm-up
        for name, seconds, instruction in PHASES:
            print(f"\n=== {name} ({seconds} s) ===\n{instruction}")
            input("Press Enter to start...")
            start = time.time()
            while (left := start + seconds - time.time()) > 0:
                print(f"\r  {left:4.1f} s left", end="", flush=True)
                time.sleep(0.2)
            print("\r  done.          ")
            windows[name] = (start + SETTLE, time.time())
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        perception.stop()

    if "silent" not in windows or timeline.calibrate(*windows["silent"]) is None:
        raise SystemExit("Too few face frames in the silent phase. Check the light and the camera.")
    talking = timeline.calibrate_speaking(*windows["talking"]) if "talking" in windows else None

    print("\nAverage probability per phase (%):")
    print(f"{'phase':14s}" + "".join(f"{e[:7]:>8s}" for e in EMOTIONS) + "  frames")
    for name, (a, b) in windows.items():
        s = timeline.summary(a, b)
        if s is None:
            print(f"{name:14s}  no face seen")
            continue
        print(f"{name:14s}" + "".join(f"{100 * s.probs[e]:8.0f}" for e in EMOTIONS) + f"  {s.frames:6d}")

    print("\nWhat the timeline makes of it:")
    print(f"{'phase':14s} {'vs silent baseline (old)':32s} {'vs talking baseline (new)':32s} eye contact")
    for name, (a, b) in windows.items():
        old, new = timeline.summary(a, b), timeline.summary(a, b, speaking=True)
        if old is None:
            continue
        print(f"{name:14s} {f'{old.state}, smiled {old.smile_share:.0%}':32s} "
              f"{f'{new.state}, smiled {new.smile_share:.0%}' if talking else 'no talking baseline':32s} "
              f"{old.eye_contact_ratio:.0%}{' (looking away: confident -> composed)' if old.looking_away else ''}")

    print(f"\nMargins: happy {timeline.happy_margin:.0%}, other emotions {timeline.shift_margin:.0%} above baseline.")
    if talking:
        print(talking.describe_speaking())
    print("Expected: 'talking again' composed in the new column (the real check; 'talking' is the baseline\n"
          "itself), 'smile+talk' confident in the new column unless you looked away to read the text.\n"
          "'silent' in the new column compares silence with the talking baseline, which is never used: ignore it.")


if __name__ == "__main__":
    main()
