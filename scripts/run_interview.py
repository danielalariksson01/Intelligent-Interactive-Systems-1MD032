"""Practise a job interview with Furhat. Gemini words the follow-ups and the feedback.

    python scripts/run_interview.py --webcam --adaptive --face "adult - default"   # full demo
    python scripts/run_interview.py --webcam          # webcam logged, but Furhat does not adapt
    python scripts/run_interview.py --robot console   # no Furhat: type instead of talking

With and without --adaptive is the comparison for the user study. Needs
LLM_API_KEY in the .env file in the repo folder. Press Ctrl+C to stop.

After each question Furhat gives a short critique (--no-critique to skip it).
Each interview is saved to artifacts/sessions/interview-<time>.json and a
report (.html, same name) opens in the browser at the end (--no-report to only
save it). Rebuild a report with scripts/make_report.py.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affect_chat.behaviour import AdaptiveBehaviour
from affect_chat.dialogue import INTERVIEW_PROMPT, Interview, InterviewSettings, run_dialogue
from affect_chat.llm import GeminiChat
from affect_chat.perception import Perception, PerceptionTimeline
from affect_chat.report import write_report
from affect_chat.robot import ConsoleRobot, FurhatRobot, FurhatSettings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=["furhat", "console"], default="furhat")
    parser.add_argument("--host", default="127.0.0.1", help="Furhat address (Virtual Furhat: 127.0.0.1)")
    parser.add_argument("--voice", default="TonyNeural (en-US) - Microsoft Azure",
                        help="Furhat voice ID or name ('' keeps the current one)")
    parser.add_argument("--face", default=None, help="Furhat face/character name, e.g. 'adult - default'")
    parser.add_argument("--model", default=None, help="Gemini model (default: LLM_MODEL in .env)")
    parser.add_argument("--webcam", action="store_true", help="Run webcam perception")
    parser.add_argument("--adaptive", action="store_true",
                        help="Furhat adapts pacing, gestures, gaze, tone and follow-ups (needs --webcam)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    parser.add_argument("--eye-contact-deg", type=float, default=None,
                        help="Gaze tolerance around the calibrated spot (default 6)")
    parser.add_argument("--no-critique", action="store_true", help="No spoken critique after each question")
    parser.add_argument("--no-report", action="store_true", help="Save the report but do not open it")
    parser.add_argument("--sessions", default=str(ROOT / "artifacts" / "sessions"),
                        help="Folder for session logs and reports")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show state changes and timing details")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.adaptive and not args.webcam:
        raise SystemExit("--adaptive needs --webcam: the behaviour follows what the webcam sees.")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s: %(message)s")

    model = GeminiChat.from_env(ROOT / ".env", model=args.model, system_prompt=INTERVIEW_PROMPT)
    if args.robot == "furhat":
        settings = FurhatSettings(host=args.host, voice_name=args.voice or None)
        if args.face:
            settings.face_id = args.face
        robot = FurhatRobot(settings)
    else:
        robot = ConsoleRobot()

    timeline, perception = None, None
    if args.webcam:
        timeline = PerceptionTimeline()
        if args.eye_contact_deg is not None:
            timeline.eye_contact_deg = args.eye_contact_deg
        perception = Perception(timeline, camera_index=args.camera).start()

    behaviour = AdaptiveBehaviour(robot, timeline) if args.adaptive else None
    settings = InterviewSettings(critique=not args.no_critique, log_dir=args.sessions)
    interview = Interview(model, perception=timeline, behaviour=behaviour, settings=settings,
                          echo=args.robot == "furhat")
    try:
        await run_dialogue(interview, robot)
    finally:
        if perception is not None:
            perception.stop()
            print(f"\nPerception: {perception.stats()}")
        for a in interview.answers:
            kind = "follow-up" if a.followup else "question"
            print(f"  {kind:9s} asked {a.style:9s} -> {a.affect_line()}")
        if behaviour is not None:
            print("Style changes:", [what for _, what in behaviour.actions if what.startswith("style")] or "none")
        for r in interview.results:
            c = r.content
            content = f"{c.relevance}/{c.structure}/{c.specificity}" if c and c.error is None else "-"
            print(f"  Q{r.index + 1}: content {content} (relevance/structure/specificity), "
                  f"delivery {r.delivery.scores if r.delivery else '-'}")
        if interview.log_path is not None:
            report = write_report(interview.log_path)
            print(f"\nSession log: {interview.log_path}\nReport:      {report}")
            if not args.no_report:
                webbrowser.open(report.resolve().as_uri())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
    except RuntimeError as error:
        print(f"\n{error}")
        sys.exit(1)
