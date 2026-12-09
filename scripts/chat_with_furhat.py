"""Talk freely with Furhat. Gemini writes the answers.

    python scripts/chat_with_furhat.py                    # Virtual Furhat + your microphone
    python scripts/chat_with_furhat.py --robot console    # no Furhat: type instead of talking
    python scripts/chat_with_furhat.py --webcam           # also read your face from the webcam
    python scripts/chat_with_furhat.py --webcam --adaptive  # ... and Furhat adapts to how you seem

Needs LLM_API_KEY in the .env file in the repo folder. Say "goodbye" to end,
or press Ctrl+C.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affect_chat.behaviour import AdaptiveBehaviour
from affect_chat.dialogue import FreeChat, run_dialogue
from affect_chat.llm import GeminiChat
from affect_chat.perception import Perception, PerceptionTimeline
from affect_chat.robot import ConsoleRobot, FurhatRobot, FurhatSettings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=["furhat", "console"], default="furhat")
    parser.add_argument("--host", default="127.0.0.1", help="Furhat address (Virtual Furhat: 127.0.0.1)")
    parser.add_argument("--voice", default="TonyNeural (en-US) - Microsoft Azure",
                        help="Furhat voice ID or name (see furhat_probe.py; '' keeps the current one)")
    parser.add_argument("--face", default=None, help="Furhat face/character name")
    parser.add_argument("--model", default=None, help="Gemini model (default: LLM_MODEL in .env, else gemini-3.6-flash)")
    parser.add_argument("--webcam", action="store_true",
                        help="Run webcam perception and print how you seemed after each utterance")
    parser.add_argument("--adaptive", action="store_true",
                        help="Furhat adapts pacing, gestures, gaze and tone to how you seem (needs --webcam)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    parser.add_argument("--eye-contact-deg", type=float, default=None,
                        help="Gaze tolerance around the calibrated spot (default 4)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show state changes and speech timing details")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.adaptive and not args.webcam:
        raise SystemExit("--adaptive needs --webcam: the behaviour follows what the webcam sees.")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s: %(message)s")
    if args.verbose:  # also our own timing details (when speech started/ended)
        logging.getLogger("affect_chat").setLevel(logging.DEBUG)

    model = GeminiChat.from_env(ROOT / ".env", model=args.model)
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
        # Models load here, before the chat starts (slow the first time: downloads).
        perception = Perception(timeline, camera_index=args.camera).start()

    behaviour = AdaptiveBehaviour(robot, timeline) if args.adaptive else None

    print(f"Chatting with {model.model}. Say 'goodbye' to end.\n")
    try:
        # The console robot prints the conversation itself.
        chat = FreeChat(model, echo=args.robot == "furhat", perception=timeline, behaviour=behaviour)
        await run_dialogue(chat, robot)
    finally:
        if perception is not None:
            perception.stop()
            print(f"\nPerception: {perception.stats()}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
    except RuntimeError as error:
        print(f"\n{error}")
        sys.exit(1)
