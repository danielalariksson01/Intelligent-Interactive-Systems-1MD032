"""Talk freely with Furhat. Gemini writes the answers.

    python scripts/chat_with_furhat.py                    # Virtual Furhat + your microphone
    python scripts/chat_with_furhat.py --robot console    # no Furhat: type instead of talking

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

from affect_chat.dialogue import FreeChat, run_dialogue
from affect_chat.llm import GeminiChat
from affect_chat.robot import ConsoleRobot, FurhatRobot, FurhatSettings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=["furhat", "console"], default="furhat")
    parser.add_argument("--host", default="127.0.0.1", help="Furhat address (Virtual Furhat: 127.0.0.1)")
    parser.add_argument("--voice", default="Matthew", help="Furhat voice name ('' keeps the current one)")
    parser.add_argument("--face", default=None, help="Furhat face/character name")
    parser.add_argument("--model", default=None, help="Gemini model (default: LLM_MODEL in .env, else gemini-3.6-flash)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show state changes and API details")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s: %(message)s")

    model = GeminiChat.from_env(ROOT / ".env", model=args.model)
    if args.robot == "furhat":
        robot = FurhatRobot(FurhatSettings(host=args.host, voice_name=args.voice or None, face_id=args.face))
    else:
        robot = ConsoleRobot()

    print(f"Chatting with {model.model}. Say 'goodbye' to end.\n")
    # The console robot prints the conversation itself.
    await run_dialogue(FreeChat(model, echo=args.robot == "furhat"), robot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
    except RuntimeError as error:
        print(f"\n{error}")
        sys.exit(1)
