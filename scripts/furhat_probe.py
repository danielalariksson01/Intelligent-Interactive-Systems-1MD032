"""Check the Virtual Furhat setup and answer the open questions from the design doc.

1. Connects to the Realtime API and makes Furhat speak.
2. Lists available voices and faces (pick one for --voice / --face).
3. Tries the gesture names the behaviour mapping uses and reports which ones
   Furhat actually plays (update DEFAULT_GESTURE_NAMES in adapters/furhat.py).
4. Optional ASR test: does Furhat's built-in ASR keep "um" and "uh", and how
   long does it take to deliver the final transcript?

    python scripts/furhat_probe.py            # steps 1-3
    python scripts/furhat_probe.py --asr      # also step 4 (speak into your mic)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from furhat_realtime_api import AsyncFurhatClient, Events

CANDIDATE_GESTURES = [
    "Nod", "Smile", "BigSmile", "BrowRaise", "Thoughtful", "Shake",
    "Blink", "Surprise", "Wink", "CloseEyes", "OpenEyes", "Roll",
    "GazeAway", "ExpressSad", "Oh",
]


async def try_gesture(furhat: AsyncFurhatClient, name: str) -> bool:
    try:
        await furhat.request_gesture_start(name, wait=True)
        return True
    except TimeoutError:
        return False


async def asr_test(furhat: AsyncFurhatClient) -> None:
    await furhat.request_speak_text(
        "Please say a sentence with some filler sounds in it, like um and uh.", wait=True
    )
    timings: dict[str, float] = {}
    partials: list[str] = []

    async def on_event(event: dict) -> None:
        kind = event["type"]
        timings.setdefault(kind, time.time())
        if kind == Events.response_hear_partial:
            partials.append(event.get("text", ""))

    with furhat.scoped_handlers() as add:
        add([Events.response_hear_start, Events.response_hear_partial,
             Events.response_hear_end, Events.response_listen_end], on_event)
        start = time.time()
        result = await furhat.send_event_and_wait(
            {"type": Events.request_listen_start, "partial": True, "end_speech_timeout": 1.0,
             "no_speech_timeout": 10.0},
            Events.response_hear_end, timeout=40.0,
        )
    text = result.get("text", "")
    print(f"\nHeard: {text!r}")
    print("Sound fillers kept:", any(w in text.lower().split() for w in ("um", "uh", "erm")))
    print(f"Partials received: {len(partials)}")
    for kind, t in timings.items():
        print(f"  {kind:<24} +{t - start:5.2f} s")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--auth-key", default=None)
    parser.add_argument("--asr", action="store_true")
    parser.add_argument("--voice", default="TonyNeural (en-US) - Microsoft Azure",
                        help="Voice ID or name to switch to first ('' to keep current)")
    args = parser.parse_args()

    furhat = AsyncFurhatClient(args.host, args.auth_key)
    await furhat.connect()
    try:
        if args.voice:
            if " - " in args.voice:
                status = await furhat.request_voice_config(voice_id=args.voice)
            else:
                status = await furhat.request_voice_config(name=args.voice, language="en-US")
            print("Voice after switching:", status.get("voice_id"))
        await furhat.request_listen_config(languages=["en-US"])
        await furhat.request_attend_location(0.0, 0.0, 1.0)
        await furhat.request_speak_text("Hello! The Realtime API works.", wait=True)

        voices = await furhat.request_voice_status()
        faces = await furhat.request_face_status()
        print("Voice in use:", voices.get("voice_id"))
        voice_list = voices.get("voice_list", [])
        print(f"Voices ({len(voice_list)}; Neural/standard voices move the lips, '-generative' ones do not):")
        for v in voice_list:
            print("  ", v.get("voice_id", v) if isinstance(v, dict) else v)
        print("Face in use:", faces.get("face_id"))
        print("Faces:", json.dumps(faces.get("face_list", []), indent=1))

        print("\nGestures (OK = Furhat confirmed it finished):")
        for name in CANDIDATE_GESTURES:
            ok = await try_gesture(furhat, name)
            print(f"  {'OK ' if ok else '-- '} {name}")

        if args.asr:
            await asr_test(furhat)
    finally:
        await furhat.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
