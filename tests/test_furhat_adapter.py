"""Run FurhatRobot against a small fake of Furhat's Realtime API WebSocket."""

import asyncio
import json

import pytest

websockets = pytest.importorskip("websockets")
pytest.importorskip("furhat_realtime_api")

from affect_chat.robot import FurhatRobot, FurhatSettings, ListenSettings

PORT = 9000  # the client library always uses port 9000
SILENCE_WAIT = 0.3  # stands in for Furhat waiting out end_speech_timeout


class FakeFurhat:
    def __init__(self, answer: str, timing_events: bool = True) -> None:
        self.answer = answer
        self.timing_events = timing_events  # False: no hear.start / partials, like some ASR setups
        self.received: list[dict] = []

    async def handler(self, ws) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            self.received.append(msg)
            rid = {"request_id": msg["request_id"]} if "request_id" in msg else {}
            kind = msg["type"]
            if kind == "request.auth":
                await ws.send(json.dumps({"type": "response.auth", "access": True, "scope": "localhost", **rid}))
            elif kind == "request.voice.config":
                await ws.send(json.dumps({"type": "response.voice.status",
                                          "voice_id": msg.get("voice_id", msg.get("name")), **rid}))
            elif kind == "request.speak.text":
                await ws.send(json.dumps({"type": "response.speak.start", "text": msg["text"]}))
                await ws.send(json.dumps({"type": "response.speak.end", "text": msg["text"], **rid}))
            elif kind == "request.listen.start":
                await ws.send(json.dumps({"type": "response.listen.start"}))
                if not self.answer:
                    await ws.send(json.dumps({"type": "response.listen.end", "cause": "silence_timeout"}))
                    continue
                if not self.timing_events:
                    await asyncio.sleep(2.0)  # 0.8 s waiting + 1.2 s speaking
                    await asyncio.sleep(SILENCE_WAIT)
                    await ws.send(json.dumps({"type": "response.hear.end", "text": self.answer}))
                    await ws.send(json.dumps({"type": "response.listen.end", "cause": "speech_end"}))
                    continue
                await ws.send(json.dumps({"type": "response.hear.start"}))
                await ws.send(json.dumps({"type": "response.hear.partial", "text": "I like"}))
                await asyncio.sleep(0.2)  # the user is still talking
                await ws.send(json.dumps({"type": "response.hear.partial", "text": self.answer}))
                await asyncio.sleep(SILENCE_WAIT)  # silence before Furhat ends the utterance
                await ws.send(json.dumps({"type": "response.hear.end", "text": self.answer}))
                await ws.send(json.dumps({"type": "response.listen.end", "cause": "speech_end"}))


async def _session(answer: str, timing_events: bool = True):
    fake = FakeFurhat(answer, timing_events)
    try:
        server = await websockets.serve(fake.handler, "127.0.0.1", PORT)
    except OSError:
        pytest.skip("port 9000 is busy (is a Virtual Furhat running?)")
    partials: list[str] = []

    async def on_partial(text: str) -> None:
        partials.append(text)

    try:
        async with FurhatRobot(FurhatSettings()) as robot:
            await robot.say("Hello there.")
            await robot.gesture("Nod")
            heard = await robot.listen(
                ListenSettings(no_speech_timeout=1, end_speech_timeout=SILENCE_WAIT, max_seconds=5),
                on_partial=on_partial,
            )
            await asyncio.sleep(0.05)
    finally:
        server.close()
        await server.wait_closed()
    return fake, heard, partials


def test_connect_speak_listen_gesture() -> None:
    fake, heard, partials = asyncio.run(_session("I like robots"))
    types = [m["type"] for m in fake.received]
    assert types[0] == "request.auth"
    voice = next(m for m in fake.received if m["type"] == "request.voice.config")
    assert voice["voice_id"] == "TonyNeural (en-US) - Microsoft Azure"
    # The listening language is set after the voice, so the voice can't switch it.
    assert types.index("request.listen.config") > types.index("request.voice.config")
    assert any(m["type"] == "request.speak.text" and m["text"] == "Hello there." for m in fake.received)
    assert any(m["type"] == "request.gesture.start" and m["name"] == "Nod" for m in fake.received)
    assert heard.text == "I like robots" and heard.cause == "speech_end"
    assert partials == ["I like", "I like robots"]


def test_speech_end_excludes_the_trailing_silence() -> None:
    _, heard, _ = asyncio.run(_session("I like robots"))
    # The user talked for ~0.2 s; the 0.3 s of silence after must not count.
    assert heard.duration is not None
    assert 0.1 < heard.duration < 0.2 + SILENCE_WAIT / 2


def test_speech_start_is_estimated_without_timing_events() -> None:
    _, heard, _ = asyncio.run(_session("I like robots", timing_events=False))
    # The 0.8 s of waiting before speaking must not count: 3 words at 2.5 words/s = 1.2 s.
    assert heard.start_estimated
    assert abs(heard.duration - 3 / 2.5) < 0.05


def test_voice_by_name_still_works() -> None:
    async def go():
        fake = FakeFurhat("hi")
        server = await websockets.serve(fake.handler, "127.0.0.1", PORT)
        try:
            async with FurhatRobot(FurhatSettings(voice_name="Gregory-Neural", voice_provider="Amazon Polly")):
                pass
        finally:
            server.close()
            await server.wait_closed()
        return next(m for m in fake.received if m["type"] == "request.voice.config")

    try:
        voice = asyncio.run(go())
    except OSError:
        pytest.skip("port 9000 is busy")
    assert voice["name"] == "Gregory-Neural" and voice["provider"] == "Amazon Polly" and "voice_id" not in voice


def test_silence() -> None:
    _, heard, _ = asyncio.run(_session(""))
    assert heard.is_silence and heard.cause == "silence_timeout"
