"""Connection to the Virtual Furhat through the Furhat Realtime API.

How it talks to Furhat
----------------------
The Realtime API is one WebSocket (ws://<host>:9000/v1/events) that stays open.
Both sides send JSON messages: ours start with ``request.``, Furhat's with
``response.``. The `furhat-realtime-api` package opens the socket, logs in and
runs a background reader that calls our handlers for each incoming message.

How the microphone works
------------------------
Furhat's built-in speech recognition listens on the laptop microphone chosen in
the Virtual Furhat's web interface (Settings > Microphone). We only start and
stop listening and receive the text:

    request.listen.start  ->  response.hear.start    the user started talking
                              response.hear.partial  live text while talking
                              response.hear.end      final text
                              response.listen.end    done, with a cause

Virtual Furhat notes: there is no robot camera (perception uses the laptop
webcam) and the virtual robot cannot see the user, so "look at the user" is a
fixed point in front of it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Self

from affect_chat.robot.base import (
    ERROR,
    MAX_DURATION,
    SILENCE,
    Heard,
    ListenSettings,
    PartialHandler,
)

logger = logging.getLogger(__name__)

# Typical conversational pace, used only when Furhat sends no "speech started" event.
SPEECH_WORDS_PER_SECOND = 2.5


@dataclass
class FurhatSettings:
    host: str = "127.0.0.1"  # Virtual Furhat on this laptop
    auth_key: str | None = None  # not needed for a local Virtual Furhat
    language: str = "en-US"  # speech recognition language
    # Microsoft Azure Neural voice, US English. Neural voices send mouth-shape timing
    # (visemes), so the lips move; Amazon Polly *generative* voices do not.
    # Either an exact voice ID (contains " - ") or a voice name. None = keep current voice.
    voice_name: str | None = "TonyNeural (en-US) - Microsoft Azure"
    voice_provider: str | None = None  # only used with a plain name
    voice_language: str | None = "en-US"  # only used with a plain name
    face_id: str | None = None  # None = keep current face
    user_position: tuple[float, float, float] = (0.0, 0.0, 1.0)  # straight ahead, 1 m


class FurhatRobot:
    def __init__(self, settings: FurhatSettings | None = None) -> None:
        self.settings = settings or FurhatSettings()
        self._client = None
        self._events = None

    # --------------------------------------------------------------- connection

    async def connect(self) -> None:
        try:
            from furhat_realtime_api import AsyncFurhatClient, Events
        except ImportError as error:  # pragma: no cover - depends on environment
            raise RuntimeError('furhat-realtime-api is missing: pip install -e ".[furhat]"') from error

        s = self.settings
        self._events = Events
        self._client = AsyncFurhatClient(s.host, s.auth_key)
        self._client.set_logging_level(logging.WARNING)
        try:
            await self._client.connect()
        except OSError as error:
            raise RuntimeError(
                f"Could not reach Furhat at ws://{s.host}:9000. Is the Virtual Furhat "
                "running, and is the Realtime API turned on in its web interface?"
            ) from error

        if s.voice_name:
            await self._set_voice()
        # Set the listening language after the voice: a voice change can switch it.
        await self._client.request_listen_config(languages=[s.language])
        if s.face_id:
            await self._client.request_face_config(face_id=s.face_id)
        await self.look_at_user()
        logger.info("Connected to Furhat at %s", s.host)

    async def disconnect(self) -> None:
        if self._client is not None:
            await self._client.disconnect()
            self._client = None

    async def __aenter__(self) -> Self:
        await self.connect()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.disconnect()

    @property
    def client(self):
        if self._client is None:
            raise RuntimeError("Not connected to Furhat; call connect() first")
        return self._client

    async def _set_voice(self) -> None:
        s = self.settings
        if " - " in s.voice_name:  # a full voice ID as listed by furhat_probe.py
            request = {"voice_id": s.voice_name}
            wanted = s.voice_name
        else:
            request = {"name": s.voice_name, "provider": s.voice_provider, "language": s.voice_language}
            wanted = s.voice_name
        try:
            status = await self._client.request_voice_config(**request)
        except TimeoutError:
            logger.warning("Furhat did not confirm the voice change to %s", s.voice_name)
            return
        current = str((status or {}).get("voice_id", ""))
        if wanted.lower() not in current.lower():
            print(
                f"Warning: Furhat's voice is {current!r}, not {s.voice_name!r}. "
                "Run scripts/furhat_probe.py to list voices and pass one with --voice."
            )

    # ------------------------------------------------------------------ speaking

    async def say(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        # abort=False queues behind anything Furhat is already saying.
        event = {"type": self._events.request_speak_text, "text": text, "abort": False}
        # The library's own wait gives up after 30 s; long replies need more.
        timeout = 10.0 + 0.6 * len(text.split())
        try:
            result = await self.client.send_event_and_wait(
                event, self._events.response_speak_end, timeout=timeout
            )
        except TimeoutError:
            logger.warning("Furhat did not finish speaking within %.0f s", timeout)
            return
        if result and result.get("failed"):
            logger.warning("Furhat could not say: %r", text[:60])

    async def stop_speaking(self) -> None:
        await self.client.request_speak_stop()

    # ----------------------------------------------------------------- listening

    async def listen(
        self, settings: ListenSettings | None = None, on_partial: PartialHandler | None = None
    ) -> Heard:
        s = settings or ListenSettings()
        events = self._events
        heard = Heard(text="", cause=SILENCE, listen_started_at=time.time())
        last_partial_at: list[float] = []
        done = asyncio.Event()
        partial_tasks: set[asyncio.Task] = set()

        async def on_hear_start(_: dict) -> None:
            heard.speech_started_at = heard.speech_started_at or time.time()

        async def on_hear_partial(event: dict) -> None:
            now = time.time()
            heard.speech_started_at = heard.speech_started_at or now
            last_partial_at.append(now)
            if on_partial is not None:
                # In a task, so a slow callback never blocks the message reader.
                task = asyncio.create_task(on_partial(event.get("text", "")))
                partial_tasks.add(task)
                task.add_done_callback(partial_tasks.discard)

        async def on_hear_end(event: dict) -> None:
            heard.text = event.get("text") or ""
            # hear.end arrives after Furhat has waited out end_speech_timeout of
            # silence, so the user actually stopped talking about that much earlier.
            now = time.time()
            end = now - s.end_speech_timeout
            if last_partial_at:
                end = max(end, last_partial_at[-1])
            end = max(end, heard.listen_started_at)
            if heard.speech_started_at is None:
                # Without hear.start or partials, falling back to when listening began
                # would count the waiting time as speech. Estimate from the word count.
                words = len(heard.text.split())
                heard.speech_started_at = max(heard.listen_started_at, end - words / SPEECH_WORDS_PER_SECOND)
                heard.start_estimated = True
            heard.speech_ended_at = max(heard.speech_started_at, end)
            logger.debug(
                "heard %r: listen +0.0 s, speech %+.1f..%+.1f s, hear.end %+.1f s%s",
                heard.text[:40], heard.speech_started_at - heard.listen_started_at,
                heard.speech_ended_at - heard.listen_started_at, now - heard.listen_started_at,
                " (start estimated)" if heard.start_estimated else "",
            )

        async def on_listen_end(event: dict) -> None:
            heard.cause = event.get("cause") or heard.cause
            done.set()

        with self.client.scoped_handlers() as add_handler:
            add_handler(events.response_hear_start, on_hear_start)
            add_handler(events.response_hear_partial, on_hear_partial)
            add_handler(events.response_hear_end, on_hear_end)
            add_handler(events.response_listen_end, on_listen_end)
            await self.client.request_listen_start(
                partial=True,
                concat=True,  # join short pauses into one utterance
                stop_no_speech=True,
                stop_robot_start=True,  # stop if Furhat starts speaking
                stop_user_end=True,
                no_speech_timeout=s.no_speech_timeout,
                end_speech_timeout=s.end_speech_timeout,
            )
            try:
                await asyncio.wait_for(done.wait(), timeout=s.max_seconds + s.no_speech_timeout)
            except TimeoutError:
                heard.cause = MAX_DURATION
                await self.client.request_listen_stop()
                try:
                    await asyncio.wait_for(done.wait(), timeout=3.0)
                except TimeoutError:
                    heard.cause = ERROR
            for task in list(partial_tasks):
                task.cancel()
        return heard

    async def stop_listening(self) -> None:
        await self.client.request_listen_stop()

    # ---------------------------------------------------------- face and head

    async def gesture(self, name: str) -> None:
        await self.client.request_gesture_start(name, wait=False)

    async def look_at(self, x: float, y: float, z: float) -> None:
        await self.client.request_attend_location(x, y, z)

    async def look_at_user(self) -> None:
        await self.look_at(*self.settings.user_position)
