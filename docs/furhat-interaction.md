# Furhat connection, Gemini chat and the dialogue interface

What is built now: talking to the Virtual Furhat from Python, listening through
Furhat's built-in speech recognition, and a free chat answered by Gemini. The
interview state machine, perception and the report are added later in small
steps; the folders already follow the "Interview coach pipeline" board.

## Project structure

| Folder | Board box | Status |
| --- | --- | --- |
| `src/affect_chat/robot/` | FurhatRobot adapter, Virtual Furhat | Built |
| `src/affect_chat/llm/` | LLM coach (Gemini) | Built: free chat |
| `src/affect_chat/dialogue/` | State machine (in control) | Built: base class + free chat |
| `src/affect_chat/perception/` | Webcam, face crop, DINOv3, OpenFace, smoothing | Placeholder |
| `src/affect_chat/report/` | Session log, final report | Placeholder |

```text
scripts/chat_with_furhat.py
        │  builds the pieces and calls run_dialogue(FreeChat(GeminiChat), FurhatRobot)
        ▼
dialogue/  FreeChat (a StateMachine) ── reply(text) ──> llm/  GeminiChat
        │  say() / listen() / gesture() / look_at()
        ▼
robot/     FurhatRobot ── WebSocket (Realtime API) ──> Virtual Furhat (voice, face, mic + ASR)
```

## Talking to Furhat: `robot/`

`robot/base.py` defines `Robot`, everything a dialogue can ask the robot to do.
It is turn-based: each call does one thing and returns when it is done.

| Method | Does |
| --- | --- |
| `say(text)` | Speaks with Furhat's own voice; returns when finished |
| `listen(settings, on_partial)` | Listens for one utterance; returns a `Heard` |
| `gesture(name)` | Starts a gesture (e.g. `Nod`, `Smile`) without waiting |
| `look_at(x, y, z)`, `look_at_user()` | Turns the head (metres; x right, y up, z forward) |
| `stop_speaking()` | Stops speech |

Three implementations: `FurhatRobot` (the Virtual Furhat), `ConsoleRobot`
(type instead of talk) and `ScriptedRobot` (canned answers, for tests).

### How the Furhat communication works

The Realtime API is one WebSocket, `ws://127.0.0.1:9000/v1/events`, that stays
open. Both sides send JSON messages: ours start with `request.`, Furhat's with
`response.`. The `furhat-realtime-api` package opens the socket, logs in and
runs a background reader that calls our handlers for each incoming message.

`FurhatRobot.connect()` sets the voice (Amazon Matthew, US English), then the
listening language (`en-US`; set after the voice because a voice change can
switch it), and turns the head to a point straight ahead (the virtual Furhat
cannot see the user).

### How speech is detected

Furhat's built-in speech recognition listens on the microphone chosen in the
Virtual Furhat's web interface. `listen()` sends `request.listen.start` and
collects what comes back:

| Furhat sends | Meaning | Stored in `Heard` |
| --- | --- | --- |
| `response.hear.start` | the user started talking | `speech_started_at` |
| `response.hear.partial` | live text while talking | passed to `on_partial` |
| `response.hear.end` | final text | `text`, `speech_ended_at` |
| `response.listen.end` | listening is over | `cause` |

`ListenSettings` controls the timing: `no_speech_timeout` (give up if nobody
speaks), `end_speech_timeout` (this much silence ends the utterance; short for
chat, longer for interview answers) and `max_seconds`.

`hear.end` only arrives after Furhat has waited out the silence, so
`speech_ended_at` is corrected to when the user actually stopped (the last
live text, or `hear.end` minus `end_speech_timeout`). Answer length and the
time window for webcam affect will use these times. They are `time.time()`
values so they line up with perception timestamps.

## Gemini: `llm/`

`GeminiChat` keeps the conversation history and returns answers cleaned for
speech (no markdown, lists or links). The key comes from `.env`:

```text
LLM_API_KEY=...            # from aistudio.google.com
LLM_MODEL=gemini-3.6-flash # optional
```

Anything with `async reply(text) -> str` works as a chat model, so tests use a
fake. For the interview, the LLM calls from the "LLM stuff" doc are added here.

## Plugging in a state machine: `dialogue/`

A dialogue is anything with `async run(robot)`. `StateMachine` is a small base
class: one async method per state, each returning the name of the next state,
until `"done"`. `run_dialogue()` connects, runs and always disconnects.

```python
from affect_chat.dialogue import StateMachine, run_dialogue
from affect_chat.robot import FurhatRobot, ListenSettings

class Interview(StateMachine):
    start = "greeting"

    async def greeting(self) -> str:
        await self.robot.say("Hi, I'm your interview coach. Ready to begin?")
        heard = await self.robot.listen()
        return "greeting" if heard.is_silence else "question"

    async def question(self) -> str:
        await self.robot.say("Tell me a bit about yourself.")
        answer = await self.robot.listen(ListenSettings(end_speech_timeout=3.0))
        print(answer.text, answer.duration)
        return "done"

await run_dialogue(Interview(), FurhatRobot())
```

`self.trace` lists every state visited, which makes the flow easy to test with
`ScriptedRobot`. `dialogue/free_chat.py` is a complete working example:
greet → listen → respond → listen … → goodbye.

## Running

```bash
pip install -e ".[furhat,llm,dev]"
python scripts/furhat_probe.py                      # connection, voices, faces, gestures
python scripts/chat_with_furhat.py                  # Virtual Furhat + microphone
python scripts/chat_with_furhat.py --robot console  # without Furhat
pytest tests/test_dialogue.py tests/test_furhat_adapter.py
```

Say "goodbye" to end the chat; it also ends after three silences in a row.

## Known issues

- The Virtual Furhat's lips do not move on Daniel's laptop, even from the web
  interface with any face; this is in the SDK, not our code.
- Gesture names other than the ones the probe reports as OK do nothing.
