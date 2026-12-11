# Furhat connection, Gemini chat, webcam perception and the dialogue interface

What is built now: talking to the Virtual Furhat from Python, listening through
Furhat's built-in speech recognition, a free chat answered by Gemini, and
Tea's webcam perception (emotion, eye contact, head pose) running alongside.
The interview state machine and the report are added later in small steps; the
folders follow the "Interview coach pipeline" board.

## Project structure

| Folder | Board box | Status |
| --- | --- | --- |
| `src/affect_chat/robot/` | FurhatRobot adapter, Virtual Furhat | Built |
| `src/affect_chat/llm/` | LLM coach (Gemini) | Built: free chat |
| `src/affect_chat/dialogue/` | State machine (in control) | Built: base class, free chat, interview |
| `src/affect_chat/perception/` | Webcam, face crop, DINOv3, OpenFace, smoothing, AffectTimeline | Built (from TeasTest) |
| `src/affect_chat/behaviour/` | Behaviour per affect | Built: style table + adaptive free chat |
| `src/affect_chat/scoring/` | Scoring + critique | Built (11 Dec) |
| `src/affect_chat/report/` | Session log, final report | Built (11 Dec) |

```text
scripts/chat_with_furhat.py
        │  builds the pieces and calls run_dialogue(FreeChat(GeminiChat), FurhatRobot)
        ▼
dialogue/  FreeChat (a StateMachine) ── reply(text) ──> llm/  GeminiChat
        │  say() / listen() / gesture() / look_at()
        ▼
robot/     FurhatRobot ── WebSocket (Realtime API) ──> Virtual Furhat (voice, face, mic + ASR)

perception/  Perception thread: webcam ─> face ─> DINOv3 + head, OpenFace gaze/head pose
             └─ push(Observation) ─> PerceptionTimeline <─ summary(start, end) ── FreeChat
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

`FurhatRobot.connect()` sets the voice (`TonyNeural (en-US) - Microsoft Azure`;
see the lips note below), then the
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
live text, or `hear.end` minus `end_speech_timeout`). If Furhat sends neither
`hear.start` nor live text, the start is estimated from the word count (2.5
words per second) instead of counting the wait before the user spoke, and
`Heard.start_estimated` is set (shown as `~` in the chat). Run the chat with
`-v` to see the exact speech timings for each utterance. Answer length and the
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

## Webcam perception: `perception/`

Tea's TeasTest scripts, restructured so they load once and run in a background
thread next to the dialogue. TeasTest itself is unchanged (and `ML.py` there is
still how the emotion head is trained).

| File | From TeasTest | Does |
| --- | --- | --- |
| `faces.py` | PreprocessFromCam.py | RetinaFace (OpenFace) finds faces; the largest one is the user; 224x224 crop + 5 landmarks |
| `emotion.py` | EmotionRecognizer.py | Frozen DINOv3 patches (196 x 384) -> Tea's trained head -> 7 emotion probabilities |
| `cues.py` | NonVerbalCues.py | Gaze from OpenFace's multitask model (eye contact = within 10 degrees), head pose from the landmarks |
| `timeline.py` | SlidingWindow | Shared, thread-safe store; `summary(start, end)` averages probabilities like Tea's 2 s window |
| `affect.py` | | The 7 emotions and the spec's 4 interview states |
| `runner.py` | the `__main__` loop | `Perception`: models + webcam + background thread; records latency per frame |
| `weights.py` | | Finds or downloads the weights |

Each processed frame becomes an `Observation` (time, emotion probabilities, eye
contact, gaze and head angles, latency). The dialogue asks for a `Summary` over
any window, normally one utterance, using the robot's `Heard` times:

```python
summary = timeline.summary(heard.speech_started_at, heard.speech_ended_at)
summary.state            # nervous / composed / confident / tense
summary.emotion, summary.confidence, summary.eye_contact_ratio, summary.head_yaw
```

Interview states (spec): fear, sad, surprise -> nervous; neutral -> composed;
happy -> confident; angry, disgust -> tense.

**Calibration.** The first webcam tests read a relaxed face as "sad 43%"
(nervous) with eye contact around 10%, because the person looked at Furhat's
window, not into the camera. So each session starts with a few seconds of the
person relaxed and looking at Furhat, stored as their baseline
(`timeline.calibrate(start, end)`). After that:

| | Before calibration | After calibration |
| --- | --- | --- |
| Interview state | the top emotion if its probability is at least 0.4, else composed | the non-neutral emotion that rose most above the baseline, if it rose at least 0.15, else composed |
| Eye contact | gaze within 10 degrees of the camera | gaze within 4 degrees of the baseline gaze (where Furhat is) |
| Gaze and head angles | raw | relative to the baseline |

The gaze model reports much smaller angles than the real ones: in the first
test, eye contact only dropped when looking about 45 degrees away with a
10 degree tolerance, so it counted the whole screen. With 4 degrees, looking
away from Furhat's window should count as no eye contact; tune it with
`--eye-contact-deg` in both scripts. Calibration also measures how much the
gaze reading jitters while the person sits still and warns if that is large
compared with the tolerance (eye contact would flicker). The emotion numbers
(0.4, 0.15) are also first guesses to tune on recordings. The person
must keep a relaxed face during calibration: a smile recorded as baseline makes
later smiles read as composed. `FreeChat` calibrates on its own when started
with a webcam (Furhat asks the person to look at it for 4 s);
`run_perception.py` calibrates during its first seconds and again when you
press `c`. In the interview, the warm-up question is the natural place for it.

`FreeChat` takes the timeline as `perception=` and, after each utterance,
prints and stores (in `affect_log`) how the person seemed while saying it.
Gemini is not told yet.

**Weights.** OpenFace's three files (`Alignment_RetinaFace.pth`,
`mobilenetV1X0.25_pretrain.tar`, `MTL_backbone.pth`, ~108 MB) download into
`weights/` at the repo root on first run (gitignored). The emotion head is
Tea's `TeaEdelborg/emotion-head` from Hugging Face, or `weights/emotion_head.pt`
if present (or `--head path` in `run_perception.py`). DINOv3 is gated: accept
its terms on Hugging Face and set `HF_TOKEN` in `.env`.

**Install.** `pip install -e ".[perception]"`, then
`pip install --no-deps openface-test`. OpenFace's package pins very old
versions (numpy 1.26, Pillow 9.4, huggingface_hub 0.21) that clash with DINOv3
and have no builds for new Python versions; it works with current versions, so
it is installed without its pins.

**Latency.** `perception.stats()` reports the median and 90th-percentile time
from frame capture to observation and the share within 500 ms (the spec's
metric). Both scripts print it at the end.

**Note for the report.** The head is trained on FER2013 (Tea's "changing
dataset" commit), not DiffusionFER as in the project specification.

## Behaviour per affect: `behaviour/`

`behaviour/styles.py` holds the dialogue design's table (the same one the
earlier interview state machine used): per interview state, the sentence
length and pauses, the gestures, glances while listening, and the tone for the
LLM. The interview state machine will reuse `STYLES`.

`AdaptiveBehaviour` applies it in the free chat, with
`chat_with_furhat.py --webcam --adaptive`:

| When | What decides | What Furhat does |
| --- | --- | --- |
| Before a reply | how the person seemed while saying their last utterance (at least the last 2 s of it) | the style's gesture (Smile when nervous or tense, Thoughtful when confident), then the reply split into short sentences with 1 s pauses when nervous or tense, as one utterance otherwise |
| The wording | the same style | Gemini gets one bracketed line before the user's words, e.g. `[How to word your reply: Be warm and reassuring ... Keep each sentence under 15 words.]`; its system prompt says to follow it without mentioning it |
| While listening | the live state (last 2 s) | nods (every 6 s nervous, 15 s composed, never confident or tense) and short glances away (nervous, tense), only while the person talks: while Furhat sends live text, or from 2 s after listening starts if it sends none |

The terminal shows the chosen style per reply, e.g.
`style: nervous: smile, sentences <= 15 words, 1 s pauses, nods every 6 s, glances away`.

**Removing it** (when the interview state machine takes over): delete the
`--adaptive` option and the `AdaptiveBehaviour(...)` line in
`chat_with_furhat.py`, the `behaviour` parameter and the `if self.behaviour`
blocks in `free_chat.py`. Gemini's `style=` argument and the bracket rule in
its system prompt can stay (unused) or go. Keep `behaviour/styles.py` for the
interview.

Gesture names checked with `furhat_probe.py` on 9 Dec: Nod, Smile, BigSmile,
BrowRaise, Thoughtful, Shake, Blink, Surprise, Wink, CloseEyes, OpenEyes,
Roll, GazeAway, ExpressSad and Oh all exist on the Virtual Furhat. The face in
use was `dog - default`; for the interview pass an adult face, e.g.
`--face "adult - default"`.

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

## Scoring, critique, session log and report (11 Dec)

After each question (and its follow-up, if any) the interview goes to the
`critique` state:

```text
answer(s) ──> rubric.measure()            Python: length, pace, eye contact, smiling,
          │                               composure, head movement (1-5 each)
          ├─> LLM call 1: ask_json()      one-off JSON, outside the chat history:
          │                               relevance, structure, specificity, off_topic,
          │                               filler words  ──> rubric.add_fillers()
          └─> LLM call 2: reply()         2-3 spoken sentences: one strength, one improvement,
                                          in the current style
Furhat: "Thank you." + Thoughtful gesture while both run; speaks call 2 when it is back.
Call 1 finishes in the background and feeds the final feedback, the log and the report.
```

- Bands for the delivery scores are at the top of `scoring/rubric.py`; eye contact
  scores best at 50-85 % (staring is not rewarded), smiling at 10-60 %.
- Filler words: the LLM lists them with counts (it can tell "like" the filler from
  "like" the verb), Python caps each count at what is really in the transcript.
  Furhat's ASR often drops "um"/"uh", so it is a lower bound.
- A failing LLM never stops the interview: no critique is spoken, or the scores are
  missing with an `error` note.
- `--no-critique` turns the spoken critique off (scores are still made).

The session log (`report/session.py`) is written to `artifacts/sessions/interview-<time>.json`
after each question and at the end: answers with timings, webcam summaries,
per-frame affect (`PerceptionTimeline.frame_details`, at most 5 per second),
styles, scores, critiques, calibration, the final feedback and the transcript.
`report/html.py` turns it into one self-contained HTML page (overall scores,
feedback, per question the critique, scores with what was measured, the answers
and an affect plot: state strip, eye contact over time, smile ticks).
`run_interview.py` opens it at the end; `scripts/make_report.py` rebuilds it.

## Running

```bash
pip install -e ".[furhat,llm,perception,dev]"
pip install --no-deps openface-test
python scripts/furhat_probe.py                      # connection, voices, faces, gestures
python scripts/run_perception.py                    # webcam window + CSV log, no Furhat
python scripts/chat_with_furhat.py                  # Virtual Furhat + microphone
python scripts/chat_with_furhat.py --webcam         # ... plus webcam perception
python scripts/chat_with_furhat.py --webcam --adaptive  # ... and Furhat adapts to how you seem
python scripts/chat_with_furhat.py --robot console  # without Furhat
python scripts/run_interview.py --webcam --adaptive --face "adult - default"  # the interview coach
python scripts/make_report.py                       # rebuild the newest report
pytest tests/test_dialogue.py tests/test_furhat_adapter.py tests/test_perception.py tests/test_behaviour.py
```

Say "goodbye" to end the chat; it also ends after three silences in a row.

## Known issues

- **Perception may need more fine-tuning** (works as of 9 Dec after calibration):
  the emotion shift margin (0.15), the eye-contact tolerance (4 degrees, gaze
  jitter was 3.6 degrees in one test), calibration needing at least 8 face
  frames (slow machines retry), and latency (159-229 ms normally, ~500 ms when
  the laptop was under load). Options if needed: calibration that waits for
  enough frames, face detection on a half-size image, gaze every other frame.

- **Lips (solved 9 Dec):** the lips did not move with Amazon Polly
  *generative* voices (`Matthew-generative`, `Isabelle-generative`). Furhat
  moves the lips from the voice's mouth-shape timing (visemes), and Amazon
  does not provide that for generative voices. Neural voices work; the default
  is now `TonyNeural (en-US) - Microsoft Azure`. Pick another voice with
  `--voice "<voice id>"` (`furhat_probe.py` lists them all), but avoid
  `-generative` ones.
- Gesture names other than the ones the probe reports as OK do nothing.
- Behaviour per affect: the intervals (nod every 6 s, glance every 12 s, 1 s
  pauses) come from the dialogue design and have not been tuned on people yet.
