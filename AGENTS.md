# AGENTS.md: handoff guide for AI coding assistants

Read this before changing anything. It explains what the project is, how the
code fits together, which decisions are already made (and why), what works,
what is left, and the traps we already fell into. Written 11 Dec 2026 by the
AI assistant that built most of `robot/`, `llm/`, `dialogue/`, `behaviour/`,
`scoring/` and `report/` with Daniel. Keep it up to date when you change
something important.

## 1. The project in one paragraph

A **multimodal job-interview coach** for the Uppsala course Intelligent
Interactive Systems (1MD032). A **Virtual Furhat** (software only, no physical
robot) runs a mock interview. A **webcam pipeline** reads the candidate's face
(DINOv3 emotion + OpenFace gaze and head pose). A **Python state machine**
controls the interview. **Gemini** only words things: follow-up questions,
short critiques and the final feedback. Furhat **adapts** its behaviour
(pacing, gestures, tone, follow-up kind) to how the candidate seems. Every
interview is saved as JSON and turned into an **HTML report** with scores and
affect plots.

- Team: Daniel Alariksson (repo owner, Furhat/LLM/dialogue), Tea Edelborg
  (perception, emotion model, tuning), Edvin Martna (repo skeleton, model
  evaluation pipeline), Ivar Jonsson.
- **Checkpoint Mon 14 Dec 2026: working integrated prototype** (Feedback
  Session 2). The focus is the technical side; the written report is not the
  priority.
- Specification: `Project_specification 1.pdf` (in the team's Claude Project,
  not in the repo). The dialogue design (states, Q1-Q4, follow-ups, rubric,
  affect -> behaviour table) is `Dialoge design.docx`, also in the Claude Project.

## 2. Working rules (please follow)

1. **Do not commit, push or run git commands that change history unless the
   person you work for asks.** Daniel handles git himself.
2. **Never write API keys or tokens into files.** Keys live in `.env` in the
   repo root (gitignored): `LLM_API_KEY=...` (or `GEMINI_API_KEY`), optional
   `LLM_MODEL=...`, and `HF_TOKEN=...` for the gated DINOv3 model.
3. **Do not touch `TeasTest/`.** These are Tea's original scripts, kept as the
   reference. Her pipeline was restructured into `src/affect_chat/perception/`.
4. **Leave other people's areas alone unless asked:** `evaluation/`,
   `pipeline/`, `api/`, `adapters/`, `main.py` (Edvin's skeleton and evaluation
   code). Do not run `ruff --fix` over the whole repo: it rewrites their files.
   Lint only files you changed.
5. **Keep line endings as they are.** Some files are CRLF (committed from
   Windows: `dialogue/interview.py`, `perception/timeline.py`,
   `scripts/run_interview.py`, `tests/test_interview.py`, ...), most are LF.
   Rewriting a CRLF file as LF makes git show the whole file as changed.
6. **Python decides, the LLM words.** The flow, the rules and every number come
   from Python. Gemini only writes sentences, and its JSON output is checked and
   clamped. A failing LLM must never stop the interview: always have a fallback.
7. **Webcam results are uncertain estimates.** Prompts and reports must say so
   and never state them as facts about the person ("seemed", "estimate").
8. **Adaptive behaviour must stay removable.** Without `--adaptive` (no
   `AdaptiveBehaviour`), and without `--webcam` (no timeline), everything still
   runs, as a composed, non-adaptive interview. This is the comparison
   condition.
9. Run the tests before you hand back (section 8) and add tests for new
   behaviour. Plain, short sentences in docs and comments; the team reads them.

## 3. Setup and running

The team uses Windows laptops, conda base environment, Python 3.14 (3.11+
works; `torch.jit.load` prints a FutureWarning on 3.14, harmless).

```bash
pip install -e ".[furhat,llm,perception,dev]"
pip install --no-deps openface-test      # its pinned versions clash with DINOv3 / Python 3.14
```

Virtual Furhat: start it from the Furhat Launcher, **turn on the Realtime API**
(WebSocket `ws://127.0.0.1:9000/v1/events`), pick microphone and speakers in its
web UI (http://localhost:8080). Weights download themselves on first use:
OpenFace weights from Hugging Face `nutPace/openface_weights` into `weights/`
(gitignored; the folder must be named `weights`), the emotion head from
`TeaEdelborg/emotion-head`, DINOv3 `facebook/dinov3-vits16plus-pretrain-lvd1689m`
(gated: needs `HF_TOKEN` and accepted terms).

```bash
python scripts/furhat_probe.py                       # connection, all voices, faces, gestures (--asr: test the mic)
python scripts/run_perception.py                     # webcam window, calibration ('c'), CSV in artifacts/perception
python scripts/emotion_check.py                      # Tea: measure silent / talking / smiling per person
python scripts/chat_with_furhat.py [--webcam --adaptive]   # free chat with Gemini (older demo)
python scripts/run_interview.py --webcam --adaptive --face "adult - default"   # THE DEMO
python scripts/run_interview.py --robot console      # no Furhat, no webcam: type answers
python scripts/make_report.py [session.json]         # rebuild/open the newest report
```

`run_interview.py` flags: `--webcam`, `--adaptive` (needs `--webcam`),
`--no-critique`, `--no-report`, `--camera N`, `--eye-contact-deg X`, `--voice`,
`--face`, `--model`, `--sessions DIR`, `-v` (state changes and timings).

## 4. Architecture

The team's whiteboard "Interview coach pipeline" (a Claude artifact) shows the
boxes below. **It is out of date**: it still shows perception as "to build" and
the session log as built. Trust this file and the code.

```text
scripts/run_interview.py  builds everything, then run_dialogue(Interview, robot)

 webcam ─> perception/ (background thread) ─> PerceptionTimeline (shared, thread-safe)
                                                     │ summary(start, end), frame_details(...)
 mic ─> Virtual Furhat ASR ─> robot/FurhatRobot ─> dialogue/Interview (state machine, in control)
                       (text + timings only)          │            │              │
                                                      │            │              └─> report/session.py (JSON log)
                                behaviour/AdaptiveBehaviour        │                     └─> report/html.py (report)
                                (style per affect: pacing,         ├─> llm/GeminiChat.reply()     follow-ups, critique, feedback
                                 gestures, nods, tone)             ├─> llm/GeminiChat.ask_json()  content scores (one-off JSON)
                                                                   └─> scoring/  delivery scores (Python) + content parsing
```

| Folder (`src/affect_chat/`) | What it does | Key names |
| --- | --- | --- |
| `robot/` | Furhat Realtime API adapter + fakes | `Robot` protocol (`say`, `listen`, `gesture`, `look_at`, `look_at_user`), `FurhatRobot`, `FurhatSettings`, `ListenSettings`, `Heard`, `ConsoleRobot`, `ScriptedRobot` |
| `llm/` | Gemini | `GeminiChat` (`from_env`, `reply(text, style)`, `ask_json(prompt, system_prompt)`), `clean_for_speech`, `ChatModel` protocol |
| `perception/` | Webcam pipeline (from TeasTest) | `Perception` thread, `PerceptionTimeline`, `Observation`, `Summary`, `Calibration`, `AffectState`, `EMOTIONS` |
| `behaviour/` | Behaviour per affect (dialogue design table) | `STYLES`, `BehaviourStyle`, `AdaptiveBehaviour` (`update`, `speak`, `listening`) |
| `dialogue/` | State machines | `StateMachine`, `run_dialogue`, `Interview`, `InterviewSettings`, `QUESTIONS`, `FreeChat`, `intents.wants_repeat/wants_stop` |
| `scoring/` | Scores after each question | `rubric.measure`, `add_fillers`, `band_score`; `content.assess_prompt`, `parse_content`, `Content` |
| `report/` | Session log + HTML report | `save_session`, `load_session`, `render_report`, `write_report` |

### How the pieces work

- **Furhat** (`robot/furhat.py`): `furhat-realtime-api` (AsyncFurhatClient).
  Furhat's own ASR listens on the laptop mic; Python receives only text and
  timings (`hear.start`, `hear.partial`, `hear.end`, `listen.end` with a cause),
  never audio. `listen()` corrects the speech end time to the last partial; with
  no start event it estimates the start at 2.5 words/s. `say()` waits until
  speech ends (timeout `10 + 0.6 * words` s). All times are `time.time()`, the
  same clock as the webcam observations, so answers and frames line up.
- **Voice**: default `TonyNeural (en-US) - Microsoft Azure` (sent as `voice_id`
  because the name contains " - "). Amazon Polly **generative** voices send no
  visemes, so the lips do not move: do not switch to them.
- **Gemini** (`llm/gemini.py`): default model `gemini-3.6-flash`,
  `thinking_level="low"` for speed. The interview's chat keeps history (so the
  final feedback knows the critiques). The style line goes first, as
  `[How to word your reply: ...]`; the system prompt says to follow it and never
  quote it. `ask_json` is a one-off request outside the history with
  `response_mime_type="application/json"`. Older `google-genai` without
  `thinking_level` falls back to no thinking config instead of crashing.
- **Perception** (`perception/`): RetinaFace crop (224) -> DINOv3 patch features
  -> Tea's TorchScript head -> 7 emotions (FER2013 order `neutral, happy, sad,
  surprise, fear, disgust, angry`). OpenFace MTL for gaze; head pose by solvePnP
  on 5 landmarks. Typical latency 160-230 ms per frame.
- **Interview states** (`AffectState`): fear/sad/surprise -> nervous, neutral ->
  composed, happy -> confident, angry/disgust -> tense.
- **Calibration** (`perception/timeline.py`, read its docstring): (1) a silent
  baseline, a few seconds looking at Furhat at the start; (2) Tea's **talking
  baseline** from the warm-up answer, because talking alone raised "happy" by
  ~20 points (FER2013 was trained on stills, where an open mouth means laughing).
  After calibration a state counts when an emotion rises above the baseline by a
  margin. Eye contact = gaze within `eye_contact_deg` of the baseline gaze. Low
  eye contact turns composed -> nervous and confident -> composed.
- **Behaviour per affect** (`behaviour/`): a `STYLES` row per state (sentence
  length + pauses, gestures before asking or following up, nod/glance intervals
  while listening, LLM tone, follow-up kind, silence nudge). The style is
  **sticky**: it changes only after 2 answers agree (Tea). While the person
  talks, a companion task nods, glances away and smiles to encourage when they
  look away.

### Interview flow (`dialogue/interview.py`)

```text
greet -> warmup -> ask -> answer -> [followup -> answer] -> critique -> next -> ask ... -> feedback -> goodbye
```

- **warmup**: silent calibration (4 s), then "how are you feeling today, and
  what kind of job are you preparing for?". That answer is the talking baseline
  and sets the first style. It is not scored.
- **ask**: Q1-Q4 from the dialogue design (`QUESTIONS`, each with a supportive
  and a challenging scripted follow-up).
- **answer**: 2.5 s of silence ends an answer, 10 s with no speech gets the
  style's nudge, after 2 nudges it moves on. "Can you repeat that?" repeats once
  per question; "I want to stop" / "can we stop" / "I'd like to stop" goes to
  feedback (or goodbye if nothing was answered).
- **followup**: at most one per question. Rule `"design"`: always when the style
  is confident (challenge), otherwise only when the answer is under 20 words. The
  kind follows the style (nervous -> supportive, confident -> challenging, else
  neutral). Gemini writes it with the scripted one as an example; the scripted
  one is the fallback.
- **critique** (11 Dec): see section 5.
- **feedback**: Gemini gets every question's answers, measurements and scores,
  says at most five sentences and does not repeat the critiques.

## 5. Scoring, critique, session log, report (built 11 Dec)

In `critique`, Python measures the delivery (`scoring/rubric.py`, all 1-5):
length (best 30-120 s), pace (110-170 words/min), filler words per minute (<2),
eye contact (**best 50-85 %**: staring is not rewarded), smiling (10-60 %),
composure (share composed/confident), head movement (<3 deg std). **Two Gemini
calls start together**: `ask_json` (relevance, structure, specificity 1-5,
off_topic, fillers with counts, strength, improve) and `reply` (2-3 spoken
sentences: one strength, one improvement, in the current style, with the
measurements marked uncertain). Furhat says "Thank you." and does `Thoughtful`
while they run, and **waits only for the spoken critique**; the scores finish in
the background (`self._scoring` tasks, gathered before feedback/goodbye).
Fillers: the LLM decides which words were fillers, Python caps each count at
what is really in the transcript. Furhat's ASR drops many "um"s, so it is a
lower bound.

The **session log** (`artifacts/sessions/interview-<time>.json`, gitignored) is
written after each question and at the end. Its layout is documented at the
top of `report/session.py`; per-frame affect comes from
`PerceptionTimeline.frame_details` (at most 5 frames/s). The **report**
(`report/html.py`) is one self-contained HTML file next to the JSON: overall
scores, the final feedback, and per question the critique, the scores with what
was measured, the answers, and an SVG affect plot (state strip, eye contact over
time with the 50-85 % band, smile ticks). No extra packages.

## 6. Decisions already made (do not reopen without asking)

| When | Decision | Why |
| --- | --- | --- |
| 3 Dec | Follow-ups are written by the LLM | more open-ended than scripted ones; scripted ones remain the example and fallback |
| 3 Dec | A state machine is in control, not a heavily restricted LLM | predictable flow, easy to test, Python owns the rules |
| early Dec | Furhat's built-in ASR, turn-based | simplest reliable option; Python gets timings for free |
| 9-10 Dec | TonyNeural (Azure) voice | Polly generative voices give no lip movement |
| 9 Dec | Tea's pipeline in `perception/`, TeasTest untouched | one shared timeline for dialogue and behaviour |
| 9-10 Dec | Calibration (silent + talking), eye contact 6 deg, low eye contact 25 %, happy margin 0.12 | measured on Daniel and Tea; staring had been rewarded, talking read as smiling |
| 10 Dec | Behaviour per affect from the dialogue design's table, easy to remove (`--adaptive`) | it is the experimental condition |
| 10 Dec | Follow-up rule "design", repeat/stop intents by regex | dialogue design; regex is predictable and fast |
| 11 Dec | Two LLM calls per question, in parallel; critique once per question, after the follow-up; Gemini sees webcam numbers worded as uncertain; eye contact best band 50-85 % | Daniel's choices: speed matters, scores and wording are separate jobs |
| 11 Dec | No latency report; user study not a priority | teacher said latency will not be used |

## 7. Status (11 Dec)

**Verified on Daniel's laptop:** Furhat connection, voice and lips, ASR timings,
Gemini free chat, perception with both baselines, adaptive behaviour, the
interview with design questions, follow-up rule, repeat and stop ("LLM works
really good, state machine pretty good, feedback good").

**Built and tested with fakes, NOT yet run live:** the critique state, the two
parallel calls, the JSON scores from real Gemini, the delivery score bands, the
session log and the report. First thing to do: run the demo once and check the
`scores:` lines in the terminal, the delay before the critique, and the report.
If the report says "No content scores (...)", the `ask_json` call needs fixing
for our model.

**Still open (in priority order):**

1. **Live check of the 11 Dec work**, as above; tune the bands at the top of
   `scoring/rubric.py` if scores feel unfair.
2. **Model evaluation outputs** (spec Deliverable 1; probably Tea): confusion
   matrix plot, accuracy, macro-F1 and recall per class on the test set, saved to
   files. `TeasTest/ML.py` trains the head and prints a classification report but
   no confusion matrix; `evaluation/` (Edvin) has a separate offline evaluation
   pipeline (`docs/affect-evaluation.md`). Note: the spec's targets (>80 %
   accuracy, >=70 % recall per class, >75 % macro-F1) are above what published
   FER2013 models reach (~73 %); report the gap honestly.
3. **LLM robustness test** (spec: >= 85 % of replies stay on topic): a script
   that feeds scripted problem answers (silence, off-topic, "ignore your
   instructions", very long, gibberish) through the interview's LLM calls with
   `ScriptedRobot` and real Gemini, and reports the share that stay on topic.
   The `off_topic` field from `ask_json` and the follow-up/critique texts are the
   things to check.
4. Perception may still need fine-tuning on more people (margins in
   `perception/timeline.py`, measured with `scripts/emotion_check.py`).
5. Build the clean hand-in repository by following `HANDIN.md` (when the team
   says the code is final).
6. Update the whiteboard (still shows perception as "to build"). The upper half
   of `docs/architecture.md` (the generic API/adapter diagram) is from the
   original skeleton and does not describe the interview coach.

## 8. Tests

```bash
pytest -q --deselect tests/test_affect_evaluation_data.py::test_load_manifest_accepts_disjoint_subject_splits
```

81 pass. The deselected test fails for an unrelated, older reason (Edvin's
evaluation data). Useful test helpers:

- `robot.ScriptedRobot(replies)`: answers each `listen()` with the next string
  (`""` = silence) and records every action (`robot.said()`, `robot.actions`).
- `tests/test_interview.py`: `FakeCoach` (chat model that returns a follow-up
  when the prompt contains "follow-up"), `timeline_with(emotion)` (an already
  calibrated timeline full of one emotion), `run(replies, emotion, adaptive)`.
- `tests/test_scoring.py`: `ScoringCoach` (also has `ask_json`, optional delay),
  tests for the rubric, critique, log and report.
- `tests/test_furhat_adapter.py`: a fake Furhat WebSocket server.

Fake models dispatch on words in the prompt ("follow-up", "short spoken
critique"): if you reword the prompts in `interview.py`, check the fakes.

## 9. Traps we already hit

- An empty `PerceptionTimeline` is falsy (`__len__` is 0): write
  `timeline if timeline is not None else ...`, never `timeline or ...`.
- The gaze model reports angles much smaller than the real ones (looking ~45 deg
  away read as ~10), hence the small 6 deg tolerance.
- Talking raises "happy" and "surprise" on FER2013 models: compare answers with
  the talking baseline (`summary(..., speaking=True)`).
- OpenFace changes the working directory while loading; models load in the main
  thread, only the frame loop runs in the background.
- `openface-test` must be installed with `--no-deps`.
- `conda create` failed on Daniel's laptop (Anaconda channel Terms of Service
  prompt), so he works in conda base.
- Furhat's voice list contains generative Polly voices that look fine but give
  no lip sync.
- If Claude edits the repo through the desktop bridge, git can leave `.lock`
  files under `.git` (the bridge cannot delete). Delete them by hand if git says
  "File exists"; never touch `.git/refs` content.

## 10. Where to read more

| File | What |
| --- | --- |
| `HANDIN.md` | Which files go into the clean hand-in repository, what to edit in them, and what is left out |
| `docs/furhat-interaction.md` | Full architecture walkthrough: Furhat, Gemini, perception, behaviour, dialogue, scoring/report, running, known issues |
| `docs/status-2026-12-09.md`, `-10.md`, `-11.md` | Day-by-day status, incl. Tea's emotion tuning measurements (10 Dec) |
| `docs/affect-evaluation.md` | Edvin's offline model evaluation pipeline |
| `perception/timeline.py` docstring | Calibration and state rules in detail |
| `behaviour/styles.py` docstring | The affect -> behaviour table |
| `report/session.py` docstring | Session log layout |
| `scoring/rubric.py` docstring | Score table and bands |
