# HANDIN.md: files for the hand-in repository

How to build the clean repository that is handed in. It contains only what the
interview coach needs to work. Earlier iterations (free chat, the original API
skeleton, Tea's first scripts), AI guidelines, status notes and other extras are
left out.

Checked 11 Dec 2026: a copy with exactly the files in sections 1-2 and the
edits in section 2 passes all its tests (66) with no missing imports.

**How to use this file:** create the new repo, copy the files in sections 1 and
2 (same paths), make the edits listed in section 2, decide on section 3, then
run the checks in section 6. Do not copy anything else. This file itself is not
handed in.

## 1. Copy as they are

```text
.env.example                         # template for the keys (.env itself is NEVER copied)
.gitignore

src/affect_chat/__init__.py

src/affect_chat/robot/__init__.py    # Furhat Realtime API adapter
src/affect_chat/robot/base.py
src/affect_chat/robot/fakes.py       # ConsoleRobot (typing instead of talking), ScriptedRobot (tests)
src/affect_chat/robot/furhat.py

src/affect_chat/llm/__init__.py      # Gemini
src/affect_chat/llm/gemini.py

src/affect_chat/perception/__init__.py   # webcam: face, emotion, gaze, head pose, timeline
src/affect_chat/perception/affect.py
src/affect_chat/perception/cues.py
src/affect_chat/perception/emotion.py
src/affect_chat/perception/faces.py
src/affect_chat/perception/runner.py
src/affect_chat/perception/timeline.py
src/affect_chat/perception/weights.py

src/affect_chat/behaviour/__init__.py    # behaviour per affect state
src/affect_chat/behaviour/adaptive.py
src/affect_chat/behaviour/styles.py

src/affect_chat/dialogue/base.py         # state machine base class
src/affect_chat/dialogue/intents.py      # "repeat" / "stop"
src/affect_chat/dialogue/interview.py    # the interview state machine

src/affect_chat/scoring/__init__.py      # scores after each question
src/affect_chat/scoring/content.py
src/affect_chat/scoring/rubric.py

src/affect_chat/report/__init__.py       # session log (JSON) and HTML report
src/affect_chat/report/html.py
src/affect_chat/report/session.py

scripts/run_interview.py     # the application
scripts/make_report.py       # rebuild a report from a session log
scripts/furhat_probe.py      # check the Furhat connection, voices, faces, gestures
scripts/run_perception.py    # webcam pipeline on its own, with a preview window
scripts/emotion_check.py     # measures the calibration margins per person

tests/test_furhat_adapter.py
tests/test_interview.py
tests/test_scoring.py
```

## 2. Copy, then edit

| File | Edit |
| --- | --- |
| `src/affect_chat/dialogue/__init__.py` | Remove `from affect_chat.dialogue.free_chat import FreeChat` and `"FreeChat"` from `__all__`; reword the docstring without FreeChat. |
| `tests/test_dialogue.py` | Remove `test_free_chat_turns_and_goodbye`, `test_free_chat_ends_after_repeated_silence`, `test_free_chat_survives_llm_failure` and `FreeChat` from the import. |
| `tests/test_perception.py` | Remove `test_free_chat_records_affect_per_utterance`, `test_free_chat_without_a_face`, `test_free_chat_calibrates_first`, then the imports that become unused (`asyncio`, `run_dialogue`, `ScriptedRobot`; check with `ruff check --select F tests`). |
| `tests/test_behaviour.py` | Remove the "in the chat" section: `chat_with`, `test_nervous_person_gets_smile_short_sentences_and_warm_tone`, `test_confident_person_gets_one_utterance_and_direct_tone`, `test_chat_without_behaviour_is_unchanged`, the model classes only they use, and the `FreeChat, run_dialogue` import. The interview tests cover the same behaviour. |
| `pyproject.toml` | `description` -> "Multimodal job-interview coach with Furhat, webcam affect perception and Gemini". `dependencies = []` (fastapi, uvicorn and pydantic-settings belonged to the API skeleton). In `dev`, remove `httpx`. Remove the `affect-eval` extra unless section 3B is included. Keep the `furhat`, `llm` and `perception` extras. |
| `README.md` | Rewrite from scratch (the current one describes the API skeleton, Docker and the evaluation pipeline). It should say: what the system does, the architecture (webcam perception -> timeline -> interview state machine -> Furhat, Gemini for wording, scoring, session log and report), install (`pip install -e ".[furhat,llm,perception,dev]"`, then `pip install --no-deps openface-test`), the `.env` keys, Virtual Furhat setup (Realtime API on, mic and speakers in http://localhost:8080), how to run (`run_interview.py --webcam --adaptive --face "adult - default"`, `--robot console`, `make_report.py`), the tests, and the known limits (webcam estimates are uncertain; FER2013 model; thresholds tuned on two people). |
| `docs/architecture.md` | Create it from the current `docs/furhat-interaction.md`, dropping the free chat, `chat_with_furhat.py`, dates, "built"/"placeholder" status columns and the known-issues history. Keep: project structure, Furhat communication, speech detection, Gemini, perception and calibration, behaviour per affect, the interview flow, scoring, session log and report, running. |
| All copied files | Remove traces of earlier iterations from docstrings and comments (section 4). Code stays as it is. |

## 3. Decide as a team

**A. Training the emotion model: include (recommended).** `TeasTest/ML.py`
trains the emotion head that the system uses (FER2013 -> DINOv3 patch features
-> head) and prints accuracy, macro-F1 and a classification report on the test
split. It is the only place that shows how the deployed model was made and
evaluated (spec Deliverable 1). Copy it as `training/train_emotion_head.py`,
point `CSV_FILE`, `PATCH_FILE` and `MODEL_FILE` at a gitignored `data/` folder,
add a short note on where to get `fer2013.csv`, and add `pandas`, `scikit-learn`
and `Pillow` to a `training` extra in `pyproject.toml`. Add the confusion matrix
plot if it gets done before the hand-in. The other files in `TeasTest/` are
replaced by `perception/` and are not copied.

**B. Edvin's model comparison: leave out unless the report uses it.**
`src/affect_chat/evaluation/` (+ `tests/test_affect_evaluation_data.py`,
`docs/affect-evaluation.md`, `data/.gitkeep`, the `affect-eval` extra) compares
a DINOv3 linear probe with two FER2013 ViTs. The system does not use it. Its
test already fails. If the report cites its results, copy it all and fix that
test.

## 4. Traces to remove inside the copied files

Find them with:

```bash
grep -rniE "board|teastest|[0-9]+ dec\b|\btea'?s?\b|daniel|study|step [0-9]|free ?chat|was 0\.4|was too strict" src scripts tests
```

Rewrite each hit as a plain description of what the code does now:

- "Board box: ..." / "pipeline board" (our planning whiteboard) -> drop, or
  name the component plainly.
- "from TeasTest/....py", "Tea's ..." -> describe the method instead (e.g.
  "the 2 s sliding window"). Tea's work stays credited through git history and
  the report.
- Dates and history: "(10 Dec)", "was 0.4", "4 was too strict", "the behaviour
  before 10 Dec", "Step 1 (11 Dec)", "first test gave ..." -> keep only the
  current value and why it is that value (e.g. "measured with
  scripts/emotion_check.py: neutral talking +8 points, a smile +27 or more").
- "user study" / "the study" -> "to compare adaptive and non-adaptive Furhat".
- FreeChat mentions in `behaviour/__init__.py` and `dialogue/base.py`.

**Do not change:** the Hugging Face repo IDs in `perception/weights.py` and
`perception/emotion.py` (`TeaEdelborg/emotion-head`, `nutPace/openface_weights`,
`facebook/dinov3-...`). The models are downloaded from there.

## 5. Left out (and why)

| Path | Why |
| --- | --- |
| `AGENTS.md`, `CLAUDE.md`, `HANDIN.md` | AI guidelines and this checklist |
| `docs/status-2026-12-*.md` | day-by-day status notes |
| `docs/furhat-interaction.md` | replaced by the cleaned `docs/architecture.md` |
| current `docs/architecture.md` | describes the original API skeleton |
| `src/affect_chat/dialogue/free_chat.py`, `scripts/chat_with_furhat.py` | free chat with Furhat: the step before the interview |
| `src/affect_chat/api/`, `adapters/`, `pipeline/`, `main.py` | original HTTP API skeleton, not used by the coach |
| `tests/test_health.py`, `tests/test_prompt_context.py` | test that skeleton |
| `Dockerfile`, `compose.yaml`, `.dockerignore` | run the API skeleton; the coach needs a webcam, a microphone and the Virtual Furhat on the host |
| `configs/` (`system_prompt.md`, `requirements.txt`) | skeleton prompt (the coach's prompts are in the code) and the course's lab environment; `pyproject.toml` is the install source |
| `notebooks/`, `scripts/.gitkeep`, `artifacts/.gitkeep`, `data/.gitkeep` | empty placeholders (the code creates `artifacts/` itself) |
| `TeasTest/` except `ML.py` | the first webcam scripts, now `perception/` |
| `src/affect_chat/evaluation/` and the rest of 3B | unless the team includes it |

**Never copy:** `.env` (keys), `weights/` (downloaded automatically),
`artifacts/` (session logs, reports, CSVs with webcam data of team members),
`.git/`, `*.egg-info/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`.

## 6. Checks in the new repo

```bash
pip install -e ".[furhat,llm,perception,dev]"
pip install --no-deps openface-test
pytest -q                                  # all pass (66 without section 3)
ruff check --select F src scripts tests    # no unused or missing imports
grep -rniE "free ?chat|teastest|board box|[0-9]+ dec\b" src scripts tests README.md docs   # nothing
python scripts/run_interview.py --robot console                       # runs without Furhat or webcam
python scripts/run_interview.py --webcam --adaptive --face "adult - default"   # the full demo
```
