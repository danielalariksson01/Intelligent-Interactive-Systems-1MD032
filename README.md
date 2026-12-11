# Intelligent-Interactive-Systems-1MD032
Course at Uppsala university

## Applied ML: affect-aware multimodal chatbot

Starter structure for a chatbot that combines speech transcription, webcam-based
affect estimates, and a system prompt to produce an LLM response. The repository
separates model/provider integrations from the application pipeline so each can
be developed and tested independently.

### Data flow

1. Capture user speech and webcam frames.
2. Transcribe speech and estimate affect from selected video frames.
3. Combine the transcript, affect estimate, and system prompt into a request
	 context.
4. Send the context to an LLM and return its response.

### Project layout

```text
.
├── configs/                 # Prompt and experiment configuration
├── data/                    # Local datasets (not committed)
├── docs/                    # Architecture and project notes
├── notebooks/               # Exploration and experiments
├── scripts/                 # Data preparation and evaluation entry points
├── src/affect_chat/
│   ├── adapters/             # Speech, vision, and LLM integrations
│   ├── api/                  # HTTP application and request/response schemas
│   ├── evaluation/           # Offline affect-model evaluation
│   └── pipeline/             # Prompt assembly and modality orchestration
├── tests/
└── artifacts/               # Model outputs/checkpoints (not committed)
```

The model adapters and multimodal orchestration are intentionally interfaces and
extension points; no external model provider or affect-recognition model is
selected yet.

### Getting started

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'
cp .env.example .env
uvicorn affect_chat.main:app --reload
```

The starter API exposes `GET /health`. Run the initial test suite with
`pytest`.

### Run with Docker

Install Docker Desktop (macOS/Windows) or Docker Engine (Linux), then build and
start the app from the repository root:

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`; check `http://localhost:8000/health`
for its health status. Stop the container with `Ctrl+C`, or run
`docker compose down` in another terminal. To share the built image rather than
the source, tag it for your registry, push it, and have others pull that tag.

Docker packages the Python runtime and installed libraries with the application,
so users do not need to install those libraries on their host OS. For consistent
rebuilds over time, pin dependencies with a committed lockfile and pin the base
image by digest; the current version ranges and `python:3.11-slim` tag are
convenient starter defaults, not a fully reproducible build.

The current container runs the starter API only. The future microphone/webcam
capture should normally happen in a client app/browser and send processed inputs
to the API. Direct access to a host camera, microphone, or GPU from inside a
container needs additional platform-specific device/runtime configuration.

### Chat with Furhat

Start the Virtual Furhat from the Furhat Launcher, turn on the Realtime API and
choose your microphone and speakers in its web interface (http://localhost:8080).
Put your Gemini key in `.env` (`LLM_API_KEY=...`), then:

```bash
python -m pip install -e ".[furhat,llm,dev]"
python scripts/furhat_probe.py                      # check connection, voices, gestures
python scripts/chat_with_furhat.py                  # talk to Furhat, Gemini answers
python scripts/chat_with_furhat.py --robot console  # no Furhat: type instead
```

See [docs/furhat-interaction.md](docs/furhat-interaction.md) for how the code is organised.

### Practise an interview

```bash
python scripts/run_interview.py --webcam --adaptive --face "adult - default"
python scripts/run_interview.py --robot console     # no Furhat, no webcam: type answers
python scripts/make_report.py                       # rebuild/open the newest report
```

Furhat asks the four design questions, follows up when it fits, gives a short
critique after each question and sums up at the end. Each session is saved to
`artifacts/sessions/` as JSON plus an HTML report with scores and affect plots.

### Webcam perception (Tea's pipeline)

One-time setup: accept the terms of the gated DINOv3 model at
https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m and put a
Hugging Face token in `.env` (`HF_TOKEN=...`). Then:

```bash
python -m pip install -e ".[perception]"
python -m pip install --no-deps openface-test   # OpenFace; --no-deps skips its outdated pins
python scripts/run_perception.py                 # webcam window; downloads weights the first time
python scripts/chat_with_furhat.py --webcam      # chat, printing how you seemed per utterance
python scripts/chat_with_furhat.py --webcam --adaptive  # Furhat adapts to how you seem
```

### Evaluate facial-affect models

The offline evaluation pipeline compares a frozen DINOv3 linear probe with
pretrained FER-7 classifiers. Install the optional dependencies with
`python -m pip install -e '.[affect-eval,dev]'`, prepare a labeled face-image
manifest, then follow [docs/affect-evaluation.md](docs/affect-evaluation.md) for
the data format, model access requirements, command, and interpretation notes.

### Development notes

- Keep raw audio/video and personally identifying data out of version control.
- Document consent, retention, and evaluation practices before collecting data.
- Treat affect estimates as uncertain signals, not facts about a user's mental
	state; avoid using them for high-stakes decisions.
