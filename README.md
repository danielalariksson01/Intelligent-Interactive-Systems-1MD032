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

### Development notes

- Keep raw audio/video and personally identifying data out of version control.
- Document consent, retention, and evaluation practices before collecting data.
- Treat affect estimates as uncertain signals, not facts about a user's mental
	state; avoid using them for high-stakes decisions.
