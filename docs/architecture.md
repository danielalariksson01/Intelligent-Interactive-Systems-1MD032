# Architecture

```text
Microphone audio ──> speech adapter ──> transcript ─┐
                                                    ├─> context/prompt builder ─> LLM adapter ─> reply
Webcam frames ────> affect adapter ──> estimate ───┘
                          System prompt ─────────────┘
```

## Interview coach (current design)

The code follows the "Interview coach pipeline" board: `robot/` (Furhat
connection and listening), `llm/` (Gemini), `dialogue/` (state machines that
drive the robot), and `perception/` and `report/` (not built yet). See
[furhat-interaction.md](furhat-interaction.md) for what each part does and how
a state machine plugs in.

## Component boundaries

- **API**: accepts prepared chat input and returns a reply. Media capture and
  transport are a future API/client concern.
- **Speech adapter**: converts an audio chunk into a transcript; choose a
  streaming or batch ASR backend based on latency and deployment requirements.
- **Vision adapter**: samples webcam frames and returns a calibrated affect
  estimate. Keep confidence and provenance alongside any labels.
- **Pipeline**: validates inputs, combines modalities with the system prompt,
  invokes the LLM, and handles timeouts/failures.
- **LLM adapter**: isolates provider-specific request/response formats.

## Initial implementation sequence

1. Define adapter protocols and unit tests using deterministic fakes.
2. Add local audio/video ingestion and explicit consent/session lifecycle.
3. Evaluate ASR and affect models on representative data before selecting them.
4. Add an LLM provider adapter, configuration, and error handling.
5. Measure latency, quality, and modality failure behavior end to end.

Raw media should be processed ephemerally by default. Persist only what is
necessary, with clear consent, access controls, retention limits, and documented
evaluation procedures.
