"""FastAPI application entry point."""

from fastapi import FastAPI

app = FastAPI(
    title="Affect-aware Multimodal Chatbot",
    description="Starter API for a speech- and webcam-informed chatbot.",
    version="0.1.0",
)


@app.get("/health", tags=["operations"])
async def health_check() -> dict[str, str]:
    """Report that the API process is responsive."""
    return {"status": "ok"}
