"""Typed request and response contracts for the chat API."""

from pydantic import BaseModel, Field


class AffectEstimate(BaseModel):
    """An uncertain affect estimate produced by the vision pipeline."""

    label: str = Field(description="Model label, such as 'neutral' or 'happy'.")
    confidence: float = Field(ge=0.0, le=1.0)
    valence: float | None = Field(default=None, ge=-1.0, le=1.0)
    arousal: float | None = Field(default=None, ge=0.0, le=1.0)


class ChatRequest(BaseModel):
    """Chat input after speech and video preprocessing."""

    session_id: str | None = None
    transcript: str = Field(min_length=1)
    affect: AffectEstimate | None = None


class ChatResponse(BaseModel):
    """Generated assistant response."""

    session_id: str | None = None
    reply: str
