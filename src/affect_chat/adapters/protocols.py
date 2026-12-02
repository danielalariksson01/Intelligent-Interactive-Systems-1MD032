"""Provider-neutral contracts for speech, vision, and LLM adapters."""

from collections.abc import Sequence
from typing import Protocol

from affect_chat.api.schemas import AffectEstimate


class SpeechTranscriber(Protocol):
    async def transcribe(self, audio: bytes) -> str:
        """Convert one audio payload into text."""
        ...


class AffectRecognizer(Protocol):
    async def estimate(self, frames: Sequence[bytes]) -> AffectEstimate:
        """Estimate affect from sampled image-frame payloads."""
        ...


class LLMClient(Protocol):
    async def generate(self, *, system_prompt: str, user_context: str) -> str:
        """Generate a response from the system and user context."""
        ...
