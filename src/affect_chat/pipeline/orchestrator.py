"""Coordinate speech, affect recognition, prompt construction, and response."""

import asyncio
from collections.abc import Sequence

from affect_chat.adapters.protocols import AffectRecognizer, LLMClient, SpeechTranscriber
from affect_chat.api.schemas import AffectEstimate
from affect_chat.pipeline.prompts import format_user_context


class ChatOrchestrator:
    """Run the multimodal pipeline with injected model adapters."""

    def __init__(
        self,
        *,
        speech: SpeechTranscriber,
        affect: AffectRecognizer,
        llm: LLMClient,
    ) -> None:
        self._speech = speech
        self._affect = affect
        self._llm = llm

    async def respond(
        self,
        *,
        audio: bytes,
        frames: Sequence[bytes],
        system_prompt: str,
    ) -> tuple[str, AffectEstimate]:
        """Transcribe speech, estimate affect, and request an LLM response."""
        transcript, affect_estimate = await asyncio.gather(
            self._speech.transcribe(audio),
            self._affect.estimate(frames),
        )
        user_context = format_user_context(transcript, affect_estimate)
        reply = await self._llm.generate(
            system_prompt=system_prompt,
            user_context=user_context,
        )
        return reply, affect_estimate
