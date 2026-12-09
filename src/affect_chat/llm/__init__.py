"""LLM side of the pipeline (board box: "LLM coach (Gemini)").

Anything with ``async reply(user_text) -> str`` can be used as a chat model,
so tests and offline runs can swap Gemini for a fake.
"""

from typing import Protocol

from affect_chat.llm.gemini import GeminiChat, clean_for_speech


class ChatModel(Protocol):
    async def reply(self, user_text: str) -> str: ...


__all__ = ["ChatModel", "GeminiChat", "clean_for_speech"]
