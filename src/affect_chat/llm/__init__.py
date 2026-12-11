"""LLM side of the pipeline (board box: "LLM coach (Gemini)").

Anything with ``async reply(user_text, style=None) -> str`` can be used as a chat model,
so tests and offline runs can swap Gemini for a fake.

Optional: ``async ask_json(prompt, system_prompt) -> str``, a one-off request
outside the chat history that returns JSON. The interview uses it for the
per-question content scores and skips those scores when a model lacks it.
"""

from typing import Protocol

from affect_chat.llm.gemini import GeminiChat, clean_for_speech


class ChatModel(Protocol):
    async def reply(self, user_text: str, style: str | None = None) -> str:
        """``style``: optional instruction for how to word this one reply."""
        ...


__all__ = ["ChatModel", "GeminiChat", "clean_for_speech"]
