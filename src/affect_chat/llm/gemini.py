"""Gemini chat for Furhat (pipeline board box: "LLM coach (Gemini)").

The API key is read from the repo's .env file (never commit it):

    LLM_API_KEY=your-key-from-aistudio.google.com
    LLM_MODEL=gemini-3.6-flash        # optional

GEMINI_API_KEY / GEMINI_MODEL are accepted too.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.6-flash"

GENERAL_ASSISTANT_PROMPT = (
    "You are Furhat, a friendly social robot having a spoken conversation with a "
    "person. Everything you write is read aloud by a text-to-speech voice, so answer "
    "in one to three short, natural spoken sentences. Never use lists, headings, "
    "markdown, emojis, code or links. If you did not understand, ask the person to "
    "repeat. Answer in English. A message may start with a line in square brackets "
    "saying how to word your reply: follow it, but never mention or quote it."
)


def load_env(path: str | Path = ".env") -> None:
    """Load KEY=value lines from .env into the environment (existing values win)."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    load_dotenv(path, override=False)


def clean_for_speech(text: str) -> str:
    """Strip markdown and other things a voice should not read out."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^\s*(#+|[-*•]|\d+[.)])\s+", "", text, flags=re.MULTILINE)  # headings, bullets
    text = re.sub(r"[*_`#>|~]", "", text)
    return re.sub(r"\s+", " ", text).strip()


class GeminiChat:
    """A Gemini conversation that remembers what was said earlier in the chat."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        system_prompt: str = GENERAL_ASSISTANT_PROMPT,
        timeout: float = 20.0,
        thinking_level: str | None = "low",  # lower = faster replies
    ) -> None:
        if not api_key:
            raise RuntimeError(
                "No Gemini API key. Put LLM_API_KEY=<your key> in the .env file in the repo "
                "folder (get a key at aistudio.google.com)."
            )
        from google import genai

        self._genai = genai
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.system_prompt = system_prompt
        self.timeout = timeout
        self.thinking_level = thinking_level
        self._chat = self._new_chat()

    @classmethod
    def from_env(cls, env_file: str | Path = ".env", **kwargs) -> GeminiChat:
        load_env(env_file)
        api_key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
        model = os.getenv("LLM_MODEL") or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        return cls(api_key=api_key, model=kwargs.pop("model", None) or model, **kwargs)

    def _config(self, system_prompt: str | None = None, **extra):
        from google.genai import types

        config = {"system_instruction": system_prompt or self.system_prompt, **extra}
        if self.thinking_level:
            try:
                config["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level.upper())
            except Exception:  # noqa: BLE001 - older google-genai has no thinking_level
                logger.warning("This google-genai version has no thinking_level; running without it "
                               "(pip install -U google-genai for faster replies)")
                self.thinking_level = None
        return types.GenerateContentConfig(**config)

    def _new_chat(self):
        return self.client.aio.chats.create(model=self.model, config=self._config())

    def reset(self) -> None:
        """Forget the conversation so far."""
        self._chat = self._new_chat()

    async def reply(self, user_text: str, style: str | None = None) -> str:
        """Send what the user said and return Gemini's answer, cleaned for speech.
        ``style`` (adaptive behaviour) is prefixed as a bracketed instruction."""
        from google.genai import errors

        if style:
            user_text = f"[How to word your reply: {style}]\n{user_text}"

        try:
            response = await asyncio.wait_for(self._chat.send_message(user_text), self.timeout)
        except errors.ClientError as error:
            if self.thinking_level and "think" in str(error).lower():
                # This model does not accept a thinking level: retry once without it.
                logger.warning("Model %s rejected thinking_level; retrying without it", self.model)
                self.thinking_level = None
                history = self._chat.get_history()
                self._chat = self.client.aio.chats.create(
                    model=self.model, config=self._config(), history=history
                )
                response = await asyncio.wait_for(self._chat.send_message(user_text), self.timeout)
            else:
                raise
        return clean_for_speech(response.text or "")

    async def ask_json(self, prompt: str, system_prompt: str) -> str:
        """A one-off request outside the chat history that should return JSON (used
        for the per-question content scores). Returns the raw text."""
        from google.genai import errors

        async def send():
            config = self._config(system_prompt, response_mime_type="application/json")
            return await asyncio.wait_for(
                self.client.aio.models.generate_content(model=self.model, contents=prompt, config=config),
                self.timeout,
            )

        try:
            response = await send()
        except errors.ClientError as error:
            if not (self.thinking_level and "think" in str(error).lower()):
                raise
            self.thinking_level = None
            response = await send()
        return response.text or ""
