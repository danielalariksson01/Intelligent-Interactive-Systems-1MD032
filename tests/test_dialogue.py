import asyncio

import pytest

from affect_chat.dialogue import FreeChat, StateMachine, run_dialogue
from affect_chat.llm import clean_for_speech
from affect_chat.robot import ScriptedRobot


class FakeModel:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.received: list[str] = []

    async def reply(self, user_text: str) -> str:
        self.received.append(user_text)
        if self.fail:
            raise RuntimeError("API down")
        return f"You said {user_text}."


def run(dialogue, robot) -> None:
    asyncio.run(run_dialogue(dialogue, robot))


def test_free_chat_turns_and_goodbye() -> None:
    model = FakeModel()
    robot = ScriptedRobot(["hello robot", "tell me a joke", "goodbye"])
    chat = FreeChat(model, echo=False)
    run(chat, robot)
    assert model.received == ["hello robot", "tell me a joke"]
    assert "You said tell me a joke." in robot.said()
    assert chat.trace == ["greet", "listen", "respond", "listen", "respond", "listen", "goodbye"]
    assert robot.actions[0] == ("connect", "") and robot.actions[-1] == ("disconnect", "")


def test_free_chat_ends_after_repeated_silence() -> None:
    robot = ScriptedRobot(["", "", ""])
    chat = FreeChat(FakeModel(), echo=False, max_silences=3)
    run(chat, robot)
    assert any("still there" in s for s in robot.said())
    assert chat.trace[-1] == "goodbye"


def test_free_chat_survives_llm_failure() -> None:
    robot = ScriptedRobot(["hello", "bye bye"])
    run(FreeChat(FakeModel(fail=True), echo=False), robot)
    assert any("lost my train of thought" in s for s in robot.said())


class TwoStates(StateMachine):
    start = "ask"

    async def ask(self) -> str:
        await self.robot.say("Ready?")
        heard = await self.robot.listen()
        return "ask" if heard.is_silence else "thanks"

    async def thanks(self) -> str:
        await self.robot.say("Thanks!")
        return "done"


def test_state_machine_base() -> None:
    machine = TwoStates()
    robot = ScriptedRobot(["", "yes"])
    run(machine, robot)
    assert machine.trace == ["ask", "ask", "thanks"]
    assert robot.said() == ["Ready?", "Ready?", "Thanks!"]


def test_state_machine_reports_missing_state() -> None:
    class Broken(StateMachine):
        start = "nowhere"

    with pytest.raises(ValueError, match="nowhere"):
        run(Broken(), ScriptedRobot([]))


def test_clean_for_speech() -> None:
    text = "## Tips\n- **Be** concise\n- See [docs](https://x.y)\n```code```"
    assert clean_for_speech(text) == "Tips Be concise See docs"


def test_missing_api_key_gives_clear_error(tmp_path, monkeypatch) -> None:
    pytest.importorskip("google.genai")
    from affect_chat.llm import GeminiChat

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        GeminiChat.from_env(tmp_path / ".env")


def test_gemini_gets_the_style_as_a_bracketed_line() -> None:
    pytest.importorskip("google.genai")
    from types import SimpleNamespace

    from affect_chat.llm import GeminiChat

    sent: list[str] = []

    class FakeChat:
        async def send_message(self, text: str):
            sent.append(text)
            return SimpleNamespace(text="**Sure.**")

    chat = GeminiChat(api_key="test-key")
    chat._chat = FakeChat()
    assert asyncio.run(chat.reply("hello", style="Be warm.")) == "Sure."
    assert asyncio.run(chat.reply("again")) == "Sure."
    assert sent == ["[How to word your reply: Be warm.]\nhello", "again"]
    assert "never mention" in chat.system_prompt
