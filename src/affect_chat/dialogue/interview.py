"""The interview coach (board box "State machine (in control)").

Python decides what happens; the LLM only words the follow-up questions and
the feedback. Furhat adapts to how the person seems (webcam + `AdaptiveBehaviour`):

    greet -> warmup -> ask -> answer -> followup -> answer -> next -> ask ... -> feedback -> goodbye

- warmup: a few seconds of the person relaxed and looking at Furhat become the
  calibration baseline, then one easy question that is not assessed. It also
  sets Furhat's first style.
- ask: the question, with the style's gesture before asking and its pacing.
- answer: listens with long pauses allowed. Silence -> the style's nudge
  ("Take your time, there's no rush." when nervous) and listen again; after
  ``max_silences`` it moves on. While the person talks, Furhat nods, glances and
  smiles per the live state (`AdaptiveBehaviour.listening`).
- followup: one per question. The LLM writes it from the answer; the style
  decides its kind (supportive when nervous, challenging when confident) and
  the gesture before it (Smile / BrowRaise).
- feedback: the LLM gets the answers plus a short affect line per answer and
  gives spoken feedback in the current style.

Without a webcam (no ``perception``) or without ``behaviour`` it still runs, as
a composed, non-adaptive interview: handy for comparing the two in the study.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from affect_chat.behaviour import STYLES, AdaptiveBehaviour, BehaviourStyle
from affect_chat.dialogue.base import StateMachine
from affect_chat.llm import ChatModel, clean_for_speech
from affect_chat.perception.affect import AffectState
from affect_chat.perception.timeline import SMOOTHING_SECONDS, PerceptionTimeline, Summary
from affect_chat.robot.base import Heard, ListenSettings

logger = logging.getLogger(__name__)

QUESTIONS: tuple[str, ...] = (
    "Tell me a little about yourself.",
    "Why are you interested in this role?",
    "Tell me about a time you faced a difficult problem. How did you handle it?",
    "What is one weakness you are working on?",
)

WARMUP_QUESTION = "Before we begin, how are you feeling today?"

INTERVIEW_PROMPT = (
    "You are Furhat, a friendly social robot acting as a job interview coach. "
    "Everything you write is read aloud by a text-to-speech voice: use short, natural "
    "spoken sentences, never lists, markdown, emojis or links. Answer in English. "
    "A message may start with a line in square brackets saying how to word your reply: "
    "follow it, but never mention or quote it. Notes about the candidate's affect come "
    "from an uncertain webcam model: never state them as facts or diagnose the person."
)

FOLLOWUP_KINDS = {
    "supportive": "Make it supportive and easy to answer: invite them to add one concrete detail.",
    "neutral": "Make it a neutral, open question about their answer.",
    "challenging": "Make it challenging: probe a weak spot, a result or a trade-off in their answer.",
}


@dataclass
class Answer:
    question: str
    text: str
    followup: bool  # True for the answer to a follow-up question
    start: float
    end: float
    perception: Summary | None
    style: str  # the interview state Furhat used when it asked

    def affect_line(self) -> str:
        if self.perception is None:
            return "no face seen"
        p = self.perception
        return f"seemed {p.state}, eye contact {p.eye_contact_ratio:.0%}"


@dataclass
class InterviewSettings:
    questions: tuple[str, ...] = QUESTIONS
    followups: bool = True
    max_silences: int = 2  # nudges per question before moving on
    calibration_seconds: float = 4.0
    answer_listen: ListenSettings = field(
        default_factory=lambda: ListenSettings(no_speech_timeout=10.0, end_speech_timeout=2.5, max_seconds=180.0)
    )


class Interview(StateMachine):
    start = "greet"

    def __init__(
        self,
        model: ChatModel,
        perception: PerceptionTimeline | None = None,
        behaviour: AdaptiveBehaviour | None = None,
        settings: InterviewSettings | None = None,
        echo: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.perception = perception
        self.behaviour = behaviour
        self.settings = settings or InterviewSettings()
        self.echo = echo
        self.index = 0  # current question
        self.asked_followup = False
        self.current_question = ""
        self.silences = 0
        self.answers: list[Answer] = []
        self.transcript: list[tuple[str, str]] = []  # ("furhat" | "user", text)

    # ----------------------------------------------------------------- helpers

    def _style(self) -> BehaviourStyle:
        if self.behaviour is None:
            return STYLES[AffectState.COMPOSED]
        return STYLES[self.behaviour.state or AffectState.COMPOSED]

    async def _say(self, text: str, style: BehaviourStyle | None = None) -> None:
        self.transcript.append(("furhat", text))
        if self.echo:
            print(f"FURHAT: {text}")
        if self.behaviour is not None and style is not None:
            await self.behaviour.speak(text, style)
        else:
            await self.robot.say(text)

    async def _gesture(self, name: str | None) -> None:
        if name and self.behaviour is not None:
            await self.robot.gesture(name)

    async def _listen(self, settings: ListenSettings) -> Heard:
        if self.behaviour is not None:
            async with self.behaviour.listening() as on_partial:
                return await self.robot.listen(settings, on_partial)
        return await self.robot.listen(settings)

    def _summary(self, heard: Heard) -> Summary | None:
        """What the webcam saw while the person said this (at least the last 2 s)."""
        if self.perception is None:
            return None
        start = heard.speech_started_at or heard.listen_started_at
        end = heard.speech_ended_at or start
        return self.perception.summary(min(start, end - SMOOTHING_SECONDS), end)

    def _adapt(self, summary: Summary | None) -> BehaviourStyle:
        """Feed one answer into the sticky style and print what Furhat will do."""
        if self.behaviour is None:
            return self._style()
        style = self.behaviour.update(summary)
        print(f"        seemed: {summary.describe() if summary else 'no face seen'}")
        print(f"        style:  {style.describe()}")
        return style

    async def _llm(self, prompt: str, style: BehaviourStyle, fallback: str) -> str:
        try:
            text = clean_for_speech(await self.model.reply(prompt, style=style.llm_instruction()))
        except Exception as error:  # noqa: BLE001 - the interview goes on without the LLM
            logger.warning("LLM failed: %s", error)
            text = ""
        return text or fallback

    # ------------------------------------------------------------------ states

    async def greet(self) -> str:
        await self.robot.look_at_user()
        await self._gesture("Smile")
        await self._say("Hi, I'm Furhat, your interview coach. I'll ask you a few questions, "
                        "just like in a real interview.")
        return "warmup"

    async def warmup(self) -> str:
        if self.perception is not None and self.perception.calibration is None:
            await self._say("First, please relax and look at my face for a few seconds.")
            start = time.time()
            await asyncio.sleep(self.settings.calibration_seconds)
            calibration = self.perception.calibrate(start, time.time())
            if calibration is None:
                print("        calibration: too few face frames, using uncalibrated rules")
            else:
                print(f"        calibration: {calibration.describe()}")
                if warning := self.perception.jitter_warning():
                    print(f"        note: {warning}")
            await self._say("Thank you.")
        await self._say(WARMUP_QUESTION)
        heard = await self._listen(ListenSettings(no_speech_timeout=8.0))
        if not heard.is_silence:
            self.transcript.append(("user", heard.text))
            if self.echo:
                print(f"YOU:    {heard.text}")
            self._adapt(self._summary(heard))
        style = self._style()
        await self._say("Good. Let's start." if style.state is not AffectState.NERVOUS
                        else "That's completely normal. We'll take it step by step.", style)
        return "ask"

    async def ask(self) -> str:
        self.current_question = self.settings.questions[self.index]
        self.asked_followup = False
        self.silences = 0
        style = self._style()
        await self.robot.look_at_user()
        await self._gesture(style.gesture_before_ask)
        await self._say(self.current_question, style)
        return "answer"

    async def answer(self) -> str:
        heard = await self._listen(self.settings.answer_listen)
        if heard.is_silence:
            self.silences += 1
            if self.silences > self.settings.max_silences:
                await self._say("That's fine, let's move on.", self._style())
                return "next"
            await self._say(self._style().nudge, self._style())
            return "answer"
        self.silences = 0
        self.transcript.append(("user", heard.text))
        if self.echo:
            print(f"YOU:    {heard.text}   ({heard.duration or 0:.1f} s)")
        summary = self._summary(heard)
        asked_with = self._style().state
        self._adapt(summary)
        start = heard.speech_started_at or heard.listen_started_at
        self.answers.append(Answer(self.current_question, heard.text, self.asked_followup, start,
                                   heard.speech_ended_at or start, summary, str(asked_with)))
        if self.settings.followups and not self.asked_followup:
            return "followup"
        return "next"

    async def followup(self) -> str:
        self.asked_followup = True
        style = self._style()
        await self._gesture(style.gesture_before_followup)
        last = self.answers[-1]
        prompt = (f'Interview question: "{last.question}"\n'
                  f'Candidate\'s answer: "{last.text}"\n'
                  f"Ask exactly one short follow-up question about this answer. "
                  f"{FOLLOWUP_KINDS[style.followup_style]} Reply with the question only.")
        question = await self._llm(prompt, style, "Could you tell me a bit more about that?")
        self.current_question = question
        self.silences = 0
        await self._say(question, style)
        return "answer"

    async def next(self) -> str:
        self.index += 1
        if self.index >= len(self.settings.questions):
            return "feedback"
        style = self._style()
        await self._say("Thank you." if style.state is not AffectState.NERVOUS else "Thank you, that was good.",
                        style)
        return "ask"

    async def feedback(self) -> str:
        style = self._style()
        if not self.answers:
            await self._say("We didn't get to any answers this time, and that's okay.", style)
            return "goodbye"
        lines = "\n".join(f'- Q: "{a.question}" A: "{a.text}" ({a.affect_line()})' for a in self.answers)
        prompt = ("The interview is over. Here are the candidate's answers, each with an uncertain "
                  f"webcam estimate of how they came across:\n{lines}\n"
                  "Give spoken feedback in at most five sentences: one strength, one or two concrete "
                  "things to improve in the content, and, if it fits, one gentle note on how they came "
                  "across (for example eye contact). End on an encouraging note.")
        await self._say("That was the last question. Here is some feedback.", style)
        await self._say(await self._llm(prompt, style, "Thank you, you gave clear answers. "
                                                       "Keep practising with concrete examples."), style)
        return "goodbye"

    async def goodbye(self) -> str:
        await self._gesture("Smile")
        await self._say("Thank you for practising with me. Good luck with your interview!")
        return "done"
