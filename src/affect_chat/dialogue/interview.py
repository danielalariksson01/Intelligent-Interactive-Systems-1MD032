"""The interview coach (board box "State machine (in control)").

Python decides what happens; the LLM only words the follow-up questions and
the feedback. Furhat adapts to how the person seems (webcam + `AdaptiveBehaviour`):

    greet -> warmup -> ask -> answer -> followup -> answer -> critique -> next -> ask ... -> feedback -> goodbye

- warmup: a few seconds of the person relaxed and looking at Furhat become the
  calibration baseline, then one easy question that is not assessed. It also
  sets Furhat's first style.
- ask: the question, with the style's gesture before asking and its pacing.
- answer: listens with long pauses allowed. Silence -> the style's nudge
  ("Take your time, there's no rush." when nervous) and listen again; after
  ``max_silences`` it moves on. While the person talks, Furhat nods, glances and
  smiles per the live state (`AdaptiveBehaviour.listening`).
- followup: at most one per question (dialogue design rule): always when the
  person seems confident (a challenge), otherwise only after a short answer
  (under ``short_answer_words``). The LLM writes it from the answer; the style
  decides its kind (supportive when nervous, challenging when confident,
  neutral otherwise) and the gesture before it (Smile / BrowRaise). The
  question's scripted follow-up of that kind is the LLM's example and the
  fallback.
- critique: after each question (and its follow-up), two LLM calls run at the
  same time while Furhat says "Thank you." and looks thoughtful: a short spoken
  critique in the chat (one strength, one improvement, in the current style),
  and a one-off JSON call with content scores and filler words
  (`affect_chat.scoring.content`). Python measures the delivery scores
  (`affect_chat.scoring.rubric`). Furhat only waits for the critique; the scores
  are collected in the background and used in the final feedback, the session
  log and the report.
- At any answer, "can you repeat that?" repeats the question once, and
  "I want to stop" ends the interview (feedback on what was answered so far).
- feedback: the LLM gets the answers with each question's measurements and
  scores and sums up the whole interview in the current style.

With ``settings.log_dir`` set, everything (answers, timings, per-frame affect,
styles, scores, critiques, calibration) is saved as JSON after each question
and at the end (`affect_chat.report.session`); the report is made from that.

Without a webcam (no ``perception``) or without ``behaviour`` it still runs, as
a composed, non-adaptive interview: handy for comparing the two in the study.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from affect_chat.behaviour import STYLES, AdaptiveBehaviour, BehaviourStyle
from affect_chat.dialogue.base import StateMachine
from affect_chat.dialogue.intents import wants_repeat, wants_stop
from affect_chat.llm import ChatModel, clean_for_speech
from affect_chat.perception.affect import AffectState
from affect_chat.perception.timeline import (
    SMOOTHING_SECONDS,
    PerceptionTimeline,
    Summary,
)
from affect_chat.robot.base import Heard, ListenSettings
from affect_chat.scoring import Content, Delivery, add_fillers, assess_prompt, mean_score, measure, parse_content
from affect_chat.scoring.content import ASSESS_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class InterviewQuestion:
    """A question with the dialogue design's scripted follow-ups. The follow-ups
    show the LLM the kind of follow-up wanted and are used if it fails."""

    text: str
    supportive: str = ""  # follow-up for a nervous candidate: narrower, lower stakes
    challenging: str = ""  # follow-up for a confident candidate: deeper

    def example(self, kind: str) -> str:
        if kind == "supportive" and self.supportive:
            return self.supportive
        if kind == "challenging" and self.challenging:
            return self.challenging
        return NEUTRAL_FOLLOWUP


NEUTRAL_FOLLOWUP = "Could you tell me a bit more about that?"

# Q1-Q4 from the dialogue design document.
QUESTIONS: tuple[InterviewQuestion, ...] = (
    InterviewQuestion(
        "Tell me a bit about yourself and why you applied for this role.",
        supportive="Could you pick one thing from your studies you're especially proud of?",
        challenging="Why this role specifically and not a similar one at another company?",
    ),
    InterviewQuestion(
        "Describe a time you worked in a team and something went wrong. What did you do?",
        supportive="What was the outcome in the end?",
        challenging="Looking back, what would you do differently, and why?",
    ),
    InterviewQuestion(
        "What is a technical or practical problem you solved that you're proud of?",
        supportive="Can you walk me through just the first step you took?",
        challenging="How would your solution scale if the problem were ten times bigger?",
    ),
    InterviewQuestion(
        "What is a weakness you are working on, and how?",
        supportive="That's a very common one. What's one small thing you've done about it?",
        challenging="Can you give a concrete example where it affected your work?",
    ),
)

# Open enough to get a few sentences: the answer becomes the talking baseline (see warmup).
WARMUP_QUESTION = "Before we begin, how are you feeling today, and what kind of job are you preparing for?"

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
    index: int = 0  # which interview question this belongs to
    frames: list[dict] = field(default_factory=list)  # per-frame affect while speaking

    @property
    def seconds(self) -> float:
        return max(0.0, self.end - self.start)

    def as_dict(self) -> dict:
        return {"asked": self.question, "text": self.text, "followup": self.followup, "start": self.start,
                "end": self.end, "seconds": round(self.seconds, 2), "words": len(self.text.split()),
                "style": self.style, "summary": self.perception.as_dict() if self.perception else None,
                "frames": self.frames}

    def affect_line(self) -> str:
        if self.perception is None:
            return "no face seen"
        p = self.perception
        return f"seemed {p.state}, smiled {p.smile_share:.0%} of the time, eye contact {p.eye_contact_ratio:.0%}"


@dataclass
class QuestionResult:
    """Everything about one interview question: answers, scores and the critique."""

    index: int
    question: str
    answers: list[Answer] = field(default_factory=list)
    delivery: Delivery | None = None
    content: Content | None = None
    critique: str = ""

    def as_dict(self) -> dict:
        return {
            "index": self.index, "question": self.question,
            "answers": [a.as_dict() for a in self.answers],
            "delivery": self.delivery.as_dict() if self.delivery else None,
            "content": self.content.as_dict() if self.content else None,
            "critique": self.critique,
            "delivery_score": mean_score(self.delivery.scores) if self.delivery else None,
            "content_score": mean_score(self.content.scores) if self.content else None,
        }

    def score_line(self) -> str:
        """For the final feedback prompt."""
        parts = []
        if self.content and self.content.relevance is not None:
            c = self.content
            parts.append(f"content scores (1-5): relevance {c.relevance}, structure {c.structure}, "
                         f"specificity {c.specificity}")
        if self.delivery:
            parts.append(self.delivery.describe())
            if self.delivery.filler_count:
                parts.append(f"{self.delivery.filler_count} filler words")
        return "; ".join(parts) or "no measurements"


@dataclass
class InterviewSettings:
    questions: tuple[InterviewQuestion | str, ...] = QUESTIONS  # plain strings work too
    followups: bool = True  # False: never ask follow-ups
    # "design": always when confident, otherwise only after a short answer.
    # "always": after every question (the behaviour before 10 Dec).
    followup_rule: str = "design"
    short_answer_words: int = 20
    max_silences: int = 2  # nudges per question before moving on
    critique: bool = True  # False: no spoken critique after each question (scores are still made)
    log_dir: Path | str | None = None  # save the session log (JSON) here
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
        self.questions = tuple(q if isinstance(q, InterviewQuestion) else InterviewQuestion(q)
                               for q in self.settings.questions)
        self.index = 0  # current question
        self.asked_followup = False
        self.current_question = ""
        self.repeated = False  # the current question was already repeated once
        self.stopped = False  # the candidate asked to stop
        self.silences = 0
        self.answers: list[Answer] = []
        self.transcript: list[tuple[str, str]] = []  # ("furhat" | "user", text)
        self.results: list[QuestionResult] = []  # one per question that got an answer
        self.warmup_answer: Answer | None = None
        self.final_feedback = ""
        self.started_at = time.time()
        self.ended_at: float | None = None
        self.log_path: Path | None = None
        self._scoring: list[asyncio.Task] = []  # content assessments still running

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
        return self.perception.summary(min(start, end - SMOOTHING_SECONDS), end, speaking=True)

    def _frames(self, heard: Heard) -> list[dict]:
        """Per-frame affect while the person said this (for the log and the report)."""
        if self.perception is None:
            return []
        start = heard.speech_started_at or heard.listen_started_at
        return self.perception.frame_details(start, heard.speech_ended_at or start, speaking=True)

    def _result(self, create: bool = False) -> QuestionResult | None:
        """The current question's result (created on its first answer)."""
        if self.results and self.results[-1].index == self.index:
            return self.results[-1]
        if not create:
            return None
        result = QuestionResult(self.index, self.questions[self.index].text)
        self.results.append(result)
        return result

    def _measure(self, result: QuestionResult) -> None:
        """Delivery scores now (Python), content scores in the background (LLM)."""
        texts = [a.text for a in result.answers]
        frames = [f for a in result.answers for f in a.frames]
        result.delivery = measure(texts, sum(a.seconds for a in result.answers), frames)
        self._scoring.append(asyncio.create_task(self._assess(result)))

    async def _assess(self, result: QuestionResult) -> None:
        ask_json = getattr(self.model, "ask_json", None)
        if ask_json is None:
            result.content = Content(error="model has no ask_json")
            return
        prompt = assess_prompt(result.question, [(a.question, a.text) for a in result.answers])
        try:
            result.content = parse_content(await ask_json(prompt, ASSESS_SYSTEM_PROMPT))
        except Exception as error:  # noqa: BLE001 - the interview goes on without scores
            logger.warning("Content assessment failed: %s", error)
            result.content = Content(error=str(error)[:200])
        if result.delivery is not None:
            add_fillers(result.delivery, [a.text for a in result.answers], result.content.fillers)
        c = result.content
        if c.error is None:
            print(f"        scores: content {c.relevance}/{c.structure}/{c.specificity} "
                  f"(relevance/structure/specificity), delivery {result.delivery.scores if result.delivery else '-'}")

    async def _finish_scoring(self) -> None:
        """Score a question cut short by "stop", then wait for all assessments."""
        result = self._result()
        if result is not None and result.delivery is None and result.answers:
            self._measure(result)
        if self._scoring:
            await asyncio.gather(*self._scoring, return_exceptions=True)
            self._scoring.clear()

    def session_data(self) -> dict:
        """The session log: everything needed for the report (see report/session.py)."""
        cal = self.perception.calibration if self.perception is not None else None
        return {
            "version": 1,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "stopped": self.stopped,
            "adaptive": self.behaviour is not None,
            "webcam": self.perception is not None,
            "model": getattr(self.model, "model", type(self.model).__name__),
            "calibration": asdict(cal) if cal is not None else None,
            "warmup": self.warmup_answer.as_dict() if self.warmup_answer else None,
            "questions": [r.as_dict() for r in self.results],
            "feedback": self.final_feedback,
            "style_changes": [{"t": t, "what": what} for t, what in getattr(self.behaviour, "actions", [])
                              if what.startswith("style")],
            "transcript": [{"who": who, "text": text} for who, text in self.transcript],
        }

    def _save(self) -> None:
        if self.settings.log_dir is None:
            return
        from affect_chat.report.session import save_session

        try:
            self.log_path = save_session(self.session_data(), self.settings.log_dir, self.log_path)
        except OSError as error:  # the interview matters more than the log
            logger.warning("Could not save the session log: %s", error)

    def _calibrate_speaking(self, heard: Heard) -> None:
        """The warm-up answer is the person talking normally: their talking baseline.
        Without it, an open mouth alone reads as a smile (see perception/timeline.py)."""
        cal = self.perception.calibration if self.perception is not None else None
        if cal is None or cal.speaking_probs is not None:  # not calibrated, or already has one
            return
        start = heard.speech_started_at or heard.listen_started_at
        end = heard.speech_ended_at or start
        calibration = self.perception.calibrate_speaking(min(start, end - SMOOTHING_SECONDS), end)
        if calibration is None:
            print("        talking baseline: too few face frames, answers compared with the silent face")
        else:
            print(f"        {calibration.describe_speaking()}")

    def _adapt(self, summary: Summary | None) -> BehaviourStyle:
        """Feed one answer into the sticky style and print what Furhat will do."""
        if self.behaviour is None:
            return self._style()
        style = self.behaviour.update(summary)
        print(f"        seemed: {summary.describe() if summary else 'no face seen'}")
        print(f"        style:  {style.describe()}")
        return style

    def _wants_followup(self, answer_text: str) -> bool:
        """The dialogue design's rule: challenge a confident candidate, otherwise
        follow up only when the answer was short."""
        if not self.settings.followups or self.asked_followup:
            return False
        if self.settings.followup_rule == "always":
            return True
        if self._style().state is AffectState.CONFIDENT:
            return True
        return len(answer_text.split()) < self.settings.short_answer_words

    async def _handle_intent(self, heard: Heard) -> str | None:
        """Next state if the candidate asked to stop or to repeat, else None."""
        if wants_stop(heard.text):
            self.stopped = True
            print(f"        intent: stop ({heard.text!r})")
            await self._say("Okay, let's stop here.", self._style())
            return "feedback" if self.answers else "goodbye"
        if wants_repeat(heard.text) and not self.repeated:
            self.repeated = True
            print(f"        intent: repeat ({heard.text!r})")
            await self._say(f"Of course. {self.current_question}", self._style())
            return "answer"
        return None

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
        if wants_stop(heard.text):
            self.stopped = True
            await self._say("Okay, let's stop here.")
            return "goodbye"
        if not heard.is_silence:
            self.transcript.append(("user", heard.text))
            if self.echo:
                print(f"YOU:    {heard.text}")
            self._calibrate_speaking(heard)
            summary = self._summary(heard)
            self._adapt(summary)
            start = heard.speech_started_at or heard.listen_started_at
            self.warmup_answer = Answer(WARMUP_QUESTION, heard.text, False, start, heard.speech_ended_at or start,
                                        summary, str(self._style().state), -1, self._frames(heard))
        style = self._style()
        await self._say("Good. Let's start." if style.state is not AffectState.NERVOUS
                        else "That's completely normal. We'll take it step by step.", style)
        return "ask"

    async def ask(self) -> str:
        self.current_question = self.questions[self.index].text
        self.asked_followup = False
        self.repeated = False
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
                return "critique"
            await self._say(self._style().nudge, self._style())
            return "answer"
        self.silences = 0
        self.transcript.append(("user", heard.text))
        if self.echo:
            print(f"YOU:    {heard.text}   ({heard.duration or 0:.1f} s)")
        if (intent_next := await self._handle_intent(heard)) is not None:
            return intent_next
        summary = self._summary(heard)
        asked_with = self._style().state
        self._adapt(summary)
        start = heard.speech_started_at or heard.listen_started_at
        answer = Answer(self.current_question, heard.text, self.asked_followup, start,
                        heard.speech_ended_at or start, summary, str(asked_with), self.index, self._frames(heard))
        self.answers.append(answer)
        self._result(create=True).answers.append(answer)
        if self._wants_followup(heard.text):
            return "followup"
        return "critique"

    async def followup(self) -> str:
        self.asked_followup = True
        style = self._style()
        await self._gesture(style.gesture_before_followup)
        last = self.answers[-1]
        example = self.questions[self.index].example(style.followup_style)
        prompt = (f'Interview question: "{last.question}"\n'
                  f'Candidate\'s answer: "{last.text}"\n'
                  f"Ask exactly one short follow-up question about this answer. "
                  f"{FOLLOWUP_KINDS[style.followup_style]} "
                  f'An example of this kind (do not copy it): "{example}" Reply with the question only.')
        question = await self._llm(prompt, style, example)
        self.current_question = question
        self.repeated = False
        self.silences = 0
        await self._say(question, style)
        return "answer"

    async def critique(self) -> str:
        """Scores for the question just finished, and a short spoken critique."""
        result = self._result()
        if result is None or not result.answers:  # the question was skipped (silence)
            return "next"
        self._measure(result)
        style = self._style()
        thanks = "Thank you." if style.state is not AffectState.NERVOUS else "Thank you, that was good."
        if not self.settings.critique:
            self._save()
            await self._say(thanks, style)
            return "next"
        lines = [f'Interview question: "{result.question}"']
        for a in result.answers:
            if a.followup:
                lines.append(f'You then asked: "{a.question}"')
            lines.append(f'Candidate\'s answer: "{a.text}"')
        lines.append(f"Measured: {result.delivery.describe()}.")
        lines.append(
            "Give a short spoken critique of this answer in two or three sentences: first one "
            "specific strength, then one concrete thing to do better next time, about the content "
            "or, if it stands out, the delivery. Speak to the candidate directly. Do not ask a "
            "question and do not introduce the next question; the interview goes on after you.")
        # Both LLM calls are already running (the scores since _measure); Furhat
        # thanks the candidate and looks thoughtful while they work.
        reply = asyncio.create_task(self._llm("\n".join(lines), style, ""))
        await self._say(thanks, style)
        await self._gesture("Thoughtful")
        result.critique = await reply
        if result.critique:
            await self._say(result.critique, style)
        self._save()
        return "next"

    async def next(self) -> str:
        critiqued = self._result() is not None
        self.index += 1
        if self.index >= len(self.settings.questions):
            return "feedback"
        if not critiqued:  # skipped in silence: no thanks were said yet
            await self._say("Let's try the next one.", self._style())
        elif self.settings.critique:
            await self._say("Next question.", self._style())
        return "ask"

    async def feedback(self) -> str:
        style = self._style()
        if not self.answers:
            await self._say("We didn't get to any answers this time, and that's okay.", style)
            return "goodbye"
        await self._say("Here is some feedback on what we covered." if self.stopped
                        else "That was the last question. Here is some feedback.", style)
        await self._finish_scoring()  # usually done long ago; runs while Furhat speaks
        blocks = []
        for r in self.results:
            answers = " / ".join(f'"{a.text}"' for a in r.answers)
            blocks.append(f'- Q: "{r.question}" A: {answers}\n  Measured: {r.score_line()}')
        lines = "\n".join(blocks)
        already = (" You already gave a short critique after each question, so do not repeat it; "
                   "sum up patterns across the interview." if self.settings.critique else "")
        prompt = ("The interview is over. Here are the candidate's answers, each with measurements and "
                  f"scores (webcam values are uncertain estimates):\n{lines}\n{already}"
                  "Give spoken feedback in at most five sentences: one strength, one or two concrete "
                  "things to improve in the content, and, if it fits, one gentle note on how they came "
                  "across. On how they came across, what good looks like: a relaxed, friendly "
                  "expression with some smiling, and natural eye contact, which means mostly looking "
                  "at the interviewer but glancing away now and then while thinking. Constant staring "
                  "is not the goal: do not praise eye contact close to 100 percent as such, and "
                  "praise smiling and a relaxed face when it was there. End on an encouraging note.")
        self.final_feedback = await self._llm(prompt, style, "Thank you, you gave clear answers. "
                                                             "Keep practising with concrete examples.")
        await self._say(self.final_feedback, style)
        self._save()
        return "goodbye"

    async def goodbye(self) -> str:
        await self._gesture("Smile")
        await self._say("Thank you for practising with me. Good luck with your interview!")
        await self._finish_scoring()
        self.ended_at = time.time()
        self._save()
        return "done"
