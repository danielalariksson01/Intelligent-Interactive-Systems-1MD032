"""The interview state machine with a scripted robot, a fake LLM and a pre-filled timeline."""

import asyncio
import time

from affect_chat.behaviour import STYLES, AdaptiveBehaviour
from affect_chat.dialogue import Interview, InterviewSettings, run_dialogue
from affect_chat.perception import AffectState, Observation, PerceptionTimeline
from affect_chat.perception.affect import EMOTIONS
from affect_chat.robot import ScriptedRobot

QUESTIONS = ("Tell me about yourself.", "Why this role?")


class FakeCoach:
    def __init__(self) -> None:
        self.prompts: list[tuple[str, str | None]] = []

    async def reply(self, user_text: str, style: str | None = None) -> str:
        self.prompts.append((user_text, style))
        return "What did you learn from it?" if "follow-up" in user_text else "Good answers. Keep it up."


def timeline_with(emotion: str) -> PerceptionTimeline:
    """Already calibrated, silent and talking (neutral, looking at Furhat), then `emotion`."""
    tl = PerceptionTimeline()
    now = time.time()
    base = dict.fromkeys(EMOTIONS, 0.05)
    base["neutral"] = 0.7
    for i in range(10):
        tl.push(Observation(t=now - 100 + i * 0.1, probs=base, eye_contact=True, gaze_yaw=0.0, gaze_pitch=0.0,
                            head_yaw=0.0, head_pitch=0.0, head_roll=0.0))
    assert tl.calibrate(now - 100, now - 99) is not None
    assert tl.calibrate_speaking(now - 100, now - 99) is not None
    probs = dict.fromkeys(EMOTIONS, 0.05)
    probs[emotion] = 0.7
    for i in range(60 * 20):
        tl.push(Observation(t=now - 5 + i / 20, probs=probs, eye_contact=True, gaze_yaw=0.0, gaze_pitch=0.0,
                            head_yaw=0.0, head_pitch=0.0, head_roll=0.0))
    return tl


def run(replies, emotion=None, adaptive=True):
    tl = timeline_with(emotion) if emotion else None
    robot = ScriptedRobot(replies)
    coach = FakeCoach()
    behaviour = AdaptiveBehaviour(robot, tl, pause_scale=0.0) if adaptive and tl else None
    interview = Interview(coach, perception=tl, behaviour=behaviour, echo=False,
                          settings=InterviewSettings(questions=QUESTIONS))
    asyncio.run(run_dialogue(interview, robot))
    return interview, robot, coach


ANSWERS = ["I'm fine thanks", "I study computer science", "I built a robot", "I like people", "They matter to me"]


def test_flow_questions_followups_feedback() -> None:
    interview, robot, coach = run(ANSWERS)
    assert interview.trace == ["greet", "warmup", "ask", "answer", "followup", "answer", "critique", "next",
                               "ask", "answer", "followup", "answer", "critique", "next", "feedback", "goodbye"]
    said = robot.said()
    assert QUESTIONS[0] in said and QUESTIONS[1] in said
    assert said.count("What did you learn from it?") == 2
    assert [a.followup for a in interview.answers] == [False, True, False, True]
    assert "Good answers. Keep it up." in said
    assert "I built a robot" in coach.prompts[-1][0]  # feedback sees the answers


def test_nervous_candidate_gets_supportive_followups_and_smiles() -> None:
    interview, robot, coach = run(ANSWERS, emotion="fear")
    followup_prompts = [p for p, _ in coach.prompts if "follow-up" in p]
    assert all("supportive" in p for p in followup_prompts)
    assert all("warm" in style.lower() for _, style in coach.prompts)
    assert [v for k, v in robot.actions if k == "gesture"].count("Smile") >= 3
    assert "That's completely normal." in robot.said()  # paced: spoken as separate sentences
    assert "We'll take it step by step." in robot.said()
    assert all(a.perception.state is AffectState.NERVOUS for a in interview.answers)


def test_confident_candidate_gets_challenging_followups_and_brow_raise() -> None:
    _, robot, coach = run(ANSWERS, emotion="happy")
    assert all("challenging" in p for p, _ in coach.prompts if "follow-up" in p)
    assert "BrowRaise" in [v for k, v in robot.actions if k == "gesture"]


def test_silence_gets_the_style_nudge_then_moves_on() -> None:
    interview, robot, _ = run(["fine", "", "", "", "here I am", "yes"], emotion="fear")
    said = robot.said()
    assert said.count(STYLES[AffectState.NERVOUS].nudge) == 2
    assert "That's fine, let's move on." in said
    assert interview.answers[0].question == QUESTIONS[1]


def test_runs_without_webcam_or_adaptation() -> None:
    interview, robot, coach = run(ANSWERS, emotion="fear", adaptive=False)
    assert "gesture" not in [k for k, _ in robot.actions]  # not adaptive: no gestures
    assert all("neutral" in p for p, _ in coach.prompts if "follow-up" in p)
    assert interview.trace[-1] == "goodbye"


# ------------------------------------------------------- step 4 (10 Dec): rule, intents, questions

from affect_chat.dialogue import QUESTIONS as DESIGN_QUESTIONS
from affect_chat.dialogue import InterviewQuestion
from affect_chat.dialogue.intents import wants_repeat, wants_stop

LONG = ("I study sociotechnical systems engineering in Uppsala and I applied because I enjoy building "
        "things that people actually use, and this role combines both of those")  # > 20 words


def test_long_composed_answer_gets_no_followup() -> None:
    interview, _robot, _ = run(["fine", LONG, LONG], emotion="neutral")
    assert "followup" not in interview.trace
    assert [a.followup for a in interview.answers] == [False, False]


def test_short_answer_gets_neutral_followup_with_example() -> None:
    interview, _, coach = run(["fine", "I study", LONG, LONG], emotion="neutral")
    assert interview.trace.count("followup") == 1
    prompt = next(p for p, _ in coach.prompts if "follow-up" in p)
    assert "neutral" in prompt and "Could you tell me a bit more about that?" in prompt


def test_confident_long_answer_is_still_challenged() -> None:
    interview, _, coach = run(["fine", LONG, LONG, LONG, LONG], emotion="happy")
    assert interview.trace.count("followup") == 2
    assert all("challenging" in p for p, _ in coach.prompts if "follow-up" in p)


def test_always_rule_keeps_the_old_behaviour() -> None:
    tl = timeline_with("neutral")
    robot = ScriptedRobot(["fine", LONG, LONG, LONG, LONG])
    interview = Interview(FakeCoach(), perception=tl, behaviour=AdaptiveBehaviour(robot, tl, pause_scale=0.0),
                         echo=False, settings=InterviewSettings(questions=QUESTIONS, followup_rule="always"))
    asyncio.run(run_dialogue(interview, robot))
    assert interview.trace.count("followup") == 2


def test_design_questions_and_scripted_followup_as_fallback() -> None:
    class BrokenCoach(FakeCoach):
        async def reply(self, user_text, style=None):
            if "follow-up" in user_text:
                raise RuntimeError("API down")
            return "Good answers."

    assert DESIGN_QUESTIONS[0].text.startswith("Tell me a bit about yourself")
    tl = timeline_with("fear")
    robot = ScriptedRobot(["fine", "I study", LONG])
    interview = Interview(BrokenCoach(), perception=tl, behaviour=AdaptiveBehaviour(robot, tl, pause_scale=0.0),
                          echo=False, settings=InterviewSettings(questions=DESIGN_QUESTIONS[:1]))
    asyncio.run(run_dialogue(interview, robot))
    # nervous + short answer -> supportive follow-up; the LLM failed, so the scripted one is used
    assert "Could you pick one thing from your studies you're especially proud of?" in " ".join(robot.said())


def test_repeat_asks_the_same_question_once() -> None:
    tl = timeline_with("neutral")
    robot = ScriptedRobot(["fine", "Sorry, can you repeat that?", LONG, "pardon?", LONG])
    interview = Interview(FakeCoach(), perception=tl, behaviour=AdaptiveBehaviour(robot, tl, pause_scale=0.0),
                          echo=False, settings=InterviewSettings(questions=QUESTIONS))
    asyncio.run(run_dialogue(interview, robot))
    said = " ".join(robot.said())
    assert said.count("Of course.") == 2  # once for each question
    assert [a.text for a in interview.answers] == [LONG, LONG]  # the requests are not answers


def test_repeat_only_once_per_question() -> None:
    tl = timeline_with("neutral")
    robot = ScriptedRobot(["fine", "repeat please", "repeat please", LONG])
    interview = Interview(FakeCoach(), perception=tl, behaviour=AdaptiveBehaviour(robot, tl, pause_scale=0.0),
                          echo=False, settings=InterviewSettings(questions=QUESTIONS[:1]))
    asyncio.run(run_dialogue(interview, robot))
    assert " ".join(robot.said()).count("Of course.") == 1
    assert interview.answers[0].text == "repeat please"  # the second request counts as the answer


def test_stop_gives_feedback_on_what_was_answered() -> None:
    interview, robot, _coach = run(["fine", LONG, "I want to stop"], emotion="neutral")
    assert interview.stopped and interview.trace[-2:] == ["feedback", "goodbye"]
    assert "Okay, let's stop here." in " ".join(robot.said())
    assert "Here is some feedback on what we covered." in " ".join(robot.said())
    assert len(interview.answers) == 1


def test_stop_before_any_answer_says_goodbye() -> None:
    interview, _robot, _ = run(["can we stop"], emotion="neutral")
    assert interview.trace == ["greet", "warmup", "goodbye"]
    assert not interview.answers


def test_intents_ignore_answers_that_only_mention_the_words() -> None:
    assert wants_repeat("Sorry, could you say the question again?") and wants_repeat("pardon?")
    assert not wants_repeat("We repeated the experiment three times before it finally worked out for us")
    assert wants_stop("I want to stop") and wants_stop("Can we end the interview here please")
    assert wants_stop("I'd like to stop")
    assert not wants_stop("I had to stop the project") and not wants_stop("We stopped working on it")
    assert isinstance(DESIGN_QUESTIONS[0], InterviewQuestion)
