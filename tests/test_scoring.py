"""Step 1 (11 Dec): scores and critique after each question, session log, report."""

import asyncio
import json
import time

from test_interview import LONG, QUESTIONS, timeline_with

from affect_chat.behaviour import AdaptiveBehaviour
from affect_chat.dialogue import Interview, InterviewSettings, run_dialogue
from affect_chat.report import load_session, render_report, write_report
from affect_chat.robot import ScriptedRobot
from affect_chat.scoring import band_score, count_fillers, measure, parse_content
from affect_chat.scoring.rubric import add_fillers, mean_score

GOOD_JSON = ('{"relevance": 4, "structure": 3, "specificity": 2, "off_topic": false, '
             '"fillers": {"um": 2, "like": 5}, "strength": "Clear motivation", "improve": "Give an example"}')


class ScoringCoach:
    """Fake LLM: chat replies by kind, plus ask_json for content scores."""

    def __init__(self, json_reply: str = GOOD_JSON, delay: float = 0.0) -> None:
        self.prompts: list[str] = []
        self.json_prompts: list[str] = []
        self.json_reply = json_reply
        self.delay = delay

    async def reply(self, user_text, style=None):
        self.prompts.append(user_text)
        if "follow-up" in user_text:
            return "What did you learn?"
        if "short spoken critique" in user_text:
            return "Good motivation. Next time add one concrete example."
        return "Overall solid. Keep practising."

    async def ask_json(self, prompt, system_prompt):
        self.json_prompts.append(prompt)
        await asyncio.sleep(self.delay)
        return self.json_reply


def run(replies, coach=None, emotion="neutral", tmp_path=None, **settings):
    tl = timeline_with(emotion) if emotion else None
    robot = ScriptedRobot(replies)
    coach = coach or ScoringCoach()
    behaviour = AdaptiveBehaviour(robot, tl, pause_scale=0.0) if tl else None
    interview = Interview(coach, perception=tl, behaviour=behaviour, echo=False,
                          settings=InterviewSettings(questions=QUESTIONS, log_dir=tmp_path, **settings))
    asyncio.run(run_dialogue(interview, robot))
    return interview, robot, coach


# ---------------------------------------------------------------- rubric

def test_band_score() -> None:
    assert band_score(0.7, 0.5, 0.85, 0.1) == 5
    assert band_score(1.0, 0.5, 0.85, 0.1) == 3  # staring is not the best score
    assert band_score(0.42, 0.5, 0.85, 0.1) == 4
    assert band_score(0.0, 0.5, 0.85, 0.1) == 1


def test_fillers_are_capped_by_what_is_in_the_text() -> None:
    text = "Um so I like, um, built a thing I'd like to show"
    assert count_fillers(text, {"um": 2, "like": 1}) == 3  # the LLM says one "like" is a filler
    assert count_fillers(text, {"um": 9}) == 2  # never more than in the text
    assert count_fillers(text, {"you know": 1}) == 0


def test_measure_from_frames() -> None:
    frames = [{"t": i * 0.2, "state": "nervous" if i < 5 else "composed", "smiling": i % 4 == 0,
               "eye_contact": i % 3 != 0, "happy": 0.1, "head_yaw": float(i % 2), "head_pitch": 0.0}
              for i in range(20)]
    d = measure([LONG], 45.0, frames)
    assert d.words == len(LONG.split()) and d.scores["length"] == 5
    assert d.eye_contact == 0.65 and d.scores["eye_contact"] == 5
    assert d.composure == 0.75 and d.scores["composure"] == 4
    assert d.scores["head"] == 5 and d.scores["fillers"] is None
    add_fillers(d, ["um um um"], {"um": 3})
    assert d.filler_count == 3 and d.scores["fillers"] == 3  # 3 in 0.75 min = 4 per minute
    assert mean_score({"a": 4, "b": None, "c": 2}) == 3.0


def test_measure_without_webcam() -> None:
    d = measure(["short answer"], 2.0, [])
    assert d.eye_contact is None and d.scores["eye_contact"] is None and d.words_per_minute is None


def test_parse_content_is_tolerant() -> None:
    c = parse_content("```json\n" + GOOD_JSON + "\n```")
    assert (c.relevance, c.structure, c.specificity, c.off_topic) == (4, 3, 2, False)
    assert c.fillers == {"um": 2, "like": 5}
    assert parse_content('{"relevance": 9, "fillers": ["um"]}').relevance == 5
    assert parse_content("Sorry, I can't").error


# ---------------------------------------------------------- in the interview

def test_critique_after_each_question_with_scores(tmp_path) -> None:
    interview, robot, coach = run(["fine", LONG, LONG], tmp_path=tmp_path)
    assert interview.trace.count("critique") == 2
    said = robot.said()
    assert said.count("Good motivation. Next time add one concrete example.") == 2
    assert "Thoughtful" in [v for k, v in robot.actions if k == "gesture"]
    critique_prompts = [p for p in coach.prompts if "short spoken critique" in p]
    assert "Measured: spoke for" in critique_prompts[0] and "uncertain" in critique_prompts[0]
    assert len(coach.json_prompts) == 2 and LONG in coach.json_prompts[0]
    r = interview.results[0]
    assert r.content.relevance == 4 and r.delivery.scores["length"] is not None
    assert r.delivery.eye_contact is not None  # webcam frames were stored
    feedback_prompt = coach.prompts[-1]
    assert "relevance 4" in feedback_prompt and "do not repeat" in feedback_prompt


def test_followup_and_main_answer_are_scored_together() -> None:
    interview, _, coach = run(["fine", "I study", LONG], emotion="neutral")
    assert len(interview.results[0].answers) == 2
    assert "Furhat then asked" in coach.json_prompts[0]


def test_critique_does_not_wait_for_slow_scores() -> None:
    coach = ScoringCoach(delay=0.3)
    start = time.monotonic()
    interview, _, _ = run(["fine", LONG, LONG], coach=coach)
    assert time.monotonic() - start < 0.3 * 2  # the two assessments overlapped with the interview
    assert all(r.content.relevance == 4 for r in interview.results)  # but were all collected


def test_broken_scores_do_not_break_the_interview() -> None:
    interview, _, _ = run(["fine", LONG, LONG], coach=ScoringCoach(json_reply="not json"))
    assert interview.trace[-1] == "goodbye"
    assert interview.results[0].content.error and interview.results[0].delivery is not None


def test_no_spoken_critique_setting_still_scores() -> None:
    interview, robot, _ = run(["fine", LONG, LONG], critique=False)
    assert "Good motivation. Next time add one concrete example." not in robot.said()
    assert interview.results[1].content.relevance == 4


def test_model_without_ask_json() -> None:
    from test_interview import FakeCoach

    interview, _, _ = run(["fine", LONG, LONG], coach=FakeCoach())
    assert interview.results[0].content.error == "model has no ask_json"


def test_stop_mid_question_scores_what_was_said(tmp_path) -> None:
    interview, _, _ = run(["fine", LONG, "I study", "I want to stop"], tmp_path=tmp_path)
    assert interview.stopped
    assert [len(r.answers) for r in interview.results] == [1, 1]
    assert interview.results[1].content is not None and interview.results[1].critique == ""


# ------------------------------------------------------------ log and report

def test_session_log_and_report(tmp_path) -> None:
    interview, _, _ = run(["fine", "I study", LONG, LONG], tmp_path=tmp_path)
    path = interview.log_path
    assert path is not None and path.exists() and path.parent == tmp_path
    data = load_session(path)
    json.dumps(data, allow_nan=False)  # valid JSON
    assert data["ended_at"] and data["calibration"]["speaking_probs"]
    assert data["warmup"]["text"] == "fine"
    q = data["questions"][0]
    assert [a["followup"] for a in q["answers"]] == [False, True]
    assert q["answers"][0]["frames"] and q["content"]["relevance"] == 4 and q["critique"]
    assert data["feedback"] == "Overall solid. Keep practising."
    html_path = write_report(path)
    page = html_path.read_text(encoding="utf-8")
    assert "<svg" in page and "Relevance" in page and QUESTIONS[0] in page
    assert "Good motivation" in page and "follow-up" in page


def test_report_without_webcam() -> None:
    interview, _, _ = run(["fine", LONG, LONG], emotion=None)
    page = render_report(interview.session_data())
    assert "<svg" not in page and "Eye contact" not in page and "Relevance" in page


def test_old_google_genai_without_thinking_level(monkeypatch) -> None:
    from google.genai import types

    from affect_chat.llm.gemini import GeminiChat

    def old_thinking_config(**kwargs):
        raise ValueError("Extra inputs are not permitted: thinking_level")

    monkeypatch.setattr(types, "ThinkingConfig", old_thinking_config)
    chat = GeminiChat(api_key="test-key")  # used to crash here
    assert chat.thinking_level is None
