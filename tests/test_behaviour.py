"""Behaviour per affect, with a scripted robot and a pre-filled timeline."""

import asyncio
import time

from affect_chat.behaviour import STYLES, AdaptiveBehaviour, split_sentences
from affect_chat.dialogue import FreeChat, run_dialogue
from affect_chat.perception import AffectState, Observation, PerceptionTimeline, Summary
from affect_chat.perception.affect import EMOTIONS
from affect_chat.robot import ScriptedRobot
from affect_chat.robot.base import SILENCE, SPEECH_END, Heard

FAST = 0.01  # pause_scale: all timings 100x shorter


def fill(tl: PerceptionTimeline, emotion: str, seconds: float = 30.0) -> None:
    """The same emotion from 1 s ago until `seconds` from now, 20 frames a second."""
    now = time.time()
    probs = dict.fromkeys(EMOTIONS, 0.05)
    probs[emotion] = 0.7
    for i in range(int((seconds + 1) * 20)):
        tl.push(Observation(t=now - 1 + i / 20, probs=probs, eye_contact=True, gaze_yaw=0.0, gaze_pitch=0.0,
                            head_yaw=0.0, head_pitch=0.0, head_roll=0.0))


class SlowRobot(ScriptedRobot):
    """Like ScriptedRobot, but each listen() takes a while, optionally with live text."""

    def __init__(self, replies, listen_seconds: float = 0.5, partials: bool = True) -> None:
        super().__init__(replies)
        self.listen_seconds = listen_seconds
        self.partials = partials

    async def listen(self, settings=None, on_partial=None) -> Heard:
        self.actions.append(("listen", ""))
        start = time.time()
        text = self.replies.pop(0) if self.replies else ""
        steps = 10
        for i in range(steps):
            await asyncio.sleep(self.listen_seconds / steps)
            if text and self.partials and on_partial is not None:
                await on_partial(" ".join(text.split()[: i + 1]))
        if not text:
            return Heard("", SILENCE, start)
        return Heard(text, SPEECH_END, start, start + 0.05, time.time())


class StyleModel:
    def __init__(self) -> None:
        self.styles: list[str | None] = []

    async def reply(self, user_text: str, style: str | None = None) -> str:
        self.styles.append(style)
        return ("That is completely fine, and many people feel the same way before an important "
                "interview, so let us take it slowly together. What role is it for?")


def gestures(robot) -> list[str]:
    return [v for k, v in robot.actions if k == "gesture"]


# ------------------------------------------------------------------ the table


def test_table_matches_the_dialogue_design() -> None:
    nervous, confident = STYLES[AffectState.NERVOUS], STYLES[AffectState.CONFIDENT]
    assert nervous.max_sentence_words == 15 and nervous.sentence_pause == 1.0
    assert nervous.gesture_before_reply == "Smile" and nervous.listen_nod_interval
    assert confident.sentence_pause == 0 and confident.gesture_before_followup == "BrowRaise"
    assert "warm" in nervous.llm_instruction().lower() and "15 words" in nervous.llm_instruction()
    assert "direct" in confident.llm_instruction().lower()


def test_split_sentences() -> None:
    parts = split_sentences("Short. " + " ".join(["word"] * 20) + ".", max_words=8)
    assert parts[0] == "Short." and all(len(p.split()) <= 8 for p in parts)


# ------------------------------------------------------------------ listening


def run_listen(emotion: str, partials: bool):
    tl = PerceptionTimeline()
    fill(tl, emotion)
    robot = SlowRobot(["I have been working on a robot project lately"], partials=partials)
    behaviour = AdaptiveBehaviour(robot, tl, pause_scale=FAST)

    async def go():
        async with behaviour.listening() as on_partial:
            await robot.listen(on_partial=on_partial)

    asyncio.run(go())
    return robot, behaviour


def test_nervous_listener_nods_and_glances() -> None:
    robot, behaviour = run_listen("fear", partials=True)
    assert gestures(robot).count("Nod") >= 2
    assert ("look", "0.4,-0.15,1.0") in robot.actions  # soft glance away ...
    assert robot.actions[-1] == ("look", "user")  # ... and back when listening ends
    assert any("nod (nervous)" in what for _, what in behaviour.actions)


def test_confident_listener_does_not_nod() -> None:
    robot, _ = run_listen("happy", partials=True)
    assert "Nod" not in gestures(robot)


def test_nods_without_live_text_use_the_timer() -> None:
    robot, _ = run_listen("fear", partials=False)
    assert gestures(robot).count("Nod") >= 2


def test_no_nods_before_the_person_talks() -> None:
    tl = PerceptionTimeline()
    fill(tl, "fear")
    robot = SlowRobot([""], listen_seconds=0.3)  # silence, no live text
    behaviour = AdaptiveBehaviour(robot, tl, pause_scale=FAST, fallback_start=100.0)

    async def go():
        async with behaviour.listening() as on_partial:
            await robot.listen(on_partial=on_partial)

    asyncio.run(go())
    assert "Nod" not in gestures(robot)


# ------------------------------------------------------------------ in the chat


def chat_with(emotion: str):
    tl = PerceptionTimeline()
    fill(tl, emotion)
    tl.calibrate(time.time() - 1, time.time() - 1)  # too few frames: stays uncalibrated
    model = StyleModel()
    robot = SlowRobot(["I am a bit worried about my interview", "goodbye"], listen_seconds=0.1)
    chat = FreeChat(model, echo=False, perception=tl, calibration_seconds=0.01,
                    behaviour=AdaptiveBehaviour(robot, tl, pause_scale=FAST))
    asyncio.run(run_dialogue(chat, robot))
    return chat, model, robot


def test_nervous_person_gets_smile_short_sentences_and_warm_tone(capsys) -> None:
    _chat, model, robot = chat_with("fear")
    assert "warm" in model.styles[0].lower()
    reply_parts = robot.said()[robot.said().index("I couldn't quite see your face, but let's talk anyway. "
                                                  "What's on your mind?") + 1:-1]
    assert len(reply_parts) > 1 and all(len(p.split()) <= 15 for p in reply_parts)  # paced
    assert "Smile" in gestures(robot)
    assert "style: nervous" in capsys.readouterr().out


def test_confident_person_gets_one_utterance_and_direct_tone() -> None:
    _chat, model, robot = chat_with("happy")
    assert "direct" in model.styles[0].lower()
    assert any(s.startswith("That is completely fine") and s.endswith("What role is it for?") for s in robot.said())
    assert "Thoughtful" in gestures(robot)


def test_chat_without_behaviour_is_unchanged() -> None:
    class PlainModel:
        async def reply(self, user_text: str) -> str:  # no style parameter at all
            return "Okay."

    robot = ScriptedRobot(["hello", "goodbye"])
    asyncio.run(run_dialogue(FreeChat(PlainModel(), echo=False), robot))
    assert "Okay." in robot.said()


# ------------------------------------------------------------- sticky style


def summary_in(state: AffectState) -> Summary:
    return Summary(emotion="neutral", confidence=0.5, state=state, probs={}, state_shares={},
                   eye_contact_ratio=1.0, gaze_yaw=0.0, gaze_pitch=0.0, head_yaw=0.0, head_pitch=0.0,
                   head_roll=0.0, frames=10, start=0.0, end=1.0)


def test_style_changes_only_after_two_utterances_in_a_row() -> None:
    behaviour = AdaptiveBehaviour(ScriptedRobot([]), PerceptionTimeline())
    nervous, composed, confident = AffectState.NERVOUS, AffectState.COMPOSED, AffectState.CONFIDENT
    assert behaviour.update(None).state is composed  # nothing seen yet
    assert behaviour.update(summary_in(nervous)).state is nervous  # first reading is taken as it is
    assert behaviour.update(summary_in(confident)).state is nervous  # one odd reading: no flip
    assert behaviour.update(summary_in(nervous)).state is nervous
    assert behaviour.update(summary_in(composed)).state is nervous
    assert behaviour.update(None).state is nervous  # no face: keep the style (and the streak)
    assert behaviour.update(summary_in(composed)).state is composed  # second composed in a row
    assert any("style nervous -> composed" in what for _, what in behaviour.actions)


# --------------------------------------------------------- encouragement


def test_smiles_when_the_person_looks_away_while_talking() -> None:
    tl = PerceptionTimeline()
    now = time.time()
    for i in range(10):  # baseline: looking at Furhat, 14 degrees to the side
        tl.push(Observation(t=now - 20 + i * 0.1, probs=dict.fromkeys(EMOTIONS, 1 / 7), eye_contact=False,
                            gaze_yaw=-14.0, gaze_pitch=0.0, head_yaw=0.0, head_pitch=0.0, head_roll=0.0))
    assert tl.calibrate(now - 20, now - 19) is not None
    probs = dict.fromkeys(EMOTIONS, 0.05)
    probs["neutral"] = 0.7
    for i in range(int(31 * 20)):  # then looking at the camera, away from Furhat
        tl.push(Observation(t=now - 1 + i / 20, probs=probs, eye_contact=True, gaze_yaw=0.0, gaze_pitch=0.0,
                            head_yaw=0.0, head_pitch=0.0, head_roll=0.0))
    robot = SlowRobot(["I have been working on a robot project lately"])
    behaviour = AdaptiveBehaviour(robot, tl, pause_scale=FAST)

    async def go():
        async with behaviour.listening() as on_partial:
            await robot.listen(on_partial=on_partial)

    asyncio.run(go())
    assert "Smile" in gestures(robot)
    assert any("encourage (looking away)" in what for _, what in behaviour.actions)
