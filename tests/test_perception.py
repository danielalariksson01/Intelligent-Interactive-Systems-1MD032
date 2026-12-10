"""Perception logic with stand-in models (no torch, webcam or downloads needed)."""

import asyncio
import math
import time
from types import SimpleNamespace

from affect_chat.dialogue import FreeChat, run_dialogue
from affect_chat.perception import (
    EMOTIONS,
    AffectState,
    Observation,
    Perception,
    PerceptionTimeline,
    to_state,
)
from affect_chat.robot import ScriptedRobot


def probs(**given: float) -> dict[str, float]:
    p = dict.fromkeys(EMOTIONS, 0.0)
    p.update(given)
    rest = (1.0 - sum(given.values())) / (len(EMOTIONS) - len(given))
    return {e: (v if e in given else rest) for e, v in p.items()}


def obs(t: float, eye_contact: bool = True, head_yaw: float = 0.0, gaze_yaw: float = 1.0,
        **emotion: float) -> Observation:
    return Observation(t=t, probs=probs(**emotion), eye_contact=eye_contact, gaze_yaw=gaze_yaw, gaze_pitch=2.0,
                       head_yaw=head_yaw, head_pitch=0.0, head_roll=0.0, latency=0.1)


# ------------------------------------------------------------------ states


def test_emotion_to_interview_state() -> None:
    assert to_state("fear", 0.9) is AffectState.NERVOUS
    assert to_state("surprise", 0.9) is AffectState.NERVOUS
    assert to_state("neutral", 0.9) is AffectState.COMPOSED
    assert to_state("happy", 0.9) is AffectState.CONFIDENT
    assert to_state("disgust", 0.9) is AffectState.TENSE
    assert to_state("fear", 0.2) is AffectState.COMPOSED  # unsure -> composed


# ------------------------------------------------------------------ timeline


def test_summary_averages_probabilities_and_cues() -> None:
    tl = PerceptionTimeline()
    tl.push(obs(10.0, fear=0.9))
    tl.push(obs(10.5, fear=0.7, eye_contact=False))
    tl.push(obs(11.0, happy=0.6, head_yaw=math.nan))
    s = tl.summary(10.0, 11.0)
    assert s.emotion == "fear" and s.state is AffectState.NERVOUS
    assert abs(s.confidence - (0.9 + 0.7 + 0.4 / 6) / 3) < 1e-6
    assert abs(s.eye_contact_ratio - 2 / 3) < 1e-9
    assert s.head_yaw == 0.0  # NaN frames are skipped, not averaged in
    assert s.state_shares["nervous"] == round(2 / 3, 3) and s.state_shares["confident"] == round(1 / 3, 3)
    assert s.frames == 3 and "nervous" in s.describe()


def test_window_bounds_and_out_of_order_push() -> None:
    tl = PerceptionTimeline()
    for t in (3.0, 1.0, 2.0, 5.0):
        tl.push(obs(t, neutral=0.9))
    assert [o.t for o in tl.window(1.5, 3.0)] == [2.0, 3.0]
    assert tl.summary(3.5, 4.5) is None  # no face seen in that window
    assert tl.current(seconds=2.0, now=5.0).frames == 2  # 3.0 and 5.0


def test_empty_timeline_is_still_the_shared_one() -> None:
    # Regression: an empty timeline is "falsy" (len 0) and was silently replaced.
    tl = PerceptionTimeline()
    assert Perception(tl).timeline is tl


# ------------------------------------------------------------- calibration


def calibrated_timeline(**baseline_emotion: float) -> PerceptionTimeline:
    """10 baseline frames at t=0..0.9 looking 14 degrees to the side (at Furhat)."""
    tl = PerceptionTimeline()
    for i in range(10):
        tl.push(obs(i * 0.1, eye_contact=False, gaze_yaw=-14.0, head_yaw=6.0, **baseline_emotion))
    assert tl.calibrate(0.0, 1.0) is not None
    return tl


def test_resting_face_read_as_sad_stays_composed_after_calibration() -> None:
    tl = calibrated_timeline(sad=0.43)
    for i in range(10):
        tl.push(obs(10 + i * 0.1, gaze_yaw=-14.0, sad=0.45))
    s = tl.summary(10, 11)
    assert s.emotion == "sad"  # the raw label is still sad ...
    assert s.calibrated and s.state is AffectState.COMPOSED  # ... but it is the person's normal face
    assert "vs baseline" in s.describe()

    uncalibrated = PerceptionTimeline()
    for o in tl.window(10, 11):
        uncalibrated.push(o)
    assert uncalibrated.summary(10, 11).state is AffectState.NERVOUS  # what happened before


def test_clear_rise_above_baseline_changes_state() -> None:
    tl = calibrated_timeline(sad=0.43)
    for i in range(10):
        tl.push(obs(20 + i * 0.1, gaze_yaw=-14.0, happy=0.45, sad=0.2))  # smiling at Furhat: happy rises
    s = tl.summary(20, 21)
    assert s.state is AffectState.CONFIDENT and s.shift_emotion == "happy" and s.shift > 0.3


def test_eye_contact_and_head_relative_to_baseline() -> None:
    tl = calibrated_timeline(neutral=0.6)
    tl.push(obs(30.0, eye_contact=False, gaze_yaw=-14.0, head_yaw=6.0, neutral=0.6))  # looking at Furhat
    tl.push(obs(30.1, eye_contact=True, gaze_yaw=1.0, head_yaw=6.0, neutral=0.6))  # looking at the camera
    s = tl.summary(30.0, 30.1)
    assert s.eye_contact_ratio == 0.5  # Furhat counts, the camera does not
    assert abs(s.head_yaw) < 1e-9 and abs(s.gaze_yaw - 7.5) < 1e-9  # relative to the baseline


def test_looking_away_counts_towards_the_state() -> None:
    tl = calibrated_timeline(neutral=0.6)
    for i in range(10):  # neutral face, looking at the camera instead of Furhat
        tl.push(obs(40 + i * 0.1, gaze_yaw=1.0, neutral=0.6))
    s = tl.summary(40, 41)
    assert s.state is AffectState.NERVOUS and s.looking_away and "looking away" in s.describe()
    for i in range(10):  # smiling but not looking at Furhat: not confident
        tl.push(obs(60 + i * 0.1, gaze_yaw=1.0, happy=0.45))
    assert tl.summary(60, 61).state is AffectState.COMPOSED
    for i in range(10):  # neutral and looking at Furhat: composed
        tl.push(obs(80 + i * 0.1, gaze_yaw=-14.0, neutral=0.6))
    s = tl.summary(80, 81)
    assert s.state is AffectState.COMPOSED and not s.looking_away


def test_eye_contact_does_not_change_the_state_before_calibration() -> None:
    tl = PerceptionTimeline()
    for i in range(10):
        tl.push(obs(i * 0.1, eye_contact=False, neutral=0.9))
    s = tl.summary(0, 1)
    assert s.state is AffectState.COMPOSED and not s.looking_away


def test_talking_alone_is_not_a_smile_with_a_talking_baseline() -> None:
    tl = calibrated_timeline(neutral=0.6, happy=0.05)  # silent, mouth closed
    for i in range(10):  # talking normally: the open mouth lifts "happy" by 20 points (Daniel, 10 Dec)
        tl.push(obs(100 + i * 0.1, gaze_yaw=-14.0, neutral=0.4, happy=0.25))
    silent_rule = tl.summary(100, 101)
    assert silent_rule.state is AffectState.CONFIDENT and silent_rule.smile_share == 1.0  # the old problem
    assert tl.calibrate_speaking(100, 101) is not None
    talking = tl.summary(100, 101, speaking=True)
    assert talking.state is AffectState.COMPOSED and talking.smile_share == 0.0
    assert "talking vs silent: happy +20%" in tl.calibration.describe_speaking()
    for i in range(10):  # smiling while talking: happy rises beyond normal talking
        tl.push(obs(110 + i * 0.1, gaze_yaw=-14.0, neutral=0.2, happy=0.5))
    smiling = tl.summary(110, 111, speaking=True)
    assert smiling.state is AffectState.CONFIDENT and smiling.smile_share == 1.0


def test_talking_baseline_needs_the_silent_one_first() -> None:
    tl = PerceptionTimeline()
    for i in range(10):
        tl.push(obs(i * 0.1, neutral=0.6))
    assert tl.calibrate_speaking(0, 1) is None and tl.calibration is None


def test_calibration_needs_enough_frames() -> None:
    tl = calibrated_timeline(neutral=0.6)
    before = tl.calibration
    tl.push(obs(50.0, fear=0.9))
    assert tl.calibrate(49.0, 51.0) is None and tl.calibration is before


# ------------------------------------------------------------- runner thread


class FakeCamera:
    def __init__(self) -> None:
        self.released = False

    def read(self):
        time.sleep(0.01)
        return True, "frame"

    def release(self) -> None:
        self.released = True


class FakeFinder:
    def __init__(self) -> None:
        self.calls = 0

    def largest(self, frame):
        self.calls += 1
        if self.calls % 3 == 0:
            return None  # every third frame: no face
        return SimpleNamespace(image="face", box=(1, 2, 3, 4), landmarks=None)


class FakeClassifier:
    def __init__(self, fail_every: int = 0) -> None:
        self.calls, self.fail_every = 0, fail_every

    def predict(self, faces):
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            raise RuntimeError("bad frame")
        return [probs(happy=0.8)]


class FakeCues:
    def analyze(self, frame, face):
        return {"gaze_yaw": 0.0, "gaze_pitch": 0.0, "eye_contact": True,
                "head_yaw": 0.0, "head_pitch": 0.0, "head_roll": 0.0}


def test_runner_fills_the_timeline_and_survives_bad_frames() -> None:
    tl, cam = PerceptionTimeline(), FakeCamera()
    with Perception(tl, face_finder=FakeFinder(), classifier=FakeClassifier(fail_every=5),
                    cue_analyzer=FakeCues(), camera=cam) as perception:
        time.sleep(0.3)
        assert perception.running
    assert cam.released and not perception.running
    assert len(tl) > 5 and perception.errors > 0
    assert perception.frames_with_face == len(tl)
    summary = tl.current(seconds=5.0)
    assert summary.state is AffectState.CONFIDENT and summary.frames == len(tl)
    assert tl.window(0)[0].box == (1, 2, 3, 4)
    stats = perception.stats()
    assert stats["share_within_500ms"] == 1.0 and stats["frames_read"] >= len(tl)


# ------------------------------------------------------------ chat hook


class EchoModel:
    async def reply(self, user_text: str) -> str:
        return "Okay."


def test_free_chat_records_affect_per_utterance(capsys) -> None:
    tl = calibrated_timeline(neutral=0.6)  # already calibrated: no calibration step
    now = time.time()
    for i in range(-10, 200):  # nervous for the whole chat
        tl.push(obs(now + i * 0.1, fear=0.8, eye_contact=i % 2 == 0))
    chat = FreeChat(EchoModel(), echo=False, perception=tl)
    asyncio.run(run_dialogue(chat, ScriptedRobot(["I am a bit nervous today", "goodbye"])))
    entry = chat.affect_log[0]
    assert entry["text"] == "I am a bit nervous today"
    assert entry["perception"]["state"] == "nervous" and entry["perception"]["emotion"] == "fear"
    assert "seemed: nervous" in capsys.readouterr().out


def test_free_chat_without_a_face(capsys) -> None:
    chat = FreeChat(EchoModel(), echo=False, perception=PerceptionTimeline(), calibration_seconds=0.05)
    robot = ScriptedRobot(["hello", "goodbye"])
    asyncio.run(run_dialogue(chat, robot))
    assert chat.affect_log[0]["perception"] is None
    out = capsys.readouterr().out
    assert "no face seen" in out and "too few face frames" in out
    assert any("couldn't quite see your face" in s for s in robot.said())


def test_free_chat_calibrates_first(capsys) -> None:
    tl = PerceptionTimeline()
    now = time.time()
    for i in range(400):  # a relaxed face for the next 8 s, 50 frames a second
        tl.push(obs(now + i * 0.02, gaze_yaw=-10.0, sad=0.4))
    chat = FreeChat(EchoModel(), echo=False, perception=tl, calibration_seconds=0.3)
    robot = ScriptedRobot(["hello", "goodbye"])
    asyncio.run(run_dialogue(chat, robot))
    assert chat.trace[:3] == ["greet", "calibrate", "listen"]
    assert tl.calibration is not None and abs(tl.calibration.gaze_yaw + 10.0) < 1e-9
    assert "look at my face" in robot.said()[0]
    assert chat.affect_log[0]["perception"]["state"] == "composed"
    assert "calibration: baseline sad" in capsys.readouterr().out


def test_eye_contact_tolerance() -> None:
    tl = calibrated_timeline(neutral=0.6)  # baseline gaze -14 degrees
    tl.push(obs(40.0, gaze_yaw=-9.0, neutral=0.6))  # 5 degrees off: Furhat's face area, counts (6 deg)
    tl.push(obs(40.1, gaze_yaw=-6.0, neutral=0.6))  # 8 degrees off: e.g. the edge of the screen
    assert tl.eye_contact_deg == 6.0
    assert tl.summary(40.0, 40.1).eye_contact_ratio == 0.5
    tl.eye_contact_deg = 4.0  # the earlier, too strict tolerance counts neither
    assert tl.summary(40.0, 40.1).eye_contact_ratio == 0.0


def test_natural_smile_counts_as_confident() -> None:
    # emotion_check.py (10 Dec): a natural smile +27 to +51 points, neutral talking drifts up to +8.
    tl = calibrated_timeline(sad=0.29, happy=0.03)
    for i in range(10):
        tl.push(obs(60 + i * 0.1, gaze_yaw=-14.0, sad=0.11, happy=0.30))  # +27 points: a natural smile
    s = tl.summary(60, 61)
    assert s.state is AffectState.CONFIDENT and s.smile_share == 1.0
    for i in range(10):
        tl.push(obs(70 + i * 0.1, gaze_yaw=-14.0, sad=0.25, happy=0.11))  # +8 points: drift, not a smile
    s = tl.summary(70, 71)
    assert s.state is AffectState.COMPOSED and s.smile_share == 0.0


def test_negative_emotions_still_need_a_clear_rise() -> None:
    tl = calibrated_timeline(sad=0.42, fear=0.05)
    for i in range(10):
        tl.push(obs(80 + i * 0.1, gaze_yaw=-14.0, sad=0.42, fear=0.12))  # fear +7 points: not enough for nervous
    assert tl.summary(80, 81).state is AffectState.COMPOSED


def test_only_clear_avoidance_counts_as_looking_away() -> None:
    tl = calibrated_timeline(neutral=0.6)  # baseline gaze -14 degrees
    for i in range(10):  # 3 of 10 frames at Furhat: 30 % eye contact
        tl.push(obs(90 + i * 0.1, gaze_yaw=-14.0 if i < 3 else 10.0, neutral=0.6))
    s = tl.summary(90, 91)
    assert s.eye_contact_ratio == 0.3 and not s.looking_away and s.state is AffectState.COMPOSED


def test_jitter_warning() -> None:
    steady = calibrated_timeline(neutral=0.6)
    assert steady.calibration.gaze_jitter == 0.0 and steady.jitter_warning() is None
    shaky = PerceptionTimeline()
    for i in range(10):
        shaky.push(obs(i * 0.1, gaze_yaw=-14.0 + (4.0 if i % 2 else -4.0), neutral=0.6))
    shaky.calibrate(0.0, 1.0)
    assert shaky.calibration.gaze_jitter > 4.0
    assert "flicker" in shaky.jitter_warning()
    assert "jitter" in shaky.calibration.describe()
