"""The shared state between perception and the dialogue (board box "AffectTimeline").

The perception thread pushes one `Observation` per processed webcam frame. The
dialogue asks for a `Summary` over any time window, typically one answer:

    summary = timeline.summary(heard.speech_started_at, heard.speech_ended_at)

Smoothing works like Tea's SlidingWindow: emotion probabilities are averaged
over the window and the most likely emotion wins; eye contact is the share of
frames with eye contact; angles are averaged. Times are ``time.time()``, the
same clock as the robot's `Heard` times. Thread-safe.

Calibration
-----------
Everyone's resting face and seating position differ, and the model reads some
neutral faces as sad. ``calibrate(start, end)`` records a few seconds of the
person relaxed and looking at Furhat as their baseline. After that:

- the interview state comes from how far an emotion rises *above the baseline*
  (at least ``shift_margin``), not from the raw probability;
- eye contact means gaze within ``eye_contact_deg`` of the baseline gaze (where
  Furhat is), not of the camera;
- gaze and head angles are reported relative to the baseline;
- eye contact also counts towards the state: someone who looks away from Furhat
  for most of the window (eye contact below ``low_eye_contact``) reads as
  nervous even with a neutral face, and a smile without eye contact is not
  taken as confident (it becomes composed). People in an interview mostly keep
  a neutral face, so gaze is often the clearer signal.

Talking baseline
----------------
The silent baseline has a closed mouth, but answers are spoken. The emotion
head was trained on still photos (FER2013), where an open mouth mostly means
laughing, surprise or fear, so just talking raises "happy" (and "surprise")
above a silent baseline: everyone read as smiling and confident while
speaking. ``calibrate_speaking(start, end)`` records the person's face while
they talk normally (the interview's warm-up answer). Summaries made with
``speaking=True`` (answers, and the live state while the person talks) then
compare against that, so only what changes *beyond normal talking* counts.
Gaze and eye contact keep the silent baseline (where Furhat is).

Before calibration, the raw rules apply (confidence threshold, gaze at camera),
and eye contact does not change the state: measured against the camera instead
of Furhat it is too low for everyone.
"""

from __future__ import annotations

import math
import threading
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, dataclass, field, replace

from affect_chat.perception.affect import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    EMOTION_TO_STATE,
    EMOTIONS,
    AffectState,
    to_state,
)

SMOOTHING_SECONDS = 2.0  # Tea's WINDOW, within the spec's 1-2 s
DEFAULT_SHIFT_MARGIN = 0.15  # nervous / tense emotions must rise 15 points above baseline
# Happy has its own margin, set from scripts/emotion_check.py (Tea and Daniel, 10 Dec),
# happy in points above the talking baseline: neutral talking +8 for both, a smile while
# talking +27 (Tea) and +47 (Daniel). 12 separates the two. (A first test gave Daniel's
# smile only +5 and the margin was 4, but then neutral talking read as smiling.)
DEFAULT_HAPPY_MARGIN = 0.12
# The gaze model reports much smaller angles than the real ones (in the first
# test, looking ~45 degrees away read as ~10), so the tolerance is small.
DEFAULT_EYE_CONTACT_DEG = 6.0  # 4 was too strict: only staring counted (10 Dec)
# First guess: looking at Furhat less than 40 % of the window counts as avoiding the gaze.
DEFAULT_LOW_EYE_CONTACT = 0.25  # was 0.4: only clear avoidance should count (10 Dec)
MIN_GAZE_FRAMES = 3  # fewer frames than this: too little to judge the gaze
MIN_CALIBRATION_FRAMES = 8


@dataclass(frozen=True)
class Observation:
    """Perception output for one webcam frame (the largest face in it)."""

    t: float  # when the frame was captured, time.time()
    probs: dict[str, float]  # probability per emotion
    eye_contact: bool  # gaze within 10 degrees of the camera (Tea's raw rule)
    gaze_yaw: float
    gaze_pitch: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    latency: float = 0.0  # seconds from frame capture to this observation
    box: tuple[int, int, int, int] | None = None  # face position in the frame

    @property
    def emotion(self) -> str:
        return max(self.probs, key=self.probs.get)


@dataclass(frozen=True)
class Calibration:
    """The person's baseline: relaxed face, looking at Furhat."""

    probs: dict[str, float]
    gaze_yaw: float
    gaze_pitch: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    frames: int
    start: float
    end: float
    gaze_jitter: float = math.nan  # spread (std, degrees) of the gaze reading while still
    speaking_probs: dict[str, float] | None = None  # emotion baseline while talking normally
    speaking_frames: int = 0

    def describe(self) -> str:
        top = max(self.probs, key=self.probs.get)
        return (f"baseline {top} {self.probs[top]:.0%}, gaze {self.gaze_yaw:.0f}/{self.gaze_pitch:.0f} deg "
                f"(jitter {self.gaze_jitter:.1f} deg), {self.frames} frames")

    def describe_speaking(self) -> str:
        if self.speaking_probs is None:
            return "no talking baseline"
        silent, talking = self.probs, self.speaking_probs
        moved = ", ".join(f"{e} {talking[e] - silent[e]:+.0%}" for e in ("happy", "surprise", "fear", "neutral"))
        return f"talking baseline from {self.speaking_frames} frames; talking vs silent: {moved}"


@dataclass
class Summary:
    """Smoothed perception over a time window."""

    emotion: str  # most likely emotion after averaging the probabilities (raw)
    confidence: float  # its averaged probability (raw)
    state: AffectState  # interview state (see module docstring)
    probs: dict[str, float]
    state_shares: dict[str, float]  # share of frames per interview state
    eye_contact_ratio: float
    gaze_yaw: float  # relative to the baseline once calibrated
    gaze_pitch: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    frames: int
    start: float
    end: float
    calibrated: bool = False
    shift_emotion: str | None = None  # calibrated: the emotion that rose most above baseline
    shift: float | None = None  # ... and by how much (probability points)
    looking_away: bool = False  # calibrated: eye contact below low_eye_contact, counted in `state`
    smile_share: float = 0.0  # share of frames with a smile (happy above baseline + happy_margin)

    def as_dict(self) -> dict:
        data = asdict(self)
        data["state"] = str(self.state)
        return data

    def describe(self) -> str:
        """One readable line, e.g. for the terminal."""
        if self.calibrated:
            why = f"{self.shift_emotion} {self.shift:+.0%} vs baseline"
        else:
            why = f"{self.emotion} {self.confidence:.0%}, not calibrated"
        if self.looking_away:
            why += ", looking away"
        return (f"{self.state} ({why}), smiled {self.smile_share:.0%}, "
                f"eye contact {self.eye_contact_ratio:.0%}, {self.frames} frames")


def _nanmean(values: list[float]) -> float:
    real = [v for v in values if v is not None and not math.isnan(v)]
    return sum(real) / len(real) if real else math.nan


def _nanstd(values: list[float]) -> float:
    real = [v for v in values if v is not None and not math.isnan(v)]
    if len(real) < 2:
        return math.nan
    mean = sum(real) / len(real)
    return math.sqrt(sum((v - mean) ** 2 for v in real) / (len(real) - 1))


@dataclass
class PerceptionTimeline:
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD  # raw rule, before calibration
    shift_margin: float = DEFAULT_SHIFT_MARGIN  # calibrated rule (all emotions but happy)
    happy_margin: float = DEFAULT_HAPPY_MARGIN  # calibrated rule for happy
    eye_contact_deg: float = DEFAULT_EYE_CONTACT_DEG  # calibrated rule
    low_eye_contact: float = DEFAULT_LOW_EYE_CONTACT  # calibrated rule: below this = looking away
    max_age: float = 3600.0  # forget observations older than this (seconds)
    calibration: Calibration | None = None
    _obs: list[Observation] = field(default_factory=list, repr=False)
    _times: list[float] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ------------------------------------------------------------ perception side

    def push(self, obs: Observation) -> None:
        with self._lock:
            index = bisect_right(self._times, obs.t)
            self._obs.insert(index, obs)
            self._times.insert(index, obs.t)
            cutoff = bisect_left(self._times, self._times[-1] - self.max_age)
            if cutoff:
                del self._obs[:cutoff]
                del self._times[:cutoff]

    # ------------------------------------------------------------- calibration

    def calibrate(self, start: float, end: float | None = None,
                  min_frames: int = MIN_CALIBRATION_FRAMES) -> Calibration | None:
        """Use this window as the person's baseline. Returns None (and keeps any
        earlier calibration) if fewer than ``min_frames`` faces were seen."""
        frames = self.window(start, end)
        if len(frames) < min_frames:
            return None
        n = len(frames)
        self.calibration = Calibration(
            probs={e: sum(f.probs.get(e, 0.0) for f in frames) / n for e in EMOTIONS},
            gaze_yaw=_nanmean([f.gaze_yaw for f in frames]),
            gaze_pitch=_nanmean([f.gaze_pitch for f in frames]),
            head_yaw=_nanmean([f.head_yaw for f in frames]),
            head_pitch=_nanmean([f.head_pitch for f in frames]),
            head_roll=_nanmean([f.head_roll for f in frames]),
            frames=n,
            start=frames[0].t,
            end=frames[-1].t,
            gaze_jitter=max(_nanstd([f.gaze_yaw for f in frames]), _nanstd([f.gaze_pitch for f in frames])),
        )
        return self.calibration

    def calibrate_speaking(self, start: float, end: float | None = None,
                           min_frames: int = MIN_CALIBRATION_FRAMES) -> Calibration | None:
        """Use this window (the person talking normally) as the emotion baseline for
        ``speaking=True`` summaries. Needs the silent calibration first; returns None
        (and changes nothing) without it or with fewer than ``min_frames`` faces."""
        frames = self.window(start, end)
        if self.calibration is None or len(frames) < min_frames:
            return None
        n = len(frames)
        self.calibration = replace(
            self.calibration,
            speaking_probs={e: sum(f.probs.get(e, 0.0) for f in frames) / n for e in EMOTIONS},
            speaking_frames=n,
        )
        return self.calibration

    def _base(self, speaking: bool) -> dict[str, float] | None:
        """The emotion baseline to compare with (None before calibration)."""
        cal = self.calibration
        if cal is None:
            return None
        if speaking and cal.speaking_probs is not None:
            return cal.speaking_probs
        return cal.probs

    def jitter_warning(self) -> str | None:
        """A note if the gaze reading is too unsteady for the eye-contact tolerance."""
        cal = self.calibration
        if cal is None or math.isnan(cal.gaze_jitter) or cal.gaze_jitter < self.eye_contact_deg / 2:
            return None
        return (f"gaze jitter {cal.gaze_jitter:.1f} deg is large for a {self.eye_contact_deg:g} deg tolerance: "
                "eye contact may flicker while looking at Furhat. Sit still during calibration, "
                "or raise --eye-contact-deg.")

    def reset_calibration(self) -> None:
        self.calibration = None

    def _shift(self, probs: dict[str, float], base: dict[str, float]) -> tuple[str, float]:
        """The non-neutral emotion that rose most above the baseline."""
        deltas = {e: probs.get(e, 0.0) - base.get(e, 0.0) for e in EMOTIONS if e != "neutral"}
        emotion = max(deltas, key=deltas.get)
        return emotion, deltas[emotion]

    def _margin(self, emotion: str) -> float:
        return self.happy_margin if emotion == "happy" else self.shift_margin

    def _state(self, probs: dict[str, float], base: dict[str, float] | None) -> AffectState:
        if base is None:
            emotion = max(probs, key=probs.get)
            return to_state(emotion, probs[emotion], self.threshold)
        risen = {e: probs.get(e, 0.0) - base.get(e, 0.0) for e in EMOTIONS if e != "neutral"}
        risen = {e: d for e, d in risen.items() if d >= self._margin(e)}
        if not risen:
            return AffectState.COMPOSED
        return EMOTION_TO_STATE[max(risen, key=risen.get)]

    def _smiling(self, probs: dict[str, float], base: dict[str, float] | None) -> bool:
        if base is None:
            return max(probs, key=probs.get) == "happy" and probs["happy"] >= self.threshold
        return probs.get("happy", 0.0) - base.get("happy", 0.0) >= self.happy_margin

    def _with_gaze(self, state: AffectState, eye_contact_ratio: float, frames: int) -> tuple[AffectState, bool]:
        """Let eye contact change the emotion-based state (calibrated only, see module docstring)."""
        if self.calibration is None or frames < MIN_GAZE_FRAMES or eye_contact_ratio >= self.low_eye_contact:
            return state, False
        if state is AffectState.COMPOSED:
            return AffectState.NERVOUS, True
        if state is AffectState.CONFIDENT:
            return AffectState.COMPOSED, True
        return state, True  # nervous / tense: looking away fits, keep it

    def _eye_contact(self, obs: Observation) -> bool:
        cal = self.calibration
        if cal is None or math.isnan(cal.gaze_yaw) or math.isnan(cal.gaze_pitch):
            return obs.eye_contact
        return (abs(obs.gaze_yaw - cal.gaze_yaw) < self.eye_contact_deg
                and abs(obs.gaze_pitch - cal.gaze_pitch) < self.eye_contact_deg)

    # -------------------------------------------------------------- dialogue side

    def window(self, start: float, end: float | None = None) -> list[Observation]:
        with self._lock:
            lo = bisect_left(self._times, start)
            hi = len(self._times) if end is None else bisect_right(self._times, end)
            return self._obs[lo:hi]

    def summary(self, start: float, end: float | None = None, speaking: bool = False) -> Summary | None:
        """Smoothed perception between two times, or None if no face was seen.
        ``speaking``: the person was talking, compare with the talking baseline."""
        frames = self.window(start, end)
        if not frames:
            return None
        n = len(frames)
        cal = self.calibration
        probs = {e: sum(f.probs.get(e, 0.0) for f in frames) / n for e in EMOTIONS}
        emotion = max(probs, key=probs.get)
        base = self._base(speaking)
        states = Counter(self._state(f.probs, base) for f in frames)
        offset = cal or Calibration({}, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0)

        def rel(value: float, base: float) -> float:
            return value - base if not math.isnan(base) else value

        shift_emotion, shift = self._shift(probs, base) if cal else (None, None)
        eye_contact_ratio = sum(self._eye_contact(f) for f in frames) / n
        state, looking_away = self._with_gaze(self._state(probs, base), eye_contact_ratio, n)
        return Summary(
            emotion=emotion,
            confidence=probs[emotion],
            state=state,
            probs={e: round(p, 4) for e, p in probs.items()},
            state_shares={str(s): round(states[s] / n, 3) for s in AffectState},
            eye_contact_ratio=eye_contact_ratio,
            gaze_yaw=rel(_nanmean([f.gaze_yaw for f in frames]), offset.gaze_yaw),
            gaze_pitch=rel(_nanmean([f.gaze_pitch for f in frames]), offset.gaze_pitch),
            head_yaw=rel(_nanmean([f.head_yaw for f in frames]), offset.head_yaw),
            head_pitch=rel(_nanmean([f.head_pitch for f in frames]), offset.head_pitch),
            head_roll=rel(_nanmean([f.head_roll for f in frames]), offset.head_roll),
            frames=n,
            start=frames[0].t,
            end=frames[-1].t,
            calibrated=cal is not None,
            shift_emotion=shift_emotion,
            shift=round(shift, 4) if shift is not None else None,
            looking_away=looking_away,
            smile_share=round(sum(self._smiling(f.probs, base) for f in frames) / n, 3),
        )

    def frame_details(self, start: float, end: float | None = None, speaking: bool = False,
                      max_rate: float = 5.0) -> list[dict]:
        """Per-frame readings for the session log and the report's affect plot:
        time, state, smiling, eye contact and head angles (relative to the
        baseline once calibrated). At most ``max_rate`` frames per second."""
        base = self._base(speaking)
        cal = self.calibration
        out: list[dict] = []
        last = -math.inf
        for f in self.window(start, end):
            if f.t - last < 1.0 / max_rate:
                continue
            last = f.t
            yaw, pitch = f.head_yaw, f.head_pitch
            if cal is not None:
                yaw = yaw - cal.head_yaw if not math.isnan(cal.head_yaw) else yaw
                pitch = pitch - cal.head_pitch if not math.isnan(cal.head_pitch) else pitch
            out.append({
                "t": round(f.t, 3),
                "state": str(self._state(f.probs, base)),
                "smiling": self._smiling(f.probs, base),
                "eye_contact": self._eye_contact(f),
                "happy": round(f.probs.get("happy", 0.0), 3),
                "head_yaw": None if math.isnan(yaw) else round(yaw, 2),
                "head_pitch": None if math.isnan(pitch) else round(pitch, 2),
            })
        return out

    def current(self, seconds: float = SMOOTHING_SECONDS, now: float | None = None,
                speaking: bool = False) -> Summary | None:
        """Smoothed perception over the last few seconds (Tea's sliding window)."""
        now = time.time() if now is None else now
        return self.summary(now - seconds, now, speaking=speaking)

    def latencies(self) -> list[float]:
        with self._lock:
            return [o.latency for o in self._obs]

    def __len__(self) -> int:
        return len(self._times)
