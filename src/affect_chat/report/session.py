"""Session log (board box "Session log (JSON)").

One JSON file per interview, written by `Interview` after each question and at
the end, so a crash still leaves what happened so far. Default folder:
``artifacts/sessions/`` (gitignored). Layout (``version`` 1):

    started_at, ended_at       epoch seconds (time.time())
    stopped                    the candidate said "stop"
    adaptive, webcam, model    how the session ran
    calibration                silent and talking baseline (perception/timeline.py)
    warmup                     the warm-up answer (not scored)
    questions[]                index, question, critique, delivery_score, content_score,
      answers[]                asked, text, followup, start, end, seconds, words, style,
                               summary (webcam summary), frames[] (t, state, smiling,
                               eye_contact, happy, head_yaw, head_pitch; <= 5 per second)
      delivery                 measurements + scores (scoring/rubric.py)
      content                  LLM content scores, fillers, strength, improve (scoring/content.py)
    feedback                   the final spoken feedback
    style_changes[]            when Furhat's style changed (adaptive only)
    transcript[]               everything said, in order
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path


def _clean(value):
    """JSON without NaN/inf (they are not valid JSON) and with plain types."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def session_path(folder: Path | str, started_at: float) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(started_at))
    return Path(folder) / f"interview-{stamp}.json"


def save_session(data: dict, folder: Path | str, path: Path | None = None) -> Path:
    """Write the log (to ``path`` if given, else a new timestamped file in ``folder``)."""
    path = Path(path) if path is not None else session_path(folder, data.get("started_at") or time.time())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_clean(data), indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def load_session(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
