"""End-of-interview report (board box "Final report (affect plot + critique)").

Made from the session log, so it can be rebuilt any time:

    python scripts/make_report.py artifacts/sessions/interview-20261211-120000.json

One self-contained HTML page (no internet, no extra packages): overall scores,
the final feedback, and per question the critique, the scores with what was
measured, the answers, and an affect plot over the time the candidate spoke:

- state strip: the interview state per webcam frame (composed is gray: the
  person's baseline; nervous, confident and tense are coloured);
- eye contact: share of the last 2 s spent looking at Furhat, with the
  50-85 % band that scores best;
- smiling: a tick per frame read as a smile.
"""

from __future__ import annotations

import html
import time
from pathlib import Path

from affect_chat.report.session import load_session

STATE_COLORS = {  # composed = neutral gray; three hues that stay apart for colour-blind readers
    "composed": "#c9c9c9",
    "nervous": "#f47230",
    "confident": "#00b894",
    "tense": "#257de0",
}
STATE_ORDER = ("composed", "nervous", "confident", "tense")

DELIVERY_LABELS = {  # key: (label, how to show the measured value)
    "length": ("Length", lambda d: f"{d['seconds']:.0f} s, {d['words']} words"),
    "pace": ("Pace", lambda d: f"{d['words_per_minute']:.0f} words/min" if d.get("words_per_minute") else "–"),
    "fillers": ("Filler words", lambda d: f"{d['filler_count']} ({d['fillers_per_minute']:.1f}/min)"
                if d.get("fillers_per_minute") is not None else "–"),
    "eye_contact": ("Eye contact", lambda d: _pct(d.get("eye_contact")) + " (best 50–85 %)"),
    "smiling": ("Smiling", lambda d: _pct(d.get("smiling")) + " (best 10–60 %)"),
    "composure": ("Composure", lambda d: _pct(d.get("composure")) + " composed or confident"),
    "head": ("Head steadiness", lambda d: f"{d['head_movement']:.1f}° movement"
             if d.get("head_movement") is not None else "–"),
}
CONTENT_LABELS = {"relevance": "Relevance", "structure": "Structure", "specificity": "Specificity"}

CSS = """
.report { color-scheme: light; --surface-1:#ffffff; --surface-2:#f5f5f4; --text-primary:#191919;
  --text-secondary:#666666; --rule:#e2e2e0; --band:#ebebea;
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--text-primary);
  background: var(--surface-1); max-width: 860px; margin: 0 auto; padding: 32px 20px 64px; }
@media (prefers-color-scheme: dark) { .report { color-scheme: dark; --surface-1:#191919; --surface-2:#232322;
  --text-primary:#efefef; --text-secondary:#9c9c9c; --rule:#383836; --band:#2c2c2a; } }
body { margin: 0; background: var(--surface-1); }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 19px; margin: 0 0 8px; }
.meta, .muted { color: var(--text-secondary); font-size: 13px; }
.tiles { display: flex; gap: 12px; margin: 20px 0; flex-wrap: wrap; }
.tile { background: var(--surface-2); border-radius: 10px; padding: 12px 16px; min-width: 150px; }
.tile .num { font-size: 28px; font-weight: 600; font-variant-numeric: tabular-nums; }
.feedback, .critique { background: var(--surface-2); border-radius: 10px; padding: 12px 16px; margin: 10px 0; }
section.q { border-top: 1px solid var(--rule); padding-top: 22px; margin-top: 26px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; margin: 8px 0; }
td, th { text-align: left; padding: 4px 8px 4px 0; border-bottom: 1px solid var(--rule); vertical-align: top; }
th { color: var(--text-secondary); font-weight: 500; }
td.score { font-variant-numeric: tabular-nums; white-space: nowrap; width: 60px; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
@media (max-width: 700px) { .cols { grid-template-columns: 1fr; } }
details { margin: 8px 0; } summary { cursor: pointer; color: var(--text-secondary); }
.legend { display: flex; gap: 14px; font-size: 13px; color: var(--text-secondary); margin: 6px 0 2px; flex-wrap: wrap; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
svg text { fill: var(--text-secondary); font-size: 11px; }
svg .ink { stroke: var(--text-primary); } svg .inkfill { fill: var(--text-primary); }
svg .band { fill: var(--band); } svg .grid { stroke: var(--rule); }
"""


def _pct(value) -> str:
    return "–" if value is None else f"{value:.0%}"


def _esc(text) -> str:
    return html.escape(str(text or ""))


def _dots(score) -> str:
    return "–" if score is None else f"{score}/5"


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 1) if values else None


# ------------------------------------------------------------------ affect plot

def _runs(frames: list[dict], gap: float = 0.6):
    """Consecutive frames with the same state -> (state, start, end)."""
    runs = []
    for i, f in enumerate(frames):
        nxt = frames[i + 1]["t"] if i + 1 < len(frames) else f["t"] + 0.2
        end = f["t"] + min(nxt - f["t"], gap)
        if runs and runs[-1][0] == f["state"] and f["t"] - runs[-1][2] < 0.05:
            runs[-1][2] = end
        else:
            runs.append([f["state"], f["t"], end])
    return runs


def _rolling_eye(frames: list[dict], window: float = 2.0) -> list[tuple[float, float]]:
    out, lo = [], 0
    for i, f in enumerate(frames):
        while frames[lo]["t"] < f["t"] - window:
            lo += 1
        chunk = frames[lo:i + 1]
        out.append((f["t"], sum(c["eye_contact"] for c in chunk) / len(chunk)))
    return out


def affect_svg(answers: list[dict], width: int = 820) -> str:
    """The affect plot for one question's answers (main + follow-up)."""
    frames = sorted((f for a in answers for f in a.get("frames") or []), key=lambda f: f["t"])
    if len(frames) < 2:
        return '<p class="muted">No webcam frames for this question.</p>'
    t0 = min(a["start"] for a in answers)
    t1 = max(max(a["end"] for a in answers), frames[-1]["t"])
    span = max(t1 - t0, 1.0)
    left, right = 92, width - 12
    x = lambda t: left + (t - t0) / span * (right - left)
    strip_y, strip_h = 20, 22
    eye_y, eye_h = 58, 70
    smile_y, smile_h = 140, 14
    axis_y = 166
    parts = [f'<svg viewBox="0 0 {width} {axis_y + 20}" width="100%" role="img" '
             f'aria-label="Affect while answering">']
    # state strip
    parts.append(f'<text x="0" y="{strip_y + 15}">State</text>')
    for state, a, b in _runs(frames):
        w = max(x(b) - x(a), 1.0)
        parts.append(f'<rect x="{x(a):.1f}" y="{strip_y}" width="{w:.1f}" height="{strip_h}" '
                     f'fill="{STATE_COLORS.get(state, "#999")}"><title>{state}, {a - t0:.1f}–{b - t0:.1f} s'
                     f'</title></rect>')
    # eye contact
    lo, hi = 0.50, 0.85
    ey = lambda v: eye_y + eye_h - v * eye_h
    parts.append(f'<text x="0" y="{eye_y + 34}">Eye contact</text>')
    parts.append(f'<text x="0" y="{eye_y + 48}" style="font-size:10px">best 50–85 %</text>')
    parts.append(f'<rect class="band" x="{left}" y="{ey(hi):.1f}" width="{right - left}" '
                 f'height="{ey(lo) - ey(hi):.1f}"/>')
    for v in (0.0, 1.0):
        parts.append(f'<line class="grid" x1="{left}" x2="{right}" y1="{ey(v):.1f}" y2="{ey(v):.1f}"/>')
        parts.append(f'<text x="{left - 6}" y="{ey(v) + 4:.1f}" text-anchor="end">{v:.0%}</text>')
    points, prev = [], None
    for t, v in _rolling_eye(frames):
        if prev is not None and t - prev > 1.0:  # a gap (Furhat speaking): break the line
            points.append(None)
        points.append((x(t), ey(v)))
        prev = t
    path, pen = [], "M"
    for p in points:
        if p is None:
            pen = "M"
            continue
        path.append(f"{pen}{p[0]:.1f},{p[1]:.1f}")
        pen = "L"
    parts.append(f'<path class="ink" d="{" ".join(path)}" fill="none" stroke-width="2" '
                 f'stroke-linejoin="round" stroke-linecap="round"/>')
    # smiling
    parts.append(f'<text x="0" y="{smile_y + 11}">Smiling</text>')
    for f in frames:
        if f.get("smiling"):
            parts.append(f'<rect class="inkfill" x="{x(f["t"]) - 1:.1f}" y="{smile_y}" width="2" '
                         f'height="{smile_h}" rx="1"/>')
    # time axis and answer boundaries
    step = next(s for s in (5, 10, 15, 30, 60, 120, 300) if span / s <= 8)
    for s in range(0, int(span) + 1, step):
        parts.append(f'<text x="{x(t0 + s):.1f}" y="{axis_y + 12}" text-anchor="middle">{s} s</text>')
    for a in answers[1:]:
        xa = x(a["start"])
        parts.append(f'<line class="ink" x1="{xa:.1f}" x2="{xa:.1f}" y1="{strip_y - 14}" y2="{axis_y - 4}" '
                     f'stroke-dasharray="3 3" stroke-width="1"/>')
        parts.append(f'<text x="{xa + 4:.1f}" y="{strip_y - 6}">follow-up</text>')
    parts.append("</svg>")
    return "".join(parts)


def _state_shares(answers: list[dict]) -> str:
    frames = [f for a in answers for f in a.get("frames") or []]
    if not frames:
        return ""
    n = len(frames)
    items = []
    for state in STATE_ORDER:
        share = sum(f["state"] == state for f in frames) / n
        items.append(f'<span><span class="sw" style="background:{STATE_COLORS[state]}"></span>'
                     f'{state} {share:.0%}</span>')
    return f'<div class="legend">{"".join(items)}</div>'


# --------------------------------------------------------------------- report

def render_report(data: dict) -> str:
    questions = data.get("questions") or []
    started = data.get("started_at") or time.time()
    ended = data.get("ended_at")
    minutes = f"{(ended - started) / 60:.0f} min" if ended else "not finished"
    content_mean = _mean(q.get("content_score") for q in questions)
    delivery_mean = _mean(q.get("delivery_score") for q in questions)
    mode = ("adaptive Furhat" if data.get("adaptive") else "non-adaptive Furhat") + (
        ", webcam" if data.get("webcam") else ", no webcam")
    out = [f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f'<title>Interview report {time.strftime("%Y-%m-%d %H:%M", time.localtime(started))}</title>'
           f"<style>{CSS}</style></head><body><main class=\"report\">",
           "<h1>Interview practice report</h1>",
           f'<div class="meta">{time.strftime("%A %d %B %Y, %H:%M", time.localtime(started))} · {minutes} · '
           f'{_esc(mode)} · {_esc(data.get("model"))}{" · stopped early" if data.get("stopped") else ""}</div>',
           '<div class="tiles">',
           f'<div class="tile"><div class="muted">Questions answered</div><div class="num">{len(questions)}</div></div>',
           f'<div class="tile"><div class="muted">Content (avg, 1–5)</div>'
           f'<div class="num">{content_mean if content_mean is not None else "–"}</div></div>',
           f'<div class="tile"><div class="muted">Delivery (avg, 1–5)</div>'
           f'<div class="num">{delivery_mean if delivery_mean is not None else "–"}</div></div>',
           "</div>"]
    if data.get("feedback"):
        out.append(f'<h2>Furhat\'s feedback</h2><div class="feedback">{_esc(data["feedback"])}</div>')
    if data.get("webcam"):
        out.append('<p class="muted">Webcam values are estimates from an emotion model and gaze tracker, '
                   "not facts about how you felt. Composed means close to your own relaxed baseline.</p>")
    for q in questions:
        out.append(_question_html(q, data))
    if not questions:
        out.append('<p class="muted">No questions were answered in this session.</p>')
    out.append("</main></body></html>")
    return "".join(out)


def _question_html(q: dict, data: dict) -> str:
    content = q.get("content") or {}
    delivery = q.get("delivery") or {}
    scores = delivery.get("scores") or {}
    rows_c = "".join(f'<tr><td>{label}</td><td class="score">{_dots(content.get(key))}</td></tr>'
                     for key, label in CONTENT_LABELS.items())
    if content.get("error"):
        rows_c += f'<tr><td colspan="2" class="muted">No content scores ({_esc(content["error"])})</td></tr>'
    notes = ""
    if content.get("strength") or content.get("improve"):
        notes = (f'<p><b>Strength:</b> {_esc(content.get("strength"))}<br>'
                 f'<b>Improve:</b> {_esc(content.get("improve"))}</p>')
    if content.get("off_topic"):
        notes += '<p class="muted">The answer was judged off topic.</p>'
    rows_d = ""
    for key, (label, show) in DELIVERY_LABELS.items():
        if scores.get(key) is None and key in ("eye_contact", "smiling", "composure", "head") \
                and not data.get("webcam"):
            continue
        try:
            measured = show(delivery)
        except (KeyError, TypeError, ValueError):
            measured = "–"
        rows_d += (f'<tr><td>{label}</td><td class="score">{_dots(scores.get(key))}</td>'
                   f'<td class="muted">{_esc(measured)}</td></tr>')
    answers = q.get("answers") or []
    transcript = "".join(
        f'<p>{"<b>Furhat:</b> " + _esc(a["asked"]) + "<br>" if a.get("followup") else ""}'
        f'<b>You:</b> {_esc(a["text"])} <span class="muted">({a.get("seconds", 0):.0f} s)</span></p>'
        for a in answers)
    plot = ""
    if data.get("webcam"):
        legend = "".join(f'<span><span class="sw" style="background:{STATE_COLORS[s]}"></span>{s}</span>'
                         for s in STATE_ORDER)
        plot = (f"<h3 style='font-size:15px;margin:16px 0 0'>Affect while you answered</h3>"
                f'<div class="legend">{legend}</div>{affect_svg(answers)}'
                f'<div class="muted" style="margin-top:4px">Share of frames:</div>{_state_shares(answers)}')
    critique = f'<div class="critique">{_esc(q["critique"])}</div>' if q.get("critique") else ""
    return (f'<section class="q"><div class="muted">Question {q.get("index", 0) + 1}</div>'
            f'<h2>{_esc(q.get("question"))}</h2>{critique}'
            f'<div class="cols"><div><table><tr><th>Content</th><th>Score</th></tr>{rows_c}</table>{notes}</div>'
            f'<div><table><tr><th>Delivery</th><th>Score</th><th>Measured</th></tr>{rows_d}</table></div></div>'
            f"<details><summary>Your answers</summary>{transcript}</details>{plot}</section>")


def write_report(session_json: Path | str, out: Path | str | None = None) -> Path:
    """Build the HTML report next to the session log (same name, .html)."""
    session_json = Path(session_json)
    out = Path(out) if out is not None else session_json.with_suffix(".html")
    out.write_text(render_report(load_session(session_json)), encoding="utf-8")
    return out


__all__ = ["affect_svg", "render_report", "write_report"]
