"""Session log and end-of-interview report.

Board boxes: Session log (JSON) -> Final report (affect plot + critique).
`session`: the JSON log `Interview` writes; `html`: the report made from it.
"""

from affect_chat.report.html import render_report, write_report
from affect_chat.report.session import load_session, save_session

__all__ = ["load_session", "render_report", "save_session", "write_report"]
