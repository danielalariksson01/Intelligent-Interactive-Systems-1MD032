"""Scoring + critique after each question (board box "Scoring + critique").

`rubric`: delivery scores measured in Python (length, pace, fillers, eye
contact, smiling, composure, head movement). `content`: content scores from a
one-off LLM JSON call (relevance, structure, specificity, off-topic, fillers).
The spoken critique itself is written by the interview's chat model
(`dialogue/interview.py`, state ``critique``).
"""

from affect_chat.scoring.content import Content, assess_prompt, parse_content
from affect_chat.scoring.rubric import Delivery, add_fillers, band_score, count_fillers, mean_score, measure

__all__ = ["Content", "Delivery", "add_fillers", "assess_prompt", "band_score", "count_fillers", "mean_score",
           "measure", "parse_content"]
