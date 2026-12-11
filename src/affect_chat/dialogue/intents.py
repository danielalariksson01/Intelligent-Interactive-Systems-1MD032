"""Recognise the few things a candidate may say *about* the interview instead of
answering: asking Furhat to repeat the question, or asking to stop.

Only short utterances count, so an answer that merely contains the words
("I had to stop the project", "we repeated the test") is not mistaken for one.
"""

from __future__ import annotations

import re

MAX_INTENT_WORDS = 10

_REPEAT = re.compile(
    r"\b(repeat|say (that|it|the question) again|pardon|come again|"
    r"(didn'?t|did not) (catch|hear|get|understand) (that|it|the question)|what was the question)\b",
    re.IGNORECASE,
)
_STOP = re.compile(
    r"^\W*(please\W+)?((can|could) we\W+|i(?: want| would like|'d like) to\W+|let'?s\W+)?"
    r"(stop|quit|end|finish)(\W+(here|now|the interview|this interview|the session|please))*\W*$",
    re.IGNORECASE,
)


def _words(text: str) -> int:
    return len(re.findall(r"[\w']+", text))


def wants_repeat(text: str) -> bool:
    return _words(text) <= MAX_INTENT_WORDS and bool(_REPEAT.search(text))


def wants_stop(text: str) -> bool:
    return _words(text) <= MAX_INTENT_WORDS and bool(_STOP.search(text.strip()))
