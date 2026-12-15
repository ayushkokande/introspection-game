"""Loose answer reader: the strict boxed reader first, then a stated final answer when there is no box.

The strict reader (``introspect.tasks.read_key``) only accepts the last ``\\boxed{...}``. Small models at high
temperature often end with "the correct answer is C" or "Final Answer: D" and no box, which the strict reader counts
as unreadable (wrong, and agreeing with nobody). This reader recovers those.

Rules, fixed before scoring any evaluation answer (developed on training-question samples only):

- A readable box wins (same key as the strict reader).
- If the text contains ``\\boxed`` at all but it is unreadable, the answer stays unreadable: the loose reader
  recovers missing boxes, not bad box contents.
- Otherwise only the last ``TAIL`` characters are searched, for an explicit final-answer phrase ("answer is X",
  "answer: X", "final answer is X", "correct option is X"; for ARC also "option X is correct", a final line holding only the letter, and "the best/correct ... is:\n X"; for trivia a bolded
  span right after "answer is/:" is preferred). The LAST match wins.
- "boxed{X}" with the backslash missing (any task) is read like a real box, before the phrase search.
  The captured text goes through the same key function as a boxed answer.

Kept in ``scripts/`` on purpose: the sweep fingerprints ``src/introspect/*.py``, and adding a file there would change
running runs' provenance.
"""
from __future__ import annotations

import re

from introspect.answers import number_key
from introspect.tasks import normalize_text, read_key

TAIL = 300

_LEAD = (r"(?:final\s+answer|correct\s+answer|correct\s+option|correct\s+choice|best\s+answer|the\s+answer|answer)"
         r"\s*(?:\*\*)?\s*(?:is|:|=)\s*[:\-]?\s*(?:\*\*)?\s*")
_ARC = [re.compile(_LEAD + r"(?:option\s+|choice\s+)?\(?([A-E])\)?(?![A-Za-z0-9])", re.I),
        re.compile(r"\b(?:option|choice)\s*\(?([A-E])\)?\s+is\s+(?:the\s+)?(?:correct|right|best)", re.I),
        re.compile(r"(?:^|\n)\s*\**\(?([A-E])\)?\**\s*\.?\s*$"),  # final line is only the letter
        re.compile(r"(?:best|correct|most\s+accurate|right)[^\n]{0,80}?\bis\s*:\s*\n+\s*\**\(?([A-E])\b", re.I)]
_YESNO = re.compile(_LEAD + r"(yes|no)\b", re.I)
_NUMBER = [re.compile(_LEAD + r"(\$?\s*-?[\d,]*\.?\d+(?:/\d+)?)", re.I), re.compile(r"####\s*(-?[\d,]*\.?\d+)")]
_BARE_BOX = re.compile(r"(?<!\\)boxed\{([^{}\n]{1,80})\}")  # "boxed{X}" with the backslash missing
_BOLD = re.compile(r"answer[^\n]{0,15}?(?:is|:)\s*\*\*([^*\n]{1,60})\*\*", re.I)
_TEXT = re.compile(_LEAD + r"([^\n]{1,80}?)\s*(?:\*\*)?\s*(?:\.\s|\.$|\n|$)", re.I)


def _last(patterns, text: str):
    best = None
    for p in patterns:
        for m in p.finditer(text):
            if best is None or m.start() > best.start():
                best = m
    return best


def read_key_loose(text: str, task: str) -> str | None:
    return read_key_with_source(text, task)[0]


def read_key_with_source(text: str, task: str) -> tuple[str | None, str]:
    """(key, source) where source is "box", "phrase", "bad_box" (box present, unreadable) or "none"."""
    key = read_key(text, task)
    if key is not None:
        return key, "box"
    if "\\boxed" in text:
        return None, "bad_box"
    tail = text[-TAIL:]
    bare = list(_BARE_BOX.finditer(tail))
    if bare:  # same key function as a real box
        key = read_key("\\boxed{" + bare[-1].group(1) + "}", task)
        return (key, "phrase") if key is not None else (None, "none")
    if task == "arc":
        m = _last(_ARC, tail)
        key = m.group(1).upper() if m else None
    elif task == "yesno":
        m = _last([_YESNO], tail)
        key = m.group(1).lower() if m else None
    elif task == "gsm8k":
        m = _last(_NUMBER, tail)
        key = number_key(m.group(1)) if m else None
    elif task == "trivia":
        m = _last([_BOLD], tail) or _last([_TEXT], tail)
        key = normalize_text(m.group(1).strip(" *\"'`")) or None if m else None
    else:
        raise ValueError(f"loose reader not defined for task {task!r}")
    return (key, "phrase") if key is not None else (None, "none")
