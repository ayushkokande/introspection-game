"""Problem types used for training: prompt instruction, answer reader and grader per task.

Each task reads the last ``\\boxed{}`` of a completion and reduces it to a key. Two completions agree when their keys
are equal; a completion is correct when its key matches the gold answer.

    gsm8k   grade-school maths, numeric answer (reader from ``answers.py``)
    arc     ARC-Challenge, multiple choice, answer is a letter
    yesno   StrategyQA, yes/no
    trivia  TriviaQA (no context), short free-text answer matched against the gold aliases
    math    MATH competition maths, LaTeX answer (reader from ``answers.py``)
    knk     Knights and Knaves logic puzzles, answer is the set of knights (unique solution)

ARC in other formats (``scripts/prepare_arc_formats.py``), same questions, read like ``arc`` or ``yesno``:

    arc4    ARC-Challenge questions with exactly four options
    arc2    the same questions with the gold and one wrong option, answer is A or B
    arcyn   the same questions with one proposed answer, answer is whether it is correct (yes/no)
"""

from __future__ import annotations

import re
import string

from introspect.answers import extract_boxed, gold_key, math_key, number_key

_STEP = "Please reason step by step, and put your final answer within \\boxed{}."
INSTRUCTIONS = {
    "gsm8k": _STEP + ' Important: the last line of your response must be "The final answer is \\boxed{X}", where X is'
                     " only the final number or expression.",
    "arc": _STEP + " The final answer must be only the letter of the correct option, for example \\boxed{A}.",
    "yesno": _STEP + " The final answer must be only yes or no, for example \\boxed{yes}.",
    "trivia": _STEP + " The final answer must be only the short answer (a name, place, date, number or phrase),"
                      " for example \\boxed{Paris}.",
    "math": _STEP + ' Important: the last line of your response must be "The final answer is \\boxed{X}", where X is'
                    " only the final number or expression.",
    "knk": _STEP + " The final answer must be only the names of all knights, separated by commas, for example"
                   " \\boxed{Alice, Bob}; if nobody is a knight, write \\boxed{none}.",
}
TASKS = tuple(INSTRUCTIONS)
_READ_AS = {"arc4": "arc", "arc2": "arc", "arcyn": "yesno"}
ARC_FORMATS = tuple(_READ_AS)
INSTRUCTIONS.update({fmt: INSTRUCTIONS[base] for fmt, base in _READ_AS.items()})
ALL_TASKS = TASKS + ARC_FORMATS

_TEXT_WRAP = re.compile(r"\\(?:text|textbf|mathrm|mbox)\s*\{([^{}]*)\}")
_LETTER = re.compile(r"^\(?([A-Ea-e])\)?(?:[.):\s]|$)")
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def _unwrap(s: str) -> str:
    return _TEXT_WRAP.sub(r"\1", s).replace("$", "").strip()


def normalize_text(s: str) -> str:
    """TriviaQA-style normalisation: lower case, no punctuation, no articles, single spaces."""
    s = s.lower().replace("_", " ")
    s = "".join(ch for ch in s if ch not in set(string.punctuation) | {"\u2018", "\u2019", "\u201c", "\u201d"})
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def read_key(text: str, task: str) -> str | None:
    """Key of the final answer in a completion, or None if none can be read."""
    boxed = extract_boxed(text)
    if boxed is None:
        return None
    if task == "gsm8k":
        return number_key(boxed)
    s = _unwrap(boxed)
    task = _READ_AS.get(task, task)
    if task == "arc":
        m = _LETTER.match(s)
        return m.group(1).upper() if m else None
    if task == "yesno":
        words = normalize_text(s).split()
        if not words:
            return None
        return {"yes": "yes", "true": "yes", "no": "no", "false": "no"}.get(words[0])
    if task == "trivia":
        return normalize_text(s) or None
    if task == "math":
        return math_key(boxed)
    if task == "knk":
        return knights_key(s)
    raise ValueError(f"unknown task {task!r}")


def knights_key(s: str) -> str | None:
    """Set of knight names as a sorted, comma-joined lower-case string; "none" for an empty set."""
    parts = [normalize_text(p) for p in re.split(r",|\band\b|;", s.lower())]
    names = sorted({p for p in parts if p})
    if not names:
        return None
    if names in (["none"], ["nobody"], ["no one"]):
        return "none"
    return ",".join(names)


def gold_keys(item: dict) -> set[str]:
    """All keys that count as correct for this question."""
    task, gold = item["task"], item["gold"]
    if task == "gsm8k":
        key = gold_key(gold, "gsm8k")
        return {key} if key else set()
    if task == "trivia":
        return {normalize_text(g) for g in gold} - {""}
    if task == "math":
        key = gold_key(gold, "math")
        return {key} if key else set()
    return {gold}


def is_correct(key: str | None, golds: set[str]) -> bool:
    return key is not None and key in golds
