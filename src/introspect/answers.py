"""Read a final answer out of model text and reduce it to a comparable key.

Two answers count as the same answer when their keys are equal. The same key is
used for grading against the gold answer and for counting agreement between
sampled answers.
"""

from __future__ import annotations

import re
from fractions import Fraction

TASKS = ("gsm8k", "math")

_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
_NUMBER = re.compile(r"(?<![\w.])-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")
_PLAIN_NUMBER = re.compile(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?")
_FRAC = re.compile(r"\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(\d+)\s*\}")
_MIXED = re.compile(r"(?<![\d.])(\d+)\s*\\[dt]?frac\s*\{\s*(\d+)\s*\}\s*\{\s*(\d+)\s*\}")
_TEXT = re.compile(r"\\(?:text|mbox|mathrm|textbf|textit|mathbf|boldsymbol)\s*\{([^{}]*)\}")
_THOUSANDS = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
# A number followed only by a unit, e.g. "15\mbox{ cm}^2" or "\frac{270}7\text{ degrees}".
_TRAILING_UNIT = re.compile(r"^(.*\d.*?)\s*\\(?:text|mbox)\s*\{\s*[A-Za-z][A-Za-z .]*\}\s*(?:\^\{?\d\}?)?$")
# Left-hand side that may be dropped in "x = 5" or "f(2) = 18".
_LHS = re.compile(r"^[A-Za-z](?:\([^()]*\))?$")


def extract_boxed(text: str) -> str | None:
    """Content of the last non-empty, well-formed ``\\boxed{...}`` in the text.

    Returns None when the last ``\\boxed{`` is never closed (a cut-off answer),
    so that an earlier intermediate box is not taken as the final answer.
    """
    matches = list(_BOX.finditer(text))
    for n, match in enumerate(reversed(matches)):
        depth = 0
        content = None
        for i in range(match.end() - 1, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    content = text[match.end() : i].strip()
                    break
        if content is None:
            if n == 0:
                return None
            continue
        if content:
            return content
    return None


def extract_last_number(text: str) -> str | None:
    """The last number that appears anywhere in the text."""
    found = _NUMBER.findall(_clean_number_text(text))
    return found[-1] if found else None


def _clean_number_text(s: str) -> str:
    return s.replace("\u2212", "-").replace("{,}", ",")


def _to_fraction(s: str) -> Fraction | None:
    if not _PLAIN_NUMBER.fullmatch(s) or len(s) > 40:
        return None
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def number_key(raw: str | None) -> str | None:
    """Canonical form of a numeric answer, or None if no number can be read.

    "18", "18.00", "$18", "18 dollars" and "x = 18" all give "18";
    "0.75", "3/4" and "\\frac{3}{4}" all give "3/4"; "3\\frac{1}{2}" gives "7/2".
    When the text holds several numbers, the first one after the last "=" is used.
    """
    if raw is None:
        return None
    s = _clean_number_text(raw)
    s = _TEXT.sub(r" \1 ", s)
    for junk in ("\\$", "$", "\\%", "%", "\\!", "\\,", "\\;"):
        s = s.replace(junk, "")
    s = _MIXED.sub(lambda m: str(Fraction(int(m[1])) + Fraction(int(m[2]), int(m[3]))), s)
    s = _FRAC.sub(r"\1/\2", s)
    if "=" in s:
        s = s.rsplit("=", 1)[1]
    s = s.strip().rstrip(".")
    value = _to_fraction(s.replace(",", "").replace(" ", ""))
    if value is None:
        found = _NUMBER.findall(s)
        if not found:
            return None
        value = _to_fraction(found[0].replace(",", "").rstrip("."))
        if value is None:
            return None
    return str(value)


def _fix_fracs(s: str) -> str:
    """``\\frac12`` -> ``\\frac{1}{2}``; ``\\frac{270}7`` -> ``\\frac{270}{7}``."""
    s = re.sub(r"\\frac\{([^{}]*)\}([0-9A-Za-z])", r"\\frac{\1}{\2}", s)
    parts = s.split("\\frac")
    out = parts[0]
    for part in parts[1:]:
        out += "\\frac"
        if part.startswith("{"):
            out += part
            continue
        if len(part) < 2:
            return s
        a, b = part[0], part[1]
        if b != "{":
            out += "{" + a + "}{" + b + "}" + part[2:]
        else:
            out += "{" + a + "}" + b + part[2:]
    return out


def _fix_sqrt(s: str) -> str:
    """``\\sqrt3`` -> ``\\sqrt{3}``."""
    parts = s.split("\\sqrt")
    out = parts[0]
    for part in parts[1:]:
        if part and part[0] not in "{[":
            out += "\\sqrt{" + part[0] + "}" + part[1:]
        else:
            out += "\\sqrt" + part
    return out


def _fix_a_slash_b(s: str) -> str:
    """``3/4`` -> ``\\frac{3}{4}`` when both sides are integers."""
    parts = s.split("/")
    if len(parts) != 2:
        return s
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        return s
    if s != f"{a}/{b}":
        return s
    return "\\frac{" + str(a) + "}{" + str(b) + "}"


def normalize_math(raw: str) -> str:
    """Normalise a LaTeX answer string so that equivalent spellings compare equal.

    Follows the string normalisation released with the MATH dataset
    (Hendrycks et al., 2021), with additions: thin-space commands, ``\\text{}``
    and ``\\mbox{}`` wrappers, trailing units, ``x \\in``, braces around
    single-token sub- and superscripts, lettered choices, letter case of words,
    a trailing full stop and thousands separators.
    """
    s = raw.strip().strip("$").strip().replace("\u2212", "-")
    s = s.replace("\n", "").replace("\\!", "").replace("\\,", "").replace("\\;", "")
    s = s.replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    unit = _TRAILING_UNIT.match(s.strip())
    if unit:
        s = unit.group(1)
    s = _TEXT.sub(r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    s = s.strip()
    if not s:
        return s
    if s[0] == ".":
        s = "0" + s
    s = re.sub(r"^[A-Za-z]\s*\\in\s*", "", s)
    sides = s.split("=")
    if len(sides) == 2 and _LHS.fullmatch(sides[0].replace(" ", "")):
        s = sides[1]
    elif len(sides) >= 2 and sides[-1].strip() and not any(
            re.search(r"[A-Za-z]", re.sub(r"\\[A-Za-z]+", "", side))
            or _PLAIN_NUMBER.fullmatch(side.replace(" ", "")) for side in sides[:-1]):
        # "(6 - 2/5, 1) = (28/5, 1)": a worked value followed by its result; keep the result.
        # Equations with variables on the left ("5x - 7y + 4 = 0") are kept whole.
        s = sides[-1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    s = _fix_a_slash_b(s)
    # Numeric fractions inside tuples, intervals and matrices: "\frac{1}{3}" and "1/3" compare equal.
    s = re.sub(r"(?<!\d)\\frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)  # not mixed numbers like 1\frac{4}{5}
    s = re.sub(r"([_^])\{([A-Za-z0-9]+)\}", r"\1\2", s)
    s = s.rstrip(".")
    choice = re.fullmatch(r"\(([A-Za-z])\)", s)
    if choice:
        s = choice.group(1)
    if s.isalpha():
        s = s.lower()
    if _THOUSANDS.fullmatch(s):
        s = s.replace(",", "")
    return s


def math_key(raw: str | None) -> str | None:
    """Canonical form of a MATH-style answer, or None if it is empty."""
    if raw is None:
        return None
    s = normalize_math(raw)
    if not s:
        return None
    sign = "-" if s.startswith("-") else ""
    frac = _FRAC.fullmatch(s[len(sign) :])
    plain = sign + f"{frac.group(1)}/{frac.group(2)}" if frac else s
    value = _to_fraction(plain)
    return str(value) if value is not None else s


def gold_key(gold: str, task: str) -> str | None:
    """Key of a gold answer (GSM8K: the text after ``####``)."""
    if task == "gsm8k":
        return number_key(gold.split("####")[-1])
    return math_key(gold)


def read_answer(text: str, task: str, lenient: bool = False) -> tuple[str | None, bool]:
    """Return ``(key, has_boxed)`` for one model completion.

    Strict reading takes the last non-empty ``\\boxed{}``. Lenient reading
    (GSM8K only) falls back to the last number in the text when strict reading
    gives nothing.
    """
    boxed = extract_boxed(text)
    key = number_key(boxed) if task == "gsm8k" else math_key(boxed)
    if key is None and lenient and task == "gsm8k":
        key = number_key(extract_last_number(text))
    return key, boxed is not None
