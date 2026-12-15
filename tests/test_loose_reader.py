import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from loose_reader import read_key_with_source  # noqa: E402


def test_box_wins_and_matches_strict():
    assert read_key_with_source("The answer is B. So \\boxed{C}", "arc") == ("C", "box")


def test_bad_box_is_not_rescued():
    assert read_key_with_source("Therefore the answer is C. \\boxed{50}", "arc") == (None, "bad_box")


def test_arc_phrases():
    assert read_key_with_source("...\n\nTherefore, the correct answer is C.", "arc") == ("C", "phrase")
    assert read_key_with_source("...\n\nFinal Answer: D", "arc") == ("D", "phrase")
    assert read_key_with_source("Thus, option (B) is the correct choice.", "arc") == ("B", "phrase")
    assert read_key_with_source("The answer is **A**", "arc") == ("A", "phrase")


def test_arc_last_match_wins_and_rejects_non_letters():
    assert read_key_with_source("First I thought the answer is A. Actually the answer is D.", "arc") == ("D", "phrase")
    assert read_key_with_source("The answer is not clear.", "arc") == (None, "none")
    assert read_key_with_source("The answer is Apples.", "arc") == (None, "none")


def test_yesno_and_numbers():
    assert read_key_with_source("So the answer is yes.", "yesno") == ("yes", "phrase")
    assert read_key_with_source("Answer: No", "yesno") == ("no", "phrase")
    assert read_key_with_source("The final answer is 1,250.", "gsm8k") == ("1250", "phrase")
    assert read_key_with_source("#### 42", "gsm8k") == ("42", "phrase")
    assert read_key_with_source("The final answer is $18.", "gsm8k") == ("18", "phrase")


def test_trivia_phrase():
    assert read_key_with_source("So the answer is Paris.", "trivia") == ("paris", "phrase")
    assert read_key_with_source("Final answer: **The Beatles**\n", "trivia") == ("beatles", "phrase")


def test_only_tail_is_searched():
    text = "The answer is B." + " filler" * 100
    assert read_key_with_source(text, "arc") == (None, "none")


def test_dev_derived_patterns():
    assert read_key_with_source("...so the answer is\n\nboxed{A}", "arc") == ("A", "phrase")
    assert read_key_with_source("the statement that best describes a liquid sample is:\n\n**B**", "arc") == ("B", "phrase")
    assert read_key_with_source("the most accurate statement aligning with this reasoning is:\n\nA. Only plants", "arc") == ("A", "phrase")
    assert read_key_with_source("Let's analyze each option:\n\nA. Plants grow.\nB. Rocks melt. They are related.", "arc") == (None, "none")
    assert read_key_with_source("**Final Answer**: British", "trivia") == ("british", "phrase")
    assert read_key_with_source("Therefore, the answer is **Manos Infantes**, who served as manager.", "trivia") == ("manos infantes", "phrase")
    assert read_key_with_source("**Final Answer**: Yes", "yesno") == ("yes", "phrase")


def test_bare_box_any_task():
    assert read_key_with_source("Thus, the final answer is:\nboxed{Cotswold Hills}", "trivia") == ("cotswold hills", "phrase")
    assert read_key_with_source("so boxed{42}", "gsm8k") == ("42", "phrase")
    assert read_key_with_source("so boxed{yes}", "yesno") == ("yes", "phrase")
