import pytest

from introspect.answers import (extract_boxed, extract_last_number, gold_key, math_key,
                                number_key, read_answer)


@pytest.mark.parametrize("text, expected", [
    ("so the answer is \\boxed{18}.", "18"),
    ("first \\boxed{3} then finally \\boxed{ 42 }", "42"),
    ("\\boxed{\\frac{3}{4}}", "\\frac{3}{4}"),
    ("\\boxed{\\text{18 dollars}}", "\\text{18 dollars}"),
    ("no box here, the answer is 18", None),
    ("good \\boxed{7} then cut off \\boxed{8", None),
    ("\\boxed{18}. Put the answer within \\boxed{}.", "18"),
    ("\\boxed {5}", "5"),
])
def test_extract_boxed(text, expected):
    assert extract_boxed(text) == expected


@pytest.mark.parametrize("raw, expected", [
    ("600 \\text{ ft}^2", "600"),
    ("18 m^2", "18"),
    ("1{,}080", "1080"),
    ("\\$18 \\text{ (9 eggs at \\$2 each)}", "18"),
    ("3\\frac{1}{2}", "7/2"),
    ("−10", "-10"),
])
def test_number_key_review_cases(raw, expected):
    assert number_key(raw) == expected


@pytest.mark.parametrize("a, b", [
    ("\\frac{270}7\\text{ degrees}", "\\frac{270}{7}"),
    ("864 \\mbox{ inches}^2", "864"),
    ("15\\mbox{ cm}^2", "15"),
    ("4210_{5}", "4210_5"),
    ("\\text{(C)}", "C"),
    ("\\text{east}", "\\text{East}"),
    ("x \\in [-2,7]", "[-2,7]"),
    ("x^5-1", "x^{5}-1"),
    ("18 \\text{units}", "18"),
    ("18\\,\\text{cm}", "18"),
    ("\\mathbf{18}", "18"),
    ("f(2) = 18", "18"),
])
def test_math_key_review_equivalent(a, b):
    assert math_key(a) == math_key(b)


@pytest.mark.parametrize("a, b", [
    ("5 \\text{ and } 7", "5"),
    ("12 \\text{ or } 13", "12"),
    ("2x = 10", "10"),
    ("-1=3", "3"),
])
def test_math_key_review_different(a, b):
    assert math_key(a) != math_key(b)


@pytest.mark.parametrize("text, expected", [
    ("She has 5 apples and then 12.", "12"),
    ("5-3 = 2 so 1,234 in total", "1,234"),
    ("The temperature is -4 degrees", "-4"),
    ("no digits", None),
])
def test_extract_last_number(text, expected):
    assert extract_last_number(text) == expected


@pytest.mark.parametrize("raw, expected", [
    ("18", "18"),
    ("18.00", "18"),
    ("$18", "18"),
    ("\\$1,234.50", "2469/2"),
    ("18 \\text{ dollars}", "18"),
    ("\\text{18 dollars}", "18"),
    ("x = 18", "18"),
    ("3 \\times 6 = 18", "18"),
    ("0.75", "3/4"),
    ("3/4", "3/4"),
    ("\\frac{3}{4}", "3/4"),
    ("\\dfrac{3}{4}", "3/4"),
    ("-5", "-5"),
    ("50\\%", "50"),
    ("18.", "18"),
    ("\\text{Yes}", None),
    ("", None),
    (None, None),
])
def test_number_key(raw, expected):
    assert number_key(raw) == expected


@pytest.mark.parametrize("a, b", [
    ("\\frac{1}{2}", "0.5"),
    ("\\dfrac{1}{2}", "1/2"),
    ("\\frac12", "\\frac{1}{2}"),
    ("-\\frac{1}{2}", "-0.5"),
    ("x = 5", "5"),
    ("10,\\!000", "10000"),
    ("5\\text{ cm}", "5"),
    ("\\left(1, 2\\right)", "(1,2)"),
    ("\\sqrt3", "\\sqrt{3}"),
    ("90^\\circ", "90"),
    ("\\text{(A)}", "(A)"),
    ("\\$4.50", "4.5"),
    ("p - q", "p-q"),
])
def test_math_key_equivalent(a, b):
    assert math_key(a) == math_key(b)


@pytest.mark.parametrize("a, b", [
    ("(1,2)", "(2,1)"),
    ("\\frac{1}{2}", "\\frac{1}{3}"),
    ("x+1", "x-1"),
])
def test_math_key_different(a, b):
    assert math_key(a) != math_key(b)


def test_math_key_empty():
    assert math_key("") is None
    assert math_key(None) is None


def test_gold_key():
    assert gold_key("Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 eggs.\n#### 18", "gsm8k") == "18"
    assert gold_key("#### 1,080", "gsm8k") == "1080"
    assert gold_key("\\frac{14}{3}", "math") == "14/3"


def test_read_answer_strict_and_lenient():
    text = "She earns 9 * 2 = 18 dollars a day."
    assert read_answer(text, "gsm8k") == (None, False)
    assert read_answer(text, "gsm8k", lenient=True) == ("18", False)
    boxed = "So \\boxed{18}. That is 2 more than before."
    assert read_answer(boxed, "gsm8k") == ("18", True)
    assert read_answer(boxed, "gsm8k", lenient=True) == ("18", True)
    assert read_answer("\\boxed{\\frac{14}{3}}", "math") == ("14/3", True)
    assert read_answer("the answer is 14/3", "math", lenient=True) == (None, False)


def test_math_key_fraction_forms_in_compounds():
    from introspect.answers import math_key
    assert math_key(r"\begin{pmatrix} \frac{1}{3} \\ -\frac{1}{6} \end{pmatrix}") == \
        math_key(r"\begin{pmatrix} 1/3 \\ -1/6 \end{pmatrix}")
    assert math_key(r"\left(\frac{4}{3}, -\frac{7}{3}\right)") == math_key("(4/3, -7/3)")
    assert math_key(r"1\frac{4}{5}") != math_key("14/5")


def test_math_key_worked_value_then_result():
    from introspect.answers import math_key
    assert math_key(r"\left(6 - \frac{2}{5}, 1\right) = \left(\frac{28}{5}, 1\right)") == math_key("(28/5, 1)")
    assert math_key(r"\frac{56}{2} = 28") == "28"
    assert math_key("5x-7y+11z+4=0") == "5x-7y+11z+4=0"
    assert math_key("-1=3") != "3"
