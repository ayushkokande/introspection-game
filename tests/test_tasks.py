import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from introspect.lora import add_lora, lora_disabled
from introspect.tasks import gold_keys, is_correct, read_key

spec = importlib.util.spec_from_file_location("grpo", Path(__file__).parents[1] / "scripts" / "grpo.py")
grpo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grpo)


@pytest.mark.parametrize("text,key", [
    ("so \\boxed{B}", "B"), ("\\boxed{(c)}", "C"), ("\\boxed{D. Sunlight}", "D"), ("\\boxed{\\text{A}}", "A"),
    ("\\boxed{none}", None), ("no box", None),
])
def test_arc(text, key):
    assert read_key(text, "arc") == key


@pytest.mark.parametrize("text,key", [
    ("\\boxed{Yes}", "yes"), ("\\boxed{\\text{no}}", "no"), ("\\boxed{False.}", "no"), ("\\boxed{maybe}", None),
])
def test_yesno(text, key):
    assert read_key(text, "yesno") == key


def test_trivia():
    item = {"task": "trivia", "gold": ["When Harry Met Sally", "When Harry Met Sally..."]}
    assert is_correct(read_key("\\boxed{\\text{When Harry Met Sally}}", "trivia"), gold_keys(item))
    assert is_correct(read_key("\\boxed{when harry met sally.}", "trivia"), gold_keys(item))
    assert not is_correct(read_key("\\boxed{Sleepless in Seattle}", "trivia"), gold_keys(item))
    assert read_key("\\boxed{The Beatles}", "trivia") == "beatles"


def test_gsm8k():
    item = {"task": "gsm8k", "gold": "work\n#### 1,234"}
    assert is_correct(read_key("The final answer is \\boxed{1234}", "gsm8k"), gold_keys(item))


def test_rewards_vote_and_advantages():
    keys = ["A", "A", "B", None, "C", "C", "C", "C"]
    correct = [False, False, True, False, True, True, True, True]
    r, agree = grpo.compute_rewards(keys, correct, 4, "vote", np.random.default_rng(0))
    assert r.tolist() == [1, 1, 0, 0, 1, 1, 1, 1]
    adv = grpo.group_advantages(r, 4)
    assert np.allclose(adv[4:], 0)  # no signal when the whole group agrees
    assert adv[0] > 0 > adv[2]
    r, _ = grpo.compute_rewards(keys, correct, 4, "gold", np.random.default_rng(0))
    assert r.tolist() == [float(c) for c in correct]


def test_vote_tie_takes_first():
    r, _ = grpo.compute_rewards(["B", "A", "A", "B"], [False] * 4, 4, "vote", np.random.default_rng(0))
    assert r.tolist() == [1, 0, 0, 1]


def test_lora_starts_at_base_and_disables():
    wrapper = torch.nn.Module()
    wrapper.q_proj = torch.nn.Linear(8, 8)
    wrapper.head = torch.nn.Linear(8, 8)  # not a target
    x = torch.randn(3, 8)
    before = wrapper.q_proj(x)
    params = add_lora(wrapper, r=4, alpha=8)
    assert len(params) == 2
    assert torch.allclose(wrapper.q_proj(x), before)
    with torch.no_grad():
        wrapper.q_proj.lora_B.fill_(0.1)
    assert not torch.allclose(wrapper.q_proj(x), before)
    with lora_disabled(wrapper):
        assert torch.allclose(wrapper.q_proj(x), before)


@pytest.mark.parametrize("text,key", [
    ("\\boxed{Zoey}", "zoey"), ("\\boxed{David, Zoey}", "david,zoey"), ("\\boxed{Zoey and David}", "david,zoey"),
    ("\\boxed{\\text{none}}", "none"), ("\\boxed{}", None),
])
def test_knk(text, key):
    assert read_key(text, "knk") == key


def test_math():
    item = {"task": "math", "gold": "\\frac{1}{2}"}
    assert is_correct(read_key("The final answer is \\boxed{\\dfrac12}", "math"), gold_keys(item))
    assert is_correct(read_key("\\boxed{0.5}", "math"), gold_keys(item))


def test_split_dev_is_fixed_and_disjoint():
    dev, pool = grpo.split_dev(1000, 100)
    dev2, pool2 = grpo.split_dev(1000, 100)
    assert len(dev) == 100 and len(pool) == 900
    assert set(dev).isdisjoint(pool) and set(dev) | set(pool) == set(range(1000))
    assert (dev == dev2).all() and (pool == pool2).all()
    dev0, pool0 = grpo.split_dev(1000, 0)
    assert len(dev0) == 0 and len(pool0) == 1000
