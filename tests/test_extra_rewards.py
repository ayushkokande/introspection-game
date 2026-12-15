import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

spec = importlib.util.spec_from_file_location("grpo_extra", Path(__file__).parents[1] / "scripts" / "grpo.py")
grpo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grpo)


def test_format_reward_is_readability_only():
    keys = ["A", None, "B", None]
    r, _ = grpo.compute_rewards(keys, [False, False, True, False], 4, "format", np.random.default_rng(0))
    assert r.tolist() == [1.0, 0.0, 1.0, 0.0]


def test_certainty_reward_passes_values_through_and_requires_them():
    vals = np.array([0.1, 2.0, 0.5, 0.5])
    r, _ = grpo.compute_rewards(["A"] * 4, [True] * 4, 4, "certainty", np.random.default_rng(0), vals)
    assert np.allclose(r, vals)
    with pytest.raises(ValueError):
        grpo.compute_rewards(["A"] * 4, [True] * 4, 4, "certainty", np.random.default_rng(0))


def test_certainty_from_logits_uniform_is_zero_and_peaked_is_larger():
    V = 50
    uniform = torch.zeros(1, 3, V)
    peaked = torch.zeros(1, 3, V)
    peaked[..., 0] = 10.0
    mask = torch.ones(1, 3)
    assert torch.allclose(grpo.certainty_from_logits(uniform, mask), torch.zeros(1), atol=1e-6)
    sc = float(grpo.certainty_from_logits(peaked, mask))
    logp = torch.log_softmax(peaked[0, 0], -1)
    assert sc > 0 and math.isclose(sc, float(-math.log(V) - logp.mean()), rel_tol=1e-5)


def test_certainty_from_logits_ignores_masked_tokens():
    V = 20
    logits = torch.zeros(1, 2, V)
    logits[0, 1, 0] = 20.0  # very peaked, but masked out
    assert torch.allclose(grpo.certainty_from_logits(logits, torch.tensor([[1.0, 0.0]])), torch.zeros(1), atol=1e-6)
