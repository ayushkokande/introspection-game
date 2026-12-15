"""GRPO with a mixed reward: gold-label reward on K questions of every update's batch, majority vote on the rest.

A thin wrapper around scripts/grpo.py (left unchanged, so runs started with it keep their provenance). It adds the
reward ``mix`` to grpo.py's ``train`` command:

    MIX_GOLD_PER_BATCH=4 python scripts/grpo_mix.py train --task arc4 --reward mix ...

Every update samples ``batch_q`` training questions in a seed-dependent order; the first K of them are scored
against the gold answer, the remaining batch_q - K by agreement with their group's majority. Within the 32 updates of
E4 stage 2b each training question is seen at most once, so K/batch_q is the share of training questions whose gold
label is ever used. The labels never enter the reward of the other questions. ``<out>.mix.json`` (next to the output
directory, which grpo.py requires to start empty) records K and this file's sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grpo  # noqa: E402

_compute = grpo.compute_rewards


def mixed_rewards(keys, correct, group, kind, rng, certainty=None, k_gold=None):
    """Gold reward for the first ``k_gold`` groups, vote reward for the rest; other kinds pass through."""
    if kind != "mix":
        return _compute(keys, correct, group, kind, rng, certainty)
    k = int(os.environ["MIX_GOLD_PER_BATCH"]) if k_gold is None else k_gold
    r_vote, agree = _compute(keys, correct, group, "vote", rng)
    r_gold, _ = _compute(keys, correct, group, "gold", rng)
    r = r_vote.copy()
    r[: k * group] = r_gold[: k * group]
    return r, agree


def main() -> None:
    k = int(os.environ.get("MIX_GOLD_PER_BATCH", "-1"))
    if k < 0:
        raise SystemExit("set MIX_GOLD_PER_BATCH")
    grpo.compute_rewards = mixed_rewards
    original = argparse._ActionsContainer.add_argument

    def add_argument(self, *names, **kw):
        if names and names[0] == "--reward" and "choices" in kw:
            kw["choices"] = tuple(kw["choices"]) + ("mix",)
        return original(self, *names, **kw)

    argparse._ActionsContainer.add_argument = add_argument
    if "--out" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        info = {"gold_per_batch": k, "grpo_mix_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        path = out.parent / f"{out.name}.mix.json"
        if path.exists() and json.loads(path.read_text()) != info:
            raise SystemExit(f"{path} differs from this run; use a new --out")
        path.write_text(json.dumps(info, indent=1))
    grpo.main()


if __name__ == "__main__":
    main()
