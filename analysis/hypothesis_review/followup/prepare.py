"""Build the missing Format configurations without loading weights or executing training."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evidence import D, MODEL, RL, S1, GPU_HOURS, lines, load, np, sha
import grpo

template = load(RL / "arcyn-format-s0/args.json")
origin = load(RL / "arcyn-format-s0/provenance.json")
recorded = (0, 1)
pending = (2, 3, 4)
ADDITIONAL_TORCH = "2.8.0+cu128"  # RunPod image runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404, A100-SXM4-80GB
OUT = HERE.relative_to(Path.cwd()) / "runs"


def plan(seed):
    args = dict(template, seed=seed, out=str(OUT / f"arcyn-format-s{seed}"))
    argv = ["scripts/grpo.py", "train"]
    for k, v in args.items():
        if k != "cmd":
            argv.extend(["--" + k.replace("_", "-"), str(v)])
    # Parse the actual trainer interface, replacing the dispatch target entirely.
    with patch.object(grpo, "cmd_train") as handler, patch.object(sys, "argv", argv):
        grpo.main()
        handler.assert_called_once()
        assert vars(handler.call_args.args[0]) == args
    return args


def compare_job(path, arm, seed, expected):
    args = load(path / "args.json")
    assert args == dict(expected, reward=arm, seed=seed, out=args["out"]), path
    # Code and data hashes must match exactly. The additional seeds ran with torch 2.8.0+cu128 instead of the
    # original 2.8.0.dev20250319+cu128 (same transformers and numpy); that difference is reported, not rejected.
    prov = load(path / "provenance.json")
    assert {k: v for k, v in prov.items() if k != "packages"} == {k: v for k, v in origin.items() if k != "packages"}, path
    additional = seed in pending and arm == "format"
    expected_packages = dict(origin["packages"], torch=ADDITIONAL_TORCH) if additional else origin["packages"]
    assert prov["packages"] == expected_packages, path
    steps = list(range(1, args["steps"] + 1))
    samples = lines(path / "samples.jsonl")
    log = lines(path / "train_log.jsonl")
    assert [r["step"] for r in samples] == [r["step"] for r in log] == steps
    assert all(np.isfinite([r["reward"], r["kl"], r["grad_norm"]]).all() for r in log)
    train = lines(D / "arcyn_train.jsonl")
    dev, pool = grpo.split_dev(len(train), args["dev_n"])
    ordered = np.random.default_rng(seed).permutation(pool)[:args["batch_q"] * args["steps"]]
    expected_qids = [train[i]["qid"] for i in ordered]
    assert not set(ordered).intersection(dev)
    assert [q for r in samples for q in r["all_qids"]] == expected_qids
    assert len(set(expected_qids)) == args["batch_q"] * args["steps"]
    for sample in samples:
        keys = sample["all_keys"]
        assert len(keys) == args["group"] * args["batch_q"]
        reward, _ = grpo.compute_rewards(keys, sample["all_correct"], args["group"], arm,
                                         np.random.default_rng(seed))
        assert np.array_equal(reward, sample["all_rewards"])
    return samples[0]["all_keys"]


def check_inputs():
    for name, digest in origin["code"].items():
        assert sha(name) == digest, name
    for name, digest in origin["data"].items():
        assert sha(D / name) == digest, name
    grpo.validate_disjoint(lines(D / "arcyn_train.jsonl"), lines(D / "arcyn_eval.jsonl"), "arcyn")


def main():
    check_inputs()
    ref = load(S1 / "revisions" / f"{MODEL}.json")
    assert ref["model"] == template["model"]
    configs = []
    for seed in recorded + pending:
        expected = plan(seed)
        first = compare_job(RL / f"arcyn-vote-s{seed}", "vote", seed, expected)
        if seed in recorded:
            assert compare_job(RL / f"arcyn-format-s{seed}", "format", seed, expected) == first
        else:
            assert not Path(expected["out"]).exists(), "Use analyze.py for completed runs."
            configs.append(expected)
    result = dict(status="dry run only, no training or smoke authorized by current limits",
                  template=str(RL / "arcyn-format-s0/args.json"), gpu_hours_used=GPU_HOURS,
                  gpu_balance="not found", gpu_ceiling="not found", smoke_steps="not found",
                  run_cost="not found", sweep_reference_only=ref, training_revision="not found",
                  expected_packages=origin["packages"], source_and_data_match=True,
                  matched_vote_prompt_sequences=list(recorded + pending),
                  parsed_training_configs=configs)
    (HERE / "control_plan.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Dry run passed. Prepared missing seeds", pending, "using the historical trainer parser.")


if __name__ == "__main__":
    main()
