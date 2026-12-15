"""List frozen-model generation passes, execute one on CUDA, or project GPU time."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "configs/e1_models.json"
TASKS = ("arc", "yesno")


def passes(stage: str) -> list[tuple[str, str, str, str]]:
    models = json.loads(PINS.read_text())
    names = ["greedy", "seed0"] if stage == "dev" else ["greedy", *(f"seed{i}" for i in range(5))]
    return [(model, revision, task, name)
            for model, revision in models.items() for task in TASKS for name in names]


def budget(spent: float, greedy: float, sampled: float, ceiling: float = 32.) -> dict:
    """All times are charged single-GPU hours, summed across the ten development cells."""
    if not all(math.isfinite(x) and x > 0 for x in (spent, greedy, sampled, ceiling)):
        raise ValueError("input hours must be finite and positive")
    if spent + 1e-8 < greedy + sampled:
        raise ValueError("total consumed hours must include all timed development passes")
    cap = min(32., ceiling)
    forecast = {n: spent + n / 200 * (greedy + 5 * sampled) for n in (300, 250)}
    return {"limit_gpu_h": cap, "estimated_total_gpu_h": forecast,
            "test_questions": next((n for n, hours in forecast.items() if hours <= cap), None)}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="cmd", required=True)
    for action in ("plan", "worker"):
        p = subs.add_parser(action)
        p.add_argument("--stage", choices=("dev", "test"), default="dev")
        p.add_argument("--n-test", type=int, choices=(250, 300), default=300)
        p.add_argument("--data", default="data/e1_v1")
        p.add_argument("--out", default="runs/e1_v1")
        if action == "worker":
            p.add_argument("--index", type=int, required=True)
    subs.add_parser("cache", help="on the compute site's CPU, download only the pinned snapshots")
    b = subs.add_parser("budget", help="project test using single-GPU hours from the complete development stage")
    for arg in ("spent", "greedy", "sampled"):
        b.add_argument(f"--{arg}", type=float, required=True)
    b.add_argument("--ceiling", type=float, default=32., help="total allocation available to this run (max 32)")
    args = cli.parse_args()
    if args.cmd == "cache":
        from huggingface_hub import snapshot_download
        for model, revision in json.loads(PINS.read_text()).items():
            path = snapshot_download(model, revision=revision, ignore_patterns=[
                "original/*", "*.gguf", "*.onnx", "onnx/*", "*.tflite", "consolidated.*"
            ])
            print(model, path, flush=True)
        return
    if args.cmd == "budget":
        try:
            data = budget(args.spent, args.greedy, args.sampled, args.ceiling)
        except ValueError as exc:
            cli.error(str(exc))
        print(json.dumps(data, indent=2))
        return
    jobs = passes(args.stage)
    if args.cmd == "worker" and not 0 <= args.index < len(jobs):
        cli.error(f"index must be in [0,{len(jobs) - 1}]")
    for index, (model, revision, task, name) in enumerate(jobs):
        cmd = [sys.executable, str(ROOT / "scripts/e1_generate.py"), "--model", model, "--task", task,
               "--stage", args.stage, "--pass", name, "--revision", revision, "--data", args.data,
               "--out", args.out]
        if args.stage == "test":
            cmd.extend(["--n-test", str(args.n_test)])
        if args.cmd == "plan":
            print(index, shlex.join(cmd))
        elif index == args.index:
            os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
