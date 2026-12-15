"""Run one E1 worker pass against a pinned, locally cached checkpoint.

<split>.<pass>.jsonl is published last; partial E0-format rows live in a hidden
work directory. Siblings .meta.json and .timing.json are per-pass JSON objects
with a common pass_id. Metadata records the ordered input, frozen recipe and
runtime. Timing records complete (publication-ready), output_sha256 and attempts.
Each attempt has complete, worker_seconds, generation_seconds, completions,
tokens and Slurm identifiers. For a killed attempt these are only the last
observed values. Neither timer measures allocation charges; use scheduler
accounting, including failed jobs, for the budget.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import yaml

from e1_jobs import PINS, ROOT, TASKS

CONFIG = ROOT / "configs/step0.yaml"
ENGINE = ROOT / "src/introspect/generate.py"
X = "where X is only the final number or expression."
ENDINGS = {"yesno": "where X is either yes or no.",
           "arc": "where X is only the letter of the correct option (A, B, C or D)."}
PLAIN = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fingerprint(value) -> str:
    return _digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _atomic_json(path: Path, value: dict) -> None:
    # One writer holds the pass lock. A SIGKILL can leave only an unused temp.
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def prepare(args) -> tuple[list[dict], dict]:
    pins = json.loads(PINS.read_text())
    if (args.model not in pins or args.revision != pins[args.model]
            or not re.fullmatch(r"[a-f0-9]{40}", args.revision)):
        raise ValueError(f"{args.model}: --revision must match the configured pinned commit")
    greedy = args.name == "greedy"
    if not greedy and args.name not in (
            ["seed0"] if args.stage == "dev" else [f"seed{i}" for i in range(5)]):
        raise ValueError(f"invalid {args.stage} pass: {args.name}")
    cfg = yaml.safe_load(CONFIG.read_text())
    if (not cfg["instruction"].endswith(X) or cfg["samples_per_group"] != 8
            or cfg["seeds"] != list(range(5)) or cfg["max_new_tokens"]["gsm8k"] != 1024
            or cfg["template_kwargs"] != {"date_string": "26 Jul 2024"}):
        raise ValueError("the E0 configuration no longer matches the frozen E1 settings")

    path = args.data / f"{args.task}_{args.stage}.jsonl"
    raw = path.read_bytes()
    data_hash = _digest(raw)
    manifest = args.data / "MANIFEST"
    manifest_hash = None
    if manifest.exists():
        manifest_bytes = manifest.read_bytes()
        entries = [line.split(maxsplit=1) for line in manifest_bytes.decode().splitlines()]
        if [digest for digest, name in entries if name == path.name] != [data_hash]:
            raise ValueError(f"{manifest}: missing, duplicate or wrong checksum for {path.name}")
        manifest_hash = _digest(manifest_bytes)
    items = [json.loads(line) for line in raw.splitlines()]
    full_size = 200 if args.stage == "dev" else 300
    if len(items) != full_size:
        raise ValueError(f"{path}: expected {full_size} frozen rows, found {len(items)}")
    qids = set()
    for i, row in enumerate(items, 1):
        if (not isinstance(row, dict) or not isinstance(row.get("qid"), str)
                or not row["qid"].strip() or row["qid"] in qids
                or not isinstance(row.get("question"), str) or not row["question"].strip()
                or row.get("task", args.task) != args.task):
            raise ValueError(f"{path}:{i}: invalid question, task or duplicate qid")
        qids.add(row["qid"])
    # Prepared split order is frozen. Every pass and model gets the same prefix.
    items = items[:200 if args.stage == "dev" else args.n_test]
    recipe = {
        "schema_version": 1, "model": args.model, "revision": args.revision,
        "task": args.task, "stage": args.stage, "pass": args.name,
        "n_items": len(items), "data_sha256": data_hash, "manifest_sha256": manifest_hash,
        "qids_sha256": _fingerprint([r["qid"] for r in items]),
        "instruction": cfg["instruction"].removesuffix(X) + ENDINGS[args.task],
        "template_kwargs": cfg["template_kwargs"], "seed": 0 if greedy else int(args.name[4:]),
        "decoding": {"do_sample": not greedy, "n": 1 if greedy else 8, "max_new_tokens": 1024},
        "batch_prompts": cfg["models"][args.model]["batch_greedy" if greedy else "batch_sampled"],
        "sampling": PLAIN, "dtype": "bfloat16", "device": "cuda",
        "source_sha256": {"generation": _digest(ENGINE.read_bytes()),
                          "worker": _digest(Path(__file__).read_bytes())},
    }
    return items, {**recipe, "pass_id": _fingerprint(recipe)}


def load_cached(model_id: str, revision: str):
    """Resolve a commit from the local HF cache; never pass a Hub ID to Transformers."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download
    import torch
    from introspect import generate

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("E1 generation requires CUDA with bfloat16 support")
    try:
        snapshot = Path(snapshot_download(repo_id=model_id, revision=revision, local_files_only=True))
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{model_id}@{revision} is not cached; use e1_jobs.py cache on CPU") from e
    if snapshot.name != revision or not snapshot.is_dir():
        raise ValueError(f"local cache did not resolve {model_id}@{revision}: {snapshot}")
    tokenizer, model = generate.load_model(str(snapshot.resolve()), "cuda")
    if model.dtype != torch.bfloat16 or model.device.type != "cuda":
        raise RuntimeError("checkpoint was not loaded in bfloat16 on CUDA")
    return generate, tokenizer, model, {
        **generate.environment(), "gpu": torch.cuda.get_device_name(model.device),
        "tokenizers": version("tokenizers"), "huggingface_hub": version("huggingface_hub"),
        "generation_config_sha256": _fingerprint(model.generation_config.to_dict()),
    }


def validate_rows(path: Path, items: list[dict], n: int, *, partial: bool = False) -> str:
    """Validate identities and E0 row types. Only private work may lose a torn EOF."""
    seen = {row["qid"]: set() for row in items}
    digest = hashlib.sha256()
    with path.open("r+b" if partial else "rb") as f:
        for i, line in enumerate(f, 1):
            if partial and not line.endswith(b"\n"):
                # This includes a torn multibyte character; repair before E0 reads text.
                f.truncate(f.tell() - len(line))
                break
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{i}: expected a completion record")
            qid, sample, tokens = (row.get(k) for k in ("qid", "sample", "n_tokens"))
            if (not isinstance(qid, str) or qid not in seen or type(sample) is not int
                    or not 0 <= sample < n or sample in seen[qid]
                    or not isinstance(row.get("text"), str) or type(tokens) is not int
                    or not 0 <= tokens <= 1024 or type(row.get("truncated")) is not bool):
                raise ValueError(f"{path}:{i}: invalid or duplicate completion ({qid!r}, {sample!r})")
            seen[qid].add(sample)
            digest.update(line)
    if not partial and any(len(samples) != n for samples in seen.values()):
        raise ValueError(f"{path}: incomplete set of question/sample IDs")
    return digest.hexdigest()


@contextmanager
def pass_lock(work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    # Do not unlink the lock: concurrent workers must always open the same inode.
    with (work_dir / "lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"another worker owns {work_dir}") from e
        yield


def _generate(identity, items, work, meta, meta_path, progress):
    gen, tokenizer, model, env = load_cached(identity["model"], identity["revision"])
    if _digest(Path(gen.__file__).read_bytes()) != identity["source_sha256"]["generation"]:
        raise ValueError("loaded generation engine differs from the E1 source")
    prompts = gen.build_prompts(tokenizer, [r["question"] for r in items],
                                identity["instruction"], identity["template_kwargs"])
    prompt_hash = _digest("\x00".join(prompts).encode())
    runtime = {"prompt_sha256": prompt_hash, "environment": env}
    if meta["runtime"] is None:
        meta["runtime"] = runtime
        _atomic_json(meta_path, meta)
    elif meta["runtime"] != runtime:
        raise ValueError("rendered prompts or generation environment changed since the first attempt")
    decoding = gen.Decoding(**identity["decoding"])
    gen.check_plain_decoding(tokenizer, model, prompts[0], decoding.do_sample)
    # run_pass also checks its own metadata. Pre-write it atomically, since its
    # normal first write can itself be interrupted. The local cache mount may
    # change after requeue, but the verified checkpoint and runtime may not.
    work_meta = work.with_suffix(".meta.json")
    expected = {
        "pass_id": identity["pass_id"], "prompt_sha256": prompt_hash, "decoding": identity["decoding"],
        "seed": identity["seed"], "batch_prompts": identity["batch_prompts"],
        "n_items": len(items), "environment": env,
    }
    if work_meta.exists():
        old = json.loads(work_meta.read_text())
        if not isinstance(old, dict) or {k: v for k, v in old.items() if k != "model"} != expected:
            raise ValueError(f"{work_meta}: private checkpoint belongs to a different pass or runtime")
    elif work.exists():
        raise ValueError(f"{work_meta}: missing metadata for private checkpoint")
    _atomic_json(work_meta, {**expected, "model": model.name_or_path})
    return gen.run_pass(tokenizer, model, items, prompts, decoding, work,
                        seed=identity["seed"], batch_prompts=identity["batch_prompts"],
                        progress=progress)


def _read_meta(path, identity):
    meta = json.loads(path.read_text())
    if (not isinstance(meta, dict) or "runtime" not in meta
            or {k: v for k, v in meta.items() if k != "runtime"} != identity):
        raise ValueError(f"{path}: pass provenance differs; use a different output root")
    return meta


def _common(identity):
    return {k: identity[k] for k in ("schema_version", "model", "revision", "task", "stage",
                                      "pass", "pass_id")}


def _read_timing(path, identity):
    timing = json.loads(path.read_text())
    if (not isinstance(timing, dict) or any(timing.get(k) != v for k, v in _common(identity).items())
            or type(timing.get("complete")) is not bool
            or not isinstance(timing.get("attempts"), list) or not timing["attempts"]):
        raise ValueError(f"{path}: invalid timing identity or attempt history")
    limit = identity["n_items"] * identity["decoding"]["n"]
    attempts = timing["attempts"]
    for i, a in enumerate(attempts, 1):
        if (not isinstance(a, dict) or a.get("number") != i or
                a.get("complete") is not (timing["complete"] and i == len(attempts)) or
                not all(type(a.get(k)) in (int, float) and math.isfinite(a[k]) and a[k] >= 0
                        for k in ("generation_seconds", "worker_seconds", "started_unix")) or
                type(a.get("completions")) is not int or not 0 <= a["completions"] <= limit or
                type(a.get("tokens")) is not int or not 0 <= a["tokens"] <= a["completions"] * 1024):
            raise ValueError(f"{path}: invalid timing record for attempt {i}")
    return timing


def _verify_seal(artifact, items, meta, timing):
    if (not timing["complete"] or meta["runtime"] is None
            or timing.get("meta_sha256") != _fingerprint(meta)):
        raise ValueError(f"{artifact}: inconsistent completion metadata")
    if not artifact.is_file():
        raise ValueError(f"{artifact}: completed artifact is missing")
    if validate_rows(artifact, items, meta["decoding"]["n"]) != timing.get("output_sha256"):
        raise ValueError(f"{artifact}: completed output checksum differs")


def verify_published(output: Path, items: list[dict], identity: dict) -> tuple[dict, dict]:
    """CPU/read-only integrity check. `items, identity = prepare(args)` from the worker CLI."""
    meta = _read_meta(output.with_suffix(".meta.json"), identity)
    timing = _read_timing(output.with_suffix(".timing.json"), identity)
    _verify_seal(output, items, meta, timing)
    return meta, timing


def run(args) -> Path:
    items, identity = prepare(args)
    output = args.out / args.model.split("/")[-1] / f"{args.task}_{args.stage}.{args.name}.jsonl"
    meta_path, timing_path = (output.with_suffix(s) for s in (".meta.json", ".timing.json"))
    work = output.parent / f".{output.stem}.work" / "rows.jsonl"
    n = identity["decoding"]["n"]
    with pass_lock(work.parent):
        if meta_path.exists():
            meta = _read_meta(meta_path, identity)
        else:
            if output.exists() or work.exists() or work.with_suffix(".meta.json").exists() or timing_path.exists():
                raise ValueError(f"{meta_path}: missing metadata for existing artifacts")
            meta = {**identity, "runtime": None}
            _atomic_json(meta_path, meta)
        if timing_path.exists():
            timing = _read_timing(timing_path, identity)
        else:
            if output.exists() or work.exists() or meta["runtime"] is not None:
                raise ValueError(f"{timing_path}: missing timing for existing artifacts")
            timing = {**_common(identity), "complete": False, "attempts": []}

        if output.exists() or timing["complete"]:
            # Timing is committed before the final rename. Recover precisely that
            # window without loading a model or appending a spurious zero-time run.
            artifact = output if output.exists() else work
            _verify_seal(artifact, items, meta, timing)
            if artifact == work:
                os.replace(work, output)
            return output
        if work.exists():
            if meta["runtime"] is None:
                raise ValueError(f"{work}: partial output without verified generation metadata")
            validate_rows(work, items, n, partial=True)

        start = time.monotonic()
        attempt = {"number": len(timing["attempts"]) + 1, "complete": False,
                   "started_unix": time.time(), "worker_seconds": 0., "generation_seconds": 0.,
                   "completions": 0, "tokens": 0,
                   "slurm": {k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID",
                             "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT") if k in os.environ}}
        timing["attempts"].append(attempt)
        _atomic_json(timing_path, timing)

        def progress(stats):
            attempt.update(worker_seconds=time.monotonic() - start,
                           generation_seconds=stats["seconds"], completions=stats["new_completions"],
                           tokens=stats["new_tokens"])
            _atomic_json(timing_path, timing)

        try:
            stats = _generate(identity, items, work, meta, meta_path, progress)
            attempt.update(generation_seconds=stats["seconds"], completions=stats["completions"],
                           tokens=stats["tokens"])
            output_hash = validate_rows(work, items, n)
            with work.open("rb") as f:
                os.fsync(f.fileno())
        except BaseException as e:
            attempt.update(worker_seconds=time.monotonic() - start, error=type(e).__name__)
            _atomic_json(timing_path, timing)
            raise
        attempt.update(complete=True, worker_seconds=time.monotonic() - start)
        timing.update(complete=True, output_sha256=output_hash, meta_sha256=_fingerprint(meta))
        _atomic_json(timing_path, timing)
        os.replace(work, output)
    return output


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--revision", required=True)
    cli.add_argument("--task", choices=TASKS, required=True)
    cli.add_argument("--stage", choices=("dev", "test"), required=True)
    cli.add_argument("--pass", dest="name", required=True)
    cli.add_argument("--data", type=Path, default=Path("data/e1_v1"))
    cli.add_argument("--out", type=Path, default=Path("runs/e1_v1"))
    cli.add_argument("--n-test", type=int, choices=(250, 300), default=300)
    args = cli.parse_args(argv)
    try:
        print(run(args), flush=True)
    except (OSError, ValueError, RuntimeError) as e:
        cli.exit(1, f"E1 worker: {e}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
