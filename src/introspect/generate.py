"""Batched generation from a chat model, with resumable output.

Decoding is either greedy or plain sampling at temperature 1.0. The sampling
settings shipped with a checkpoint (top-p, top-k, repetition penalty, a lower
temperature) are switched off, and ``check_plain_decoding`` verifies that
nothing rescales or filters the logits before any output is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class Decoding:
    do_sample: bool
    n: int  # completions per prompt
    max_new_tokens: int


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, device: str):
    """Load tokenizer and model; bf16 on CUDA, float32 elsewhere."""
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model = model.to(device).eval()
    config = model.generation_config
    config.temperature = 1.0
    config.top_p = 1.0
    config.top_k = 0  # 0 switches top-k off; None falls back to the library default of 50
    config.repetition_penalty = 1.0
    return tokenizer, model


def build_prompts(tokenizer, questions: list[str], instruction: str,
                  template_kwargs: dict | None = None) -> list[str]:
    """One user turn per question, rendered with the model's own chat template."""
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{question}\n\n{instruction}"}],
            tokenize=False, add_generation_prompt=True, **(template_kwargs or {}),
        )
        for question in questions
    ]


def _eos_ids(tokenizer, model) -> set[int]:
    ids = model.generation_config.eos_token_id
    ids = set(ids) if isinstance(ids, (list, tuple)) else {ids}
    ids.add(tokenizer.eos_token_id)
    ids.discard(None)
    return ids


@torch.no_grad()
def check_plain_decoding(tokenizer, model, prompt: str, do_sample: bool) -> None:
    """Raise if any logits processor changes the raw logits during generation."""
    enc = tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, do_sample=do_sample, max_new_tokens=8,
                         return_dict_in_generate=True, output_scores=True, output_logits=True,
                         pad_token_id=tokenizer.pad_token_id)
    for step, (raw, processed) in enumerate(zip(out.logits, out.scores)):
        if not torch.equal(raw, processed):
            raise RuntimeError(
                f"decoding is not plain (do_sample={do_sample}): logits were modified at "
                f"step {step}; check the model's generation config"
            )


def _read_groups(path: Path, n: int) -> dict[str, list[dict]]:
    """Records already on disk, grouped by question; only complete groups are kept.

    A partly written last line (from a job killed mid-write) is ignored.
    """
    groups: dict[str, list[dict]] = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                groups.setdefault(record["qid"], []).append(record)
    return {qid: records for qid, records in groups.items() if len(records) == n}


def _check_meta(meta_path: Path, meta: dict) -> None:
    """Refuse to add to an output file that was made with a different prompt or decoding."""
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        for key in ("model", "prompt_sha256", "decoding", "seed", "batch_prompts"):
            if old.get(key) != meta.get(key):
                raise RuntimeError(
                    f"{meta_path}: existing output was made with a different {key} "
                    f"({old.get(key)!r} != {meta.get(key)!r}); use a new output directory"
                )
    else:
        meta_path.write_text(json.dumps(meta, indent=2))


def environment() -> dict:
    import transformers

    return {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "device": pick_device()}


@torch.no_grad()
def run_pass(tokenizer, model, items: list[dict], prompts: list[str], decoding: Decoding,
             out_path: Path, seed: int, batch_prompts: int, progress=None) -> dict:
    """Generate ``decoding.n`` completions per item and append them to ``out_path``.

    Items are processed longest prompt first in fixed batches. Each batch is
    seeded from ``seed`` and its batch index, so a restarted job reproduces the
    batches it has not finished. Returns timing for the work done in this call.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_hash = hashlib.sha256("\x00".join(prompts).encode()).hexdigest()
    _check_meta(out_path.with_suffix(".meta.json"),
                {"model": model.name_or_path, "prompt_sha256": prompt_hash,
                 "decoding": asdict(decoding), "seed": seed, "batch_prompts": batch_prompts,
                 "n_items": len(items), "environment": environment()})
    lengths = [len(ids) for ids in tokenizer(prompts, add_special_tokens=False)["input_ids"]]
    order = sorted(range(len(items)), key=lambda i: (-lengths[i], i))
    batches = [order[i : i + batch_prompts] for i in range(0, len(order), batch_prompts)]

    done = _read_groups(out_path, decoding.n)
    finished = [all(items[i]["qid"] in done for i in batch) for batch in batches]
    # Keep finished batches of this run and any complete groups for other questions
    # (e.g. from a run with a larger --limit); drop partial batches. Write atomically.
    unfinished = {items[i]["qid"] for batch, ok in zip(batches, finished) if not ok
                  for i in batch}
    tmp_path = out_path.with_suffix(".tmp")
    with tmp_path.open("w") as f:
        for qid, records in done.items():
            if qid not in unfinished:
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)

    eos_ids = _eos_ids(tokenizer, model)
    n_completions = n_tokens = 0
    start = time.time()
    with out_path.open("a") as f:
        for b_idx, (batch, ok) in enumerate(zip(batches, finished)):
            if ok:
                continue
            torch.manual_seed(seed * 1_000_003 + b_idx)
            enc = tokenizer([prompts[i] for i in batch], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(model.device)
            out = model.generate(**enc, do_sample=decoding.do_sample,
                                 num_return_sequences=decoding.n,
                                 max_new_tokens=decoding.max_new_tokens,
                                 pad_token_id=tokenizer.pad_token_id)
            new = out[:, enc["input_ids"].shape[1] :].tolist()
            for row, ids in enumerate(new):
                end = next((t for t, tok in enumerate(ids) if tok in eos_ids), None)
                kept = ids if end is None else ids[:end]
                record = {
                    "qid": items[batch[row // decoding.n]]["qid"],
                    "sample": row % decoding.n,
                    "text": tokenizer.decode(kept, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False),
                    "n_tokens": len(kept),
                    "truncated": end is None,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_tokens += len(kept)
            f.flush()
            n_completions += len(new)
            if progress is not None:
                progress({"batch": b_idx + 1, "batches": len(batches),
                          "new_completions": n_completions, "new_tokens": n_tokens,
                          "seconds": time.time() - start})
    return {"completions": n_completions, "tokens": n_tokens, "seconds": time.time() - start}
