"""GRPO with LoRA on one task and one reward, with greedy evaluation on held-out questions.

Rewards (the same GRPO + LoRA setup; only the reward differs):
    gold    1 if the answer matches the gold answer (RLVR, needs labels)
    vote    1 if the answer matches the majority answer of its group (TTRL, label-free)
    random  1 with probability 1/2, independent of the answer (control)

Every step samples ``group`` completions for each of ``batch_q`` training questions, scores them, normalises the
rewards within each group, and takes one on-policy gradient step (so the PPO ratio is 1 and needs no clipping), with
a per-token KL penalty toward the frozen base model (adapters switched off).

Usage:
    python scripts/grpo.py eval  --task arc --out runs/smoke/base/arc
    python scripts/grpo.py train --task arc --reward vote --out runs/smoke/arc-vote
    python scripts/grpo.py report --root runs/smoke
    python scripts/grpo.py curves --root runs/s2      # dev-set probe curves of every run
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from introspect.integrity import read_jsonl, validate_unique, validate_disjoint
from introspect.tasks import ALL_TASKS, INSTRUCTIONS, gold_keys, is_correct, read_key

MAX_NEW = {"gsm8k": 1024, "arc": 512, "yesno": 512, "trivia": 512, "math": 2048, "knk": 1024,
           "arc4": 512, "arc2": 512, "arcyn": 512}
TEMPLATE_KWARGS = {"date_string": "26 Jul 2024"}  # Llama 3.2 templates insert today's date otherwise


def load_items(data: Path, name: str) -> list[dict]:
    rows = read_jsonl(data / f"{name}.jsonl")
    validate_unique(rows, name)
    return rows


def train_split(task: str) -> str:
    return f"{task}_train"


# Arguments that define a run; resuming from a checkpoint with any of them changed is refused.
RUN_KEYS = ("task", "reward", "model", "seed", "lr", "beta", "batch_q", "group", "lora_r", "lora_alpha", "dev_n",
            "max_new_tokens", "micro")
DEV_SEED = 20261202  # fixed, so every run and seed holds out the same dev questions


def split_dev(n: int, dev_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices of a fixed dev set (held out from training, used for probes) and of the remaining training pool."""
    if not 0 <= dev_n < n:
        raise ValueError("dev_n must be nonnegative and leave a nonempty training pool")
    perm = np.random.default_rng(DEV_SEED).permutation(n)
    return np.sort(perm[:dev_n]), np.sort(perm[dev_n:])


# ---------------------------------------------------------------- generation

def eos_ids(tokenizer, model) -> list[int]:
    ids = model.generation_config.eos_token_id
    ids = set(ids) if isinstance(ids, (list, tuple)) else {ids}
    ids.add(tokenizer.eos_token_id)
    ids.discard(None)
    return sorted(ids)


def generate(model, tokenizer, prompts: list[str], n: int, max_new: int, do_sample: bool, eos: list[int]):
    """Return prompt ids (left-padded), completion ids, completion mask (through the first EOS) and texts."""
    import torch

    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    model.eval()
    with torch.no_grad():
        out = model.generate(**enc, do_sample=do_sample, num_return_sequences=n, max_new_tokens=max_new,
                             pad_token_id=tokenizer.pad_token_id, use_cache=True)
    p_len = enc["input_ids"].shape[1]
    comp = out[:, p_len:]
    is_eos = torch.isin(comp, torch.tensor(eos, device=comp.device))
    before = is_eos.cumsum(1) == 0
    mask = before | (is_eos & (is_eos.cumsum(1) == 1))  # tokens up to and including the first EOS
    truncated = ~is_eos.any(1)
    texts = [tokenizer.decode(c[b], skip_special_tokens=True) for c, b in zip(comp, before)]
    prompt_ids = enc["input_ids"].repeat_interleave(n, 0)
    prompt_mask = enc["attention_mask"].repeat_interleave(n, 0)
    return prompt_ids, prompt_mask, comp, mask, truncated, texts


# ---------------------------------------------------------------- evaluation

def evaluate(model, tokenizer, items: list[dict], task: str, max_new: int, batch: int, out_dir: Path,
             tag: str) -> dict:
    from introspect.generate import build_prompts

    validate_unique(items, tag)
    eos = eos_ids(tokenizer, model)
    prompts = build_prompts(tokenizer, [it["question"] for it in items], INSTRUCTIONS[task], TEMPLATE_KWARGS)
    order = sorted(range(len(items)), key=lambda i: -len(prompts[i]))
    records = [None] * len(items)
    start = time.time()
    for b in range(0, len(order), batch):
        idx = order[b : b + batch]
        _, _, _, mask, trunc, texts = generate(model, tokenizer, [prompts[i] for i in idx], 1, max_new, False, eos)
        for j, i in enumerate(idx):
            key = read_key(texts[j], task)
            records[i] = {"qid": items[i]["qid"], "key": key, "correct": is_correct(key, gold_keys(items[i])),
                          "n_tokens": int(mask[j].sum()), "truncated": bool(trunc[j]), "text": texts[j]}
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"eval_{tag}.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"tag": tag, "task": task, "n": len(records),
               "accuracy": float(np.mean([r["correct"] for r in records])),
               "readable": float(np.mean([r["key"] is not None for r in records])),
               "truncated": float(np.mean([r["truncated"] for r in records])),
               "mean_tokens": float(np.mean([r["n_tokens"] for r in records])),
               "seconds": time.time() - start}
    (out_dir / f"eval_{tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return summary


# ---------------------------------------------------------------- rewards

def compute_rewards(keys: list[str | None], correct: list[bool], group: int, kind: str,
                    rng: np.random.Generator, certainty: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rewards per completion and, per completion, whether it matches its group's majority answer.

    format     1 if the completion has a readable boxed answer, whatever its content (control for vote's
               format component: an unreadable answer never agrees with anyone)
    certainty  self-certainty of the completion under the current policy (Intuitor-style, label-free); the
               values are computed by ``sequence_self_certainty`` and passed in
    """
    n = len(keys)
    agree = np.zeros(n, dtype=bool)
    for g in range(0, n, group):
        readable = [k for k in keys[g : g + group] if k is not None]
        if readable:
            counts = Counter(readable)
            top = max(counts.values())
            majority = next(k for k in readable if counts[k] == top)  # ties: first to appear
            agree[g : g + group] = [k == majority for k in keys[g : g + group]]
    if kind == "gold":
        r = np.array(correct, dtype=float)
    elif kind == "vote":
        r = agree.astype(float)
    elif kind == "zero":
        r = np.zeros(n, dtype=float)
    elif kind == "format":
        r = np.array([k is not None for k in keys], dtype=float)
    elif kind == "certainty":
        if certainty is None or len(certainty) != n:
            raise ValueError("certainty reward needs one self-certainty value per completion")
        r = np.asarray(certainty, dtype=float)
    elif kind == "random":
        r = (rng.random(n) < 0.5).astype(float)
    else:
        raise ValueError(kind)
    return r, agree


def group_advantages(r: np.ndarray, group: int) -> np.ndarray:
    g = r.reshape(-1, group)
    return ((g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-4)).reshape(-1)


def reward_diagnostics(keys, correct, group):
    """Gold is diagnostic only: it never enters the vote/random optimization reward."""
    gold = np.asarray(correct, dtype=float)
    vote, _ = compute_rewards(keys, correct, group, "vote", np.random.default_rng(0))
    ga = group_advantages(gold, group).reshape(-1, group)
    va = group_advantages(vote, group).reshape(-1, group)
    dot = (ga * va).mean(1)
    return {"any_correct_groups": float(gold.reshape(-1, group).any(1).mean()),
            "gold_signal_groups": float((np.ptp(ga, axis=1) > 0).mean()),
            "vote_signal_groups": float((np.ptp(va, axis=1) > 0).mean()),
            "vote_gold_aligned_groups": float((dot > 1e-8).mean()),
            "vote_gold_opposed_groups": float((dot < -1e-8).mean()),
            "vote_gold_advantage_dot": float(dot.mean())}


def certainty_from_logits(logits, mask):
    """Mean self-certainty per sequence: KL(uniform || p) averaged over the masked tokens.

    KL(U || p) = -log V - mean_v log p_v; it is 0 for a uniform next-token distribution and grows as the
    distribution sharpens. logits: [B, T, V]; mask: [B, T] (1 on completion tokens).
    """
    import math

    import torch
    logp = torch.log_softmax(logits.float(), -1)
    per_tok = -math.log(logits.shape[-1]) - logp.mean(-1)
    return (per_tok * mask).sum(1) / mask.sum(1).clamp(min=1)


def sequence_self_certainty(model, ids, attn, p_len: int, c_mask, micro: int):
    """Self-certainty of each sampled completion under the current policy (adapters on, no gradient)."""
    import torch
    out = torch.zeros(ids.shape[0], device=ids.device)
    with torch.no_grad():
        for b in range(0, ids.shape[0], micro):
            sl = slice(b, b + micro)
            t_len = int(c_mask[sl].sum(1).max())
            if t_len == 0:
                continue
            mb_attn = attn[sl, : p_len + t_len]
            pos = (mb_attn.cumsum(-1) - 1).clamp(min=0)
            logits = model(input_ids=ids[sl, : p_len + t_len], attention_mask=mb_attn, position_ids=pos,
                           use_cache=False, logits_to_keep=t_len + 1).logits[:, :-1]
            out[sl] = certainty_from_logits(logits, c_mask[sl, :t_len].float())
            del logits
    return out


def policy_loss(lp, ref, advantages, mask, total, beta):
    """One on-policy update; total is the FULL batch token count, also for microbatches."""
    import torch
    diff = ref - lp
    kl = torch.exp(diff) - diff - 1
    return ((-advantages[:, None] * lp + beta * kl) * mask).sum() / total, (kl.detach() * mask).sum()


def run_provenance(args):
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), *sorted((root / "src/introspect").glob("*.py"))]
    return {"schema": 2, "packages": {k: version(k) for k in ("torch", "transformers", "numpy")}, "code": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            "data": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (Path(args.data) / f"{args.task}_train.jsonl", Path(args.data) / f"{args.task}_eval.jsonl")}}


# ---------------------------------------------------------------- training

def token_logps(model, ids, attn, p_len: int, t_len: int):
    """Log-probabilities of the completion tokens ids[:, p_len:p_len+t_len]."""
    import torch

    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False,
                   logits_to_keep=t_len + 1).logits[:, :-1].float()
    target = ids[:, p_len : p_len + t_len]
    return torch.gather(logits, 2, target.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)


def cmd_train(args) -> None:
    import torch

    from introspect.generate import build_prompts, check_plain_decoding, load_model, pick_device
    from introspect.lora import add_lora, lora_disabled, lora_state, load_lora_state

    all_train = load_items(Path(args.data), train_split(args.task))
    heldout = load_items(Path(args.data), f"{args.task}_eval")
    validate_disjoint(all_train, heldout, args.task)
    dev_idx, pool_idx = split_dev(len(all_train), args.dev_n)
    provenance = run_provenance(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_args = {k: getattr(args, k) for k in RUN_KEYS}
    run_args["provenance"] = provenance
    identity = out / "run_identity.json"
    if identity.exists():
        if json.loads(identity.read_text()) != run_args:
            raise SystemExit("run arguments, data, environment or source changed; use a new --out")
    elif any(out.iterdir()):
        raise SystemExit("existing output has no current provenance; use a new --out")
    else:
        identity.write_text(json.dumps(run_args, indent=2))
    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu").get("args")
        if saved != run_args:
            raise SystemExit(f"{ckpt} was made with different arguments: {saved} vs {run_args}; use a new --out")
    else:
        (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
        (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    device = pick_device()
    tokenizer, model = load_model(args.model, device)
    probe_prompt = build_prompts(tokenizer, ["What is 2 + 3?"], INSTRUCTIONS[args.task], TEMPLATE_KWARGS)[0]
    check_plain_decoding(tokenizer, model, probe_prompt, do_sample=True)
    check_plain_decoding(tokenizer, model, probe_prompt, do_sample=False)
    torch.manual_seed(args.seed)  # LoRA A-matrix init; the same seed gives the same init in every arm
    params = add_lora(model, args.lora_r, args.lora_alpha)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    eos = eos_ids(tokenizer, model)
    max_new = args.max_new_tokens or MAX_NEW[args.task]

    dev = [all_train[i] for i in dev_idx]
    train = [all_train[i] for i in pool_idx]
    order = np.random.default_rng(args.seed).permutation(len(train))

    def probe(step: int) -> None:
        """Greedy accuracy, length and truncation on the fixed dev set, before update ``step``."""
        if not dev:
            return
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        s = evaluate(model, tokenizer, dev, args.task, max_new, args.eval_batch, out / "probe", f"step{step:03d}")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        with (out / "probe_log.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, **s}) + "\n")
    start_step = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu")
        load_lora_state(model, state["lora"])
        opt.load_state_dict(state["opt"])
        start_step = state["step"]
        if start_step > args.steps:
            raise SystemExit(f"checkpoint is at step {start_step}, past --steps {args.steps}")
        print(f"resumed at step {start_step}", flush=True)

    # Replayed steps must not leave duplicate/partial log lines after preemption.
    for name in ("train_log.jsonl", "samples.jsonl", "probe_log.jsonl"):
        path = out / name
        if path.exists():
            kept = {}
            lines = path.read_text().splitlines()
            for i, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if i == len(lines) - 1:
                        continue
                    raise
                if row["step"] <= start_step:
                    kept[row["step"]] = row
            temp = path.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(kept[k]) + "\n" for k in sorted(kept)))
            os.replace(temp, path)
    log = (out / "train_log.jsonl").open("a")
    samples = (out / "samples.jsonl").open("a")
    for step in range(start_step, args.steps):
        if args.probe_every and step % args.probe_every == 0:
            probe(step)
        t0 = time.time()
        idx = [order[(step * args.batch_q + j) % len(order)] for j in range(args.batch_q)]
        items = [train[i] for i in idx]
        prompts = build_prompts(tokenizer, [it["question"] for it in items], INSTRUCTIONS[args.task],
                                TEMPLATE_KWARGS)
        torch.manual_seed(args.seed * 1_000_003 + step)
        p_ids, p_mask, comp, c_mask, trunc, texts = generate(model, tokenizer, prompts, args.group, max_new,
                                                             True, eos)
        t_gen = time.time() - t0
        keys = [read_key(t, args.task) for t in texts]
        golds = [gold_keys(it) for it in items for _ in range(args.group)]
        correct = [is_correct(k, g) for k, g in zip(keys, golds)]
        rng = np.random.default_rng([args.seed, step])
        ids = torch.cat([p_ids, comp], 1)
        c_mask_f = c_mask.float()
        attn = torch.cat([p_mask, c_mask.long()], 1)
        certainty = None
        if args.reward == "certainty":
            model.eval()
            certainty = sequence_self_certainty(model, ids, attn, p_ids.shape[1], c_mask, args.micro).cpu().numpy()
        r, agree = compute_rewards(keys, correct, args.group, args.reward, rng, certainty)
        adv = torch.tensor(group_advantages(r, args.group), device=device, dtype=torch.float32)

        total = c_mask_f.sum().clamp(min=1)
        p_len = p_ids.shape[1]
        model.train()
        opt.zero_grad(set_to_none=True)
        kl_sum = 0.0
        for b in range(0, ids.shape[0], args.micro):
            sl = slice(b, b + args.micro)
            t_len = int(c_mask[sl].sum(1).max())
            if t_len == 0:
                continue
            mb_ids, mb_attn = ids[sl, : p_len + t_len], attn[sl, : p_len + t_len]
            m = c_mask_f[sl, :t_len]
            with torch.no_grad(), lora_disabled(model):
                ref = token_logps(model, mb_ids, mb_attn, p_len, t_len)
            lp = token_logps(model, mb_ids, mb_attn, p_len, t_len)
            loss, kl_value = policy_loss(lp, ref, adv[sl], m, total, args.beta)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss at step {step + 1}")
            loss.backward()
            kl_sum += float(kl_value)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        opt.step()

        lengths = c_mask.sum(1).float()
        rec = {"step": step + 1, "reward": float(r.mean()), "train_acc": float(np.mean(correct)),
               "agree": float(agree.mean()), "readable": float(np.mean([k is not None for k in keys])),
               "signal_groups": float((r.reshape(-1, args.group).std(1) > 0).mean()),
               "mean_tokens": float(lengths.mean()), "truncated": float(trunc.float().mean()),
               "kl": kl_sum / float(total), "grad_norm": grad_norm, "sec_gen": t_gen,
               "sec_total": time.time() - t0,
               "certainty": None if certainty is None else float(np.mean(certainty)),
               "gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0}
        rec.update(reward_diagnostics(keys, correct, args.group))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        g = args.group
        samples.write(json.dumps({"step": step + 1, "qid": items[0]["qid"], "reward": r[:g].tolist(),
                                  "n_tokens": lengths[:g].int().tolist(), "keys": keys[:g],
                                  "correct": correct[:g], "all_qids": [it["qid"] for it in items],
                                  "all_keys": keys, "all_correct": correct, "all_rewards": r.tolist(),
                                  "texts": [t[:3000] for t in texts[:g]]}, ensure_ascii=False) + "\n")
        samples.flush()
        print(json.dumps(rec), flush=True)
        if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
            tmp = out / "ckpt.tmp"
            torch.save({"lora": lora_state(model), "opt": opt.state_dict(), "step": step + 1, "args": run_args}, tmp)
            os.replace(tmp, ckpt)
    log.close()
    samples.close()
    if args.probe_every:
        probe(args.steps)

    torch.save(lora_state(model), out / "lora.pt")
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    if args.eval_n:
        evaluate(model, tokenizer, load_items(Path(args.data), f"{args.task}_eval")[: args.eval_n], args.task,
                 max_new, args.eval_batch, out, "final")


def cmd_eval(args) -> None:
    """Greedy evaluation of the base model, or of base + a trained adapter (``--lora``), on ``--split``."""
    import torch

    from introspect.generate import load_model, pick_device
    from introspect.lora import add_lora, load_lora_state

    split = args.split or f"{args.task}_eval"
    items = load_items(Path(args.data), split)
    tokenizer, model = load_model(args.model, pick_device())
    tag = "base"
    if args.lora:
        add_lora(model, args.lora_r, args.lora_alpha)
        load_lora_state(model, torch.load(args.lora, map_location="cpu"))
        tag = "lora"
    max_new = args.max_new_tokens or MAX_NEW[args.task]
    split = args.split or f"{args.task}_eval"
    items = load_items(Path(args.data), split)
    evaluate(model, tokenizer, items[: args.eval_n] if args.eval_n else items, args.task, max_new, args.eval_batch,
             Path(args.out), tag if split == f"{args.task}_eval" else f"{tag}_{split}")


# ---------------------------------------------------------------- report

def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = (b[idx] - a[idx]).mean(1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def cmd_report(args) -> None:
    root = Path(args.root)

    def load(path: Path) -> dict[str, bool]:
        rows = read_jsonl(path)
        validate_unique(rows, str(path), questions=False)
        return {r["qid"]: r["correct"] for r in rows}

    print("Intervals are conditional on these trained runs; they do not cover training-seed variance.")
    print("task    arm     acc    vs base [95% CI, paired]   readable  tokens  (seed 0 only)")
    for task in ALL_TASKS:
        base_path = root / "base" / task / "eval_base.jsonl"
        if not base_path.exists():
            continue
        base = load(base_path)
        qids = sorted(base)
        a = np.array([base[q] for q in qids], dtype=float)
        s = json.loads((root / "base" / task / "eval_base.json").read_text())
        print(f"{task:7} base    {100 * a.mean():5.1f}                              "
              f"{100 * s['readable']:5.1f}  {s['mean_tokens']:6.0f}")
        arms = {}
        for arm in ("gold", "vote", "random"):
            p = root / f"{task}-{arm}" / "eval_final.jsonl"
            if not p.exists():
                continue
            run = load(p)
            if set(run) != set(base):
                raise ValueError(f"{p}: evaluation question IDs differ from base")
            b = np.array([run[q] for q in qids], dtype=float)
            arms[arm] = b
            lo, hi = paired_ci(a, b)
            s = json.loads((root / f"{task}-{arm}" / "eval_final.json").read_text())
            print(f"{task:7} {arm:7} {100 * b.mean():5.1f}  {100 * (b.mean() - a.mean()):+5.1f} "
                  f"[{100 * lo:+5.1f}, {100 * hi:+5.1f}]          {100 * s['readable']:5.1f}  {s['mean_tokens']:6.0f}")
        for left, right in (("vote", "random"), ("gold", "random"), ("vote", "gold")):
            if left in arms and right in arms:
                lo, hi = paired_ci(arms[right], arms[left])
                print(f"  {left} - {right}: {100 * (arms[left] - arms[right]).mean():+.1f} "
                      f"[{100 * lo:+.1f}, {100 * hi:+.1f}] pp")


def cmd_curves(args) -> None:
    """Dev-set probe curves (accuracy, mean tokens) of every run under ``root``; the last row per step wins."""
    for log in sorted(Path(args.root).glob("**/probe_log.jsonl")):
        rows = {}
        with log.open() as f:
            for line in f:
                r = json.loads(line)
                rows[r["step"]] = r
        steps = sorted(rows)
        acc = " ".join(f"{100 * rows[s]['accuracy']:5.1f}" for s in steps)
        tok = " ".join(f"{rows[s]['mean_tokens']:5.0f}" for s in steps)
        print(f"{log.parent.relative_to(args.root)}\n  steps {' '.join(f'{s:5d}' for s in steps)}"
              f"\n  acc   {acc}\n  tok   {tok}")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True, choices=ALL_TASKS)
        p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
        p.add_argument("--data", default="data")
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--max-new-tokens", type=int, default=0, help="0: per-task default")
        p.add_argument("--eval-n", type=int, default=300,
                       help="train: final test eval size (0 skips it); eval: 0 means all questions")
        p.add_argument("--eval-batch", type=int, default=64)
    e = sub.choices["eval"]
    e.add_argument("--lora", default="", help="adapter file (lora.pt) to load on top of the base model")
    e.add_argument("--lora-r", type=int, default=16)
    e.add_argument("--lora-alpha", type=float, default=32)
    e.add_argument("--split", default="", help="data file name without .jsonl (default: <task>_eval)")
    t = sub.choices["train"]
    t.add_argument("--reward", required=True, choices=("gold", "vote", "random", "zero", "format", "certainty"))
    t.add_argument("--steps", type=int, default=32)
    t.add_argument("--batch-q", type=int, default=16)
    t.add_argument("--group", type=int, default=8)
    t.add_argument("--micro", type=int, default=4)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lora-alpha", type=float, default=32)
    t.add_argument("--beta", type=float, default=0.001)
    t.add_argument("--ckpt-every", type=int, default=8)
    t.add_argument("--dev-n", type=int, default=100, help="training questions held out as the probe dev set")
    t.add_argument("--probe-every", type=int, default=8, help="probe the dev set every N updates (0: off)")
    r = sub.add_parser("report")
    r.add_argument("--root", default="runs/smoke")
    c = sub.add_parser("curves")
    c.add_argument("--root", required=True)
    args = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "report": cmd_report, "curves": cmd_curves}[args.cmd](args)


if __name__ == "__main__":
    main()
