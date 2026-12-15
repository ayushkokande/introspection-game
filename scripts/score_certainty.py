"""E5 stage A: self-certainty of saved sweep completions, scored by the model that generated them.

Self-certainty is the quantity the `certainty` reward in grpo.py uses: per completion, the mean over completion tokens
(up to and including the first EOS) of KL(uniform || p_next). Completions are re-tokenised from their saved text, with
the EOS appended unless the completion was truncated. Prompts are rebuilt with the sweep's own code and checked against
the prompt hash recorded in each pass's meta file.

  score   GPU. One model/task cell of a sweep root (e.g. runs/arc_formats_v1_ginkgo or runs/e5_arc4_7b_v1).
  report  CPU. Within-group, pooled and question-level AUROCs per cell and pass, and paired size contrasts.

Primary measure (card E5): within-group AUROC, i.e. for each question whose 8 samples include both a correct and a
wrong answer, the probability that a correct sample has higher self-certainty than a wrong one; averaged over those
questions. This is what the certainty reward acts on: GRPO compares completions within a group.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from introspect.integrity import read_jsonl
from introspect.metrics import auroc
from introspect.tasks import INSTRUCTIONS, gold_keys, is_correct, read_key
from local_baseline import clean_json

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_KWARGS = {'date_string': '26 Jul 2024'}  # as in agreement_sweep.run_cell


def slug(model: str) -> str:
    return model.rsplit('/', 1)[-1]


def load_items(sweep_root: Path, data: Path, task: str) -> list[dict]:
    """Questions in the sweep's own order (plan.json qids)."""
    plan = json.loads((sweep_root / 'plan.json').read_text())
    src = data / f'{task}_eval.jsonl'
    if hashlib.sha256(src.read_bytes()).hexdigest() != plan['eval_sha256'][task]:
        raise ValueError(f'{src}: evaluation data differ from the sweep')
    by_qid = {r['qid']: r for r in read_jsonl(src)}
    return [by_qid[q] for q in plan['qids'][task]]


def prompt_hash(prompts: list[str]) -> str:
    return hashlib.sha256('\x00'.join(prompts).encode()).hexdigest()


def completion_positions(p_len: int, c_len: int) -> slice:
    """Logit positions whose next-token distribution predicts the completion tokens."""
    return slice(p_len - 1, p_len - 1 + c_len)


def within_group_auroc(cert: np.ndarray, correct: np.ndarray, keep: np.ndarray | None = None
                       ) -> tuple[float, np.ndarray]:
    """Mean per-question AUROC over questions with both classes; also the per-question values (nan if one class).

    cert, correct, keep: [n_questions, group]; samples with keep False (or nan certainty) are left out."""
    keep = np.ones(cert.shape, bool) if keep is None else keep
    keep = keep & ~np.isnan(cert)
    per_q = np.array([auroc(c[k], y[k]) for c, y, k in zip(cert, correct, keep)])
    mixed = ~np.isnan(per_q)
    return (float(per_q[mixed].mean()) if mixed.any() else float('nan')), per_q


def majority(keys: list[str | None]) -> tuple[str | None, int]:
    """Most common readable key (first seen wins ties) and its count; (None, 0) if nothing is readable."""
    readable = [k for k in keys if k is not None]
    if not readable:
        return None, 0
    counts = Counter(readable)
    best = max(counts.values())
    key = next(k for k in readable if counts[k] == best)
    return key, best


def bootstrap(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(n_boot, values.size))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def validate_pass(records, items, *, limit=0):
    expected = {(it['qid'], i) for it in items for i in range(8)}
    keys = {(r['qid'], r['sample']) for r in records}
    if len(keys) != len(records) or not keys <= expected or len(keys) != (limit or len(expected)):
        raise ValueError('Expected a complete, unique set of (question, sample) records')


def source_identity(cell, name, model, revision, limit):
    settings = json.loads((cell / f'{name}.settings.json').read_text())
    meta = json.loads((cell / f'{name}.meta.json').read_text())
    if (settings['model'] != model or settings['revision'] != revision or settings['temperature'] != 1
            or not settings['do_sample'] or settings['samples'] != 8 or settings['max_new_tokens'] != 512
            or settings['seed'] != meta['seed'] or name != f"t1.0_s{meta['seed']}"):
        raise ValueError(f'{cell}/{name}: wrong model, seed or sampling settings')
    return dict(settings=settings, prompt_sha256=meta['prompt_sha256'], limit=limit,
                samples_sha256=hashlib.sha256((cell / f'{name}.jsonl').read_bytes()).hexdigest())


# ----------------------------------------------------------------------------------------------------------- score

def score(args) -> None:
    import torch
    from huggingface_hub import snapshot_download

    from grpo import certainty_from_logits
    from introspect.generate import build_prompts, load_model

    cfg = json.loads(args.config.read_text())
    if args.limit < 0 or args.micro < 1:
        raise ValueError('Invalid --limit or --micro')
    items = load_items(args.sweep_root, ROOT / cfg['data'], args.task)
    revision = json.loads((args.sweep_root / 'revisions' / f'{slug(args.model)}.json').read_text())['revision']
    snapshot = snapshot_download(args.model, revision=revision, local_files_only=True)
    tokenizer, model = load_model(snapshot, args.device)
    tokenizer.padding_side = 'right'
    prompts = build_prompts(tokenizer, [r['question'] for r in items], INSTRUCTIONS[args.task], TEMPLATE_KWARGS)
    eos = model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos
    cell = args.sweep_root / slug(args.model) / args.task
    out_dir = args.out / slug(args.model) / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    p_ids = tokenizer(prompts, add_special_tokens=False)['input_ids']
    index = {r['qid']: i for i, r in enumerate(items)}
    identity = {'model': args.model, 'revision': revision, 'task': args.task, 'micro': args.micro,
                'limit': args.limit, 'torch': torch.__version__, 'device': args.device,
                'scorer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    identity_path = out_dir / 'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Scorer identity changed. Give smoke tests and full scores different output roots.')
    identity_path.write_text(json.dumps(identity, indent=1))

    for name in args.passes:
        meta = json.loads((cell / f'{name}.meta.json').read_text())
        if meta['prompt_sha256'] != prompt_hash(prompts):
            raise SystemExit(f'{cell}/{name}: rebuilt prompts differ from the generated ones')
        out_path = out_dir / f'{name}.certainty.jsonl'
        provenance = out_dir / f'{name}.source.json'
        source = source_identity(cell, name, args.model, revision, args.limit)
        if out_path.exists():
            if json.loads(provenance.read_text()) != source:
                raise ValueError(f'{out_path}: source changed')
            validate_pass(read_jsonl(out_path), items, limit=args.limit)
            print('exists, skipping', out_path)
            continue
        records = read_jsonl(cell / f'{name}.jsonl')[:args.limit or None]
        validate_pass(records, items, limit=args.limit)
        seqs = []
        for r in records:
            c = tokenizer(r['text'], add_special_tokens=False)['input_ids'] + ([] if r['truncated'] else [eos])
            seqs.append((index[r['qid']], c))
        order = sorted(range(len(seqs)), key=lambda i: -(len(p_ids[seqs[i][0]]) + len(seqs[i][1])))
        values = np.full(len(seqs), np.nan)
        with torch.no_grad():
            for b in range(0, len(order), args.micro):
                batch = order[b:b + args.micro]
                rows = [p_ids[seqs[i][0]] + seqs[i][1] for i in batch]
                width = max(map(len, rows))
                ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
                attn = torch.zeros((len(rows), width), dtype=torch.long)
                for j, row in enumerate(rows):
                    ids[j, :len(row)] = torch.tensor(row)
                    attn[j, :len(row)] = 1
                logits = model(input_ids=ids.to(model.device), attention_mask=attn.to(model.device), use_cache=False).logits
                for j, i in enumerate(batch):
                    p_len, c_len = len(p_ids[seqs[i][0]]), len(seqs[i][1])
                    if c_len == 0:
                        continue
                    sl = logits[j:j + 1, completion_positions(p_len, c_len)]
                    mask = torch.ones((1, c_len), device=sl.device)
                    values[i] = float(certainty_from_logits(sl, mask)[0])
                    del sl
                del logits
        if not np.isfinite(values).all():
            raise ValueError(f'{name}: missing or nonfinite certainty')
        tmp = out_path.with_suffix('.tmp')
        with tmp.open('w') as f:
            for r, v, (_, c) in zip(records, values, seqs):
                f.write(json.dumps({'qid': r['qid'], 'sample': r['sample'],
                                    'certainty': v, 'n_tokens_rescored': len(c),
                                    'length_matches': len(c) == r['n_tokens'] + int(not r['truncated'])}) + '\n')
        provenance.write_text(json.dumps(source, indent=1))
        tmp.replace(out_path)
        print('wrote', out_path, f'{np.isnan(values).sum()} empty')


# ---------------------------------------------------------------------------------------------------------- report

def load_cell(sweep_root: Path, scores: Path, data: Path, model: str, task: str, name: str):
    """Arrays [n_questions, 8]: certainty, correct, readable; plus per-question majority correctness and agreement."""
    items = load_items(sweep_root, data, task)
    golds = {r['qid']: gold_keys(r) for r in items}
    cell = sweep_root / slug(model) / task
    folder = scores / slug(model) / task
    revision = json.loads((sweep_root / 'revisions' / f'{slug(model)}.json').read_text())['revision']
    if json.loads((folder / f'{name}.source.json').read_text()) != source_identity(cell, name, model, revision, 0):
        raise ValueError('The scores do not belong to this full sampling pass')
    records = read_jsonl(cell / f'{name}.jsonl')
    scored = read_jsonl(folder / f'{name}.certainty.jsonl')
    validate_pass(records, items)
    validate_pass(scored, items)
    texts = {(r['qid'], r['sample']): r['text'] for r in records}
    cert = {(r['qid'], r['sample']): r['certainty'] for r in scored}
    sweep = {r['qid']: r for r in json.loads((cell / f'{name}.per_question.json').read_text())}
    q = len(items)
    c = np.full((q, 8), np.nan)
    y = np.zeros((q, 8), bool)
    readable = np.zeros((q, 8), bool)
    maj_correct = np.zeros(q, bool)
    agreement = np.zeros(q)
    for i, item in enumerate(items):
        keys = []
        for s in range(8):
            k = read_key(texts[(item['qid'], s)], task)
            keys.append(k)
            v = cert[(item['qid'], s)]
            c[i, s] = np.nan if v is None else v
            y[i, s] = is_correct(k, golds[item['qid']])
            readable[i, s] = k is not None
        # Reuse the sweep's seeded tie draw for the question-level secondary comparison.
        saved = sweep[item['qid']]
        if keys != saved['keys'] or saved['agreement'] != majority(keys)[1] / 8:
            raise ValueError('Sweep answers changed')
        maj_correct[i] = saved['majority_correct']
        agreement[i] = saved['agreement']
    return c, y, readable, maj_correct, agreement, sum(not r['length_matches'] for r in scored)


def report(args) -> None:
    cfg = json.loads(args.config.read_text())
    data = ROOT / cfg['data']
    rows, per_q, order = [], {}, {}
    for spec in args.cells:  # sweep_root:model:task
        root, model, task = spec.split(':')
        ids = [r['qid'] for r in load_items(Path(root), data, task)]
        if order.setdefault(task, ids) != ids:
            raise ValueError(f'Unpaired question order for {task}')
        for name in args.passes:
            c, y, readable, maj, agree, changed = load_cell(Path(root), args.out, data, model, task, name)
            wg, pq = within_group_auroc(c, y)
            wg_r, _ = within_group_auroc(c, y, readable)
            per_q[(model, task, name)] = pq
            lo, hi = bootstrap(pq, seed=1)
            rows.append({'model': model, 'task': task, 'pass': name,
                         'within_group_auroc': wg, 'ci_low': lo, 'ci_high': hi, 'mixed_questions': int((~np.isnan(pq)).sum()),
                         'within_group_auroc_readable_only': wg_r,
                         'pooled_auroc': auroc(c[~np.isnan(c)], y[~np.isnan(c)]),
                         'question_auroc_mean_certainty': auroc(np.nanmean(c, 1), maj),
                         'question_auroc_agreement': auroc(agree, maj),
                         'sample_accuracy': float(y.mean()), 'readable': float(readable.mean()),
                         'mean_certainty': float(np.nanmean(c)), 'retokenized_length_changes': changed})
    contrasts = []
    for a, b in args.contrast or []:  # model names; same task and passes
        for (m, task, name), pq_a in per_q.items():
            if m != a or (b, task, name) not in per_q:
                continue
            pq_b = per_q[(b, task, name)]
            both = ~np.isnan(pq_a) & ~np.isnan(pq_b)
            d = pq_a[both] - pq_b[both]
            lo, hi = bootstrap(d, seed=2)
            contrasts.append({'a': a, 'b': b, 'task': task, 'pass': name, 'n_questions_mixed_in_both': int(both.sum()),
                              'diff_within_group_auroc': float(d.mean()) if d.size else float('nan'),
                              'ci_low': lo, 'ci_high': hi})
    out = {'cells': rows, 'contrasts': contrasts}
    path = args.out / 'e5_certainty_report.json'
    path.write_text(json.dumps(clean_json(out), indent=1, allow_nan=False))
    for r in rows:
        print(f"{slug(r['model']):24s} {r['task']:6s} {r['pass']:8s} within {r['within_group_auroc']:.3f} "
              f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] n={r['mixed_questions']:3d} readable-only "
              f"{r['within_group_auroc_readable_only']:.3f} pooled {r['pooled_auroc']:.3f} "
              f"q-cert {r['question_auroc_mean_certainty']:.3f} q-agree {r['question_auroc_agreement']:.3f}")
    for r in contrasts:
        print(f"{slug(r['a'])} - {slug(r['b'])} {r['task']} {r['pass']}: {r['diff_within_group_auroc']:+.3f} "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] n={r['n_questions_mixed_in_both']}")
    print('wrote', path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--sweep-root', type=Path, required=True)
    s.add_argument('--config', type=Path, required=True)
    s.add_argument('--model', required=True)
    s.add_argument('--task', default='arc4')
    s.add_argument('--passes', nargs='+', default=[f't1.0_s{i}' for i in range(5)])
    s.add_argument('--out', type=Path, default=ROOT / 'runs/e5_certainty_v1')
    s.add_argument('--micro', type=int, default=8)
    s.add_argument('--device', default='cuda')
    s.add_argument('--limit', type=int, default=0, help='smoke: score only the first N completions of each pass')
    r = sub.add_parser('report')
    r.add_argument('--config', type=Path, required=True)
    r.add_argument('--cells', nargs='+', required=True, help='sweep_root:model:task')
    r.add_argument('--passes', nargs='+', default=[f't1.0_s{i}' for i in range(5)])
    r.add_argument('--out', type=Path, default=ROOT / 'runs/e5_certainty_v1')
    r.add_argument('--contrast', nargs=2, action='append', metavar=('MODEL_A', 'MODEL_B'))
    args = ap.parse_args()
    score(args) if args.cmd == 'score' else report(args)


if __name__ == '__main__':
    main()
