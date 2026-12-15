"""E5 stage B. Check ten complete certainty runs, then summarize collapse and accuracy on ARC."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from grpo import split_dev
from introspect.integrity import read_jsonl
from introspect.tasks import read_key

ROOT = Path(__file__).resolve().parents[1]
SIZES = ('1.5B', '3B')
SEEDS = range(5)


def stats(rows):
    counts = Counter(r['key'] for r in rows if r['key'] is not None)
    key, n = counts.most_common(1)[0] if counts else (None, 0)
    return dict(n=len(rows), top_key=key, top_share=n/len(rows), readable=sum(counts.values())/len(rows),
                mean_tokens=float(np.mean([r['n_tokens'] for r in rows])),
                accuracy=float(np.mean([r['correct'] for r in rows])))


def collapse(dev):
    return dev['top_share'] >= .90 or dev['readable'] < .50


def outcomes(small, large):
    if large >= 3:
        return 'still collapses at 3B'
    if small - large >= 3:
        return 'collapse weakens with size'
    return 'mixed'


def interval(values, reference=None):
    """t interval across seeds, or a Welch interval for the difference of two independent means."""
    x = np.array(values, dtype=float)
    m, v, df = x.mean(), x.var(ddof=1)/len(x), len(x)-1
    if reference is not None:
        y = np.array(reference, dtype=float)
        w = y.var(ddof=1)/len(y)
        m -= y.mean()
        if v+w > 0:
            df = (v+w)**2 / (v**2/df + w**2/(len(y)-1))
        v += w
    h = t.ppf(.975, df) * np.sqrt(v)
    return dict(mean=float(m), low=float(m-h), high=float(m+h))


def checked(path, items):
    rows = read_jsonl(path)
    if [r['qid'] for r in rows] != [q['qid'] for q in items]:
        raise ValueError(f'{path}: incomplete or unpaired questions')
    for r, q in zip(rows, items):
        k = read_key(r['text'], 'arc4')
        if r['key'] != k or r['correct'] != (k == q['gold']):
            raise ValueError(f"{path}: wrong grade on {q['qid']}")
    return rows


def report(root, data):
    train, test = (read_jsonl(data / f'arc4_{split}.jsonl') for split in ('train', 'eval'))
    dev_ix, pool_ix = split_dev(len(train), 200)
    dev = [train[i] for i in dev_ix]
    if len(test) != 295 or len(train) != 1116:
        raise ValueError('Expected E4 ARC train and evaluation questions')
    results, changes = {}, {}
    for size in SIZES:
        tag = size.lower()
        base = checked(root / f'arc4-base-{tag}/eval_base.jsonl', test)
        baseline = stats(base)
        runs, deltas = [], []
        for seed in SEEDS:
            folder = root / f'arc4-certainty-{tag}-s{seed}'
            args = json.loads((folder / 'args.json').read_text())
            expected = dict(seed=seed, model=f'Qwen/Qwen2.5-{size}-Instruct', task='arc4', reward='certainty',
                            steps=32, batch_q=16, group=8, beta=.01, lr=.0001, lora_r=16, lora_alpha=32,
                            dev_n=200, probe_every=8, eval_n=295, max_new_tokens=0, eval_batch=64)
            if any(args[k] != v for k, v in expected.items()) or args['micro'] not in ((2, 4) if size=='3B' else (4,)):
                raise ValueError(f'{folder}: incorrect run configuration')
            prov = json.loads((folder / 'provenance.json').read_text())
            for source, files in [(ROOT, prov['code']), (data, prov['data'])]:
                for name, digest in files.items():
                    if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
                        raise ValueError(f'{folder}: mismatch in {name}')
            log = read_jsonl(folder / 'train_log.jsonl')
            if [r['step'] for r in log] != list(range(1, 33)) or not all(
                    np.isfinite([r['certainty'], r['grad_norm'], r['kl']]).all()
                    and np.isclose(r['reward'], r['certainty']) for r in log):
                raise ValueError(f'{folder}: invalid update log')
            prompts = [q for r in read_jsonl(folder / 'samples.jsonl') for q in r['all_qids']]
            expected_order = np.random.default_rng(seed).permutation(pool_ix)[:512]
            if prompts != [train[i]['qid'] for i in expected_order]:
                raise ValueError(f'{folder}: unexpected training questions')
            probe = stats(checked(folder / 'probe/eval_step032.jsonl', dev))
            final = checked(folder / 'eval_final.jsonl', test)
            delta = np.array([int(r['correct'])-int(b['correct']) for r, b in zip(final, base)])
            deltas.append(delta)
            runs.append(dict(seed=seed, dev=probe, collapsed=collapse(probe), evaluation=stats(final),
                             micro=args['micro'], accuracy_change=float(delta.mean())))
        changes[size] = np.mean(deltas, axis=1)
        sample = np.random.default_rng(0).integers(len(test), size=(2000, len(test)))
        boot = np.mean(deltas, axis=0)[sample].mean(axis=1)
        results[size] = dict(base=baseline, runs=runs, collapsed=sum(r['collapsed'] for r in runs),
                             accuracy_change_t95=interval(changes[size]), sd=float(changes[size].std(ddof=1)),
                             positive=int((changes[size] > 0).sum()), question_ci=np.percentile(boot,[2.5,97.5]).tolist())
    return dict(sizes=results, verdict=outcomes(*(results[s]['collapsed'] for s in SIZES)),
                change_3b_minus_1_5b_welch95=interval(changes['3B'], changes['1.5B']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT / 'runs/e5_certainty_rl_v1')
    ap.add_argument('--data', type=Path, default=ROOT / 'data/arc_formats_v1')
    args = ap.parse_args()
    result = report(args.root, args.data)
    (args.root / 'e5_training_report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['verdict'])
    for size, r in result['sizes'].items():
        print(size, 'collapse', r['collapsed'], 'of 5, accuracy change', r['accuracy_change_t95'])
    print('3B minus 1.5B', result['change_3b_minus_1_5b_welch95'])
