"""Report paired dev contrasts for prepared pilots, or corrected TriviaQA test contrasts.

Intervals resample questions conditional on seed 0; no training-seed uncertainty.
No automatic hyperparameter selection or downstream submission.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from grpo import paired_ci
from introspect.integrity import read_jsonl, validate_unique


def predictions(path):
    rows = read_jsonl(path)
    validate_unique(rows, str(path), questions=False)
    return {r['qid']: r for r in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('runs/review_v1'))
    ap.add_argument('--stage', choices=('pilot', 'trivia'), default='pilot')
    args = ap.parse_args()
    root = args.root / args.stage
    task = 'gsm8k' if args.stage == 'pilot' else 'trivia'
    base_file = root / f'{task}-gold/probe/eval_step000.jsonl' if args.stage == 'pilot' else root / 'trivia-base/eval_base.jsonl'
    base = predictions(base_file)
    qids = sorted(base)
    all_preds = {'base': base}
    for arm in ('gold', 'vote', 'random'):
        name = 'probe/eval_step032.jsonl' if args.stage == 'pilot' else 'eval_final.jsonl'
        all_preds[arm] = predictions(root / f'{task}-{arm}' / name)
        if set(all_preds[arm]) != set(base):
            raise ValueError(f'{arm}: evaluation IDs differ')
        logs = read_jsonl(root / f'{task}-{arm}/train_log.jsonl')
        if [r['step'] for r in logs] != list(range(1, 33)):
            raise ValueError(f'{arm}: incomplete or duplicate training steps')
        if args.stage == 'pilot' and predictions(root / f'{task}-{arm}/probe/eval_step000.jsonl') != base:
            raise ValueError(f'{arm}: base dev predictions differ')
        end = logs[-1]
        print(arm, json.dumps({k: end[k] for k in ('kl', 'grad_norm', 'any_correct_groups',
               'vote_signal_groups', 'vote_gold_aligned_groups', 'vote_gold_opposed_groups')}))
    arrays = {k: np.array([r[q]['correct'] for q in qids], dtype=float) for k, r in all_preds.items()}
    print(f'{task}, {args.stage}, n={len(qids)}, SEED 0 ONLY; descriptive, not a confirmation test.')
    for arm, rows in all_preds.items():
        print(f'{arm}: accuracy {100*arrays[arm].mean():.2f}%, mean tokens '
              f'{np.mean([r["n_tokens"] for r in rows.values()]):.1f}')
    for left, right in [('gold','base'), ('vote','base'), ('random','base'),
                        ('gold','random'), ('vote','random'), ('vote','gold')]:
        lo, hi = paired_ci(arrays[right], arrays[left])
        print(f'{left} - {right}: {100*(arrays[left]-arrays[right]).mean():+.2f} '
              f'[{100*lo:+.2f}, {100*hi:+.2f}] pp')


if __name__ == '__main__':
    main()
