"""Resumable, offline local agreement pilot on the six existing datasets.

50 questions/task; one greedy answer and one group of 8 T=1 samples. The
judge-based open-ended experiment is separate. No training or paid services.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from introspect.integrity import read_jsonl, validate_disjoint, validate_unique
from introspect.metrics import auroc, bootstrap_ci
from introspect.tasks import TASKS, INSTRUCTIONS, gold_keys, is_correct, read_key

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
LIMITS = {'gsm8k': 1024, 'arc': 512, 'yesno': 512, 'trivia': 512, 'math': 2048, 'knk': 1024}
# Short tasks first, to verify the full pipeline and get useful timings early.
ORDER = ('arc', 'yesno', 'trivia', 'gsm8k', 'knk', 'math')


def clean_json(obj):
    if isinstance(obj, dict): return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not math.isfinite(obj): return None
    return obj


def write_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(clean_json(obj), indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def select_questions(rows, n, seed):
    validate_unique(rows, 'eval selection')
    if n > len(rows): raise ValueError('too few questions')
    idx = sorted(np.random.default_rng(seed).permutation(len(rows))[:n])
    return [rows[i] for i in idx]


def groups(path, qids, n):
    result = {}
    for row in read_jsonl(path):
        if row['qid'] not in qids: raise ValueError(f'unexpected question in {path}')
        result.setdefault(row['qid'], []).append(row)
    if set(result) != set(qids): raise ValueError(f'incomplete question set in {path}')
    for qid, records in result.items():
        if len(records) != n or {r['sample'] for r in records} != set(range(n)):
            raise ValueError(f'incomplete/duplicate group for {qid} in {path}')
    return result


def score_group(item, records, seed):
    keys = [read_key(r['text'], item['task']) for r in records]
    golds = gold_keys(item)
    counts = Counter(k for k in keys if k is not None)
    top = max(counts.values(), default=0)
    winners = sorted(k for k, v in counts.items() if v == top)
    # Tie policy uses no gold labels; keyed RNG avoids dependence on report ordering.
    digest = int(hashlib.sha256(item['qid'].encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([seed, digest])
    chosen = winners[int(rng.integers(len(winners)))] if winners else None
    return {'qid': item['qid'], 'sample_accuracy': np.mean([is_correct(k, golds) for k in keys]),
            'majority_correct': is_correct(chosen, golds), 'majority_key': chosen,
            'majority_expected': np.mean([is_correct(k, golds) for k in winners]) if winners else 0.,
            'agreement': top / len(records), 'tie': len(winners) > 1, 'readable_group': top > 0,
            'distinct_readable': len(counts), 'readable': np.mean([k is not None for k in keys]),
            'truncated': np.mean([r['truncated'] for r in records]),
            'mean_tokens': np.mean([r['n_tokens'] for r in records]), 'keys': keys}


def summarize(items, sampled, greedy, seed, n_boot=2000):
    rows = [score_group(it, sampled[it['qid']], seed) for it in items]
    for row, item in zip(rows, items):
        record = greedy[item['qid']][0]
        row['greedy_correct'] = is_correct(read_key(record['text'], item['task']), gold_keys(item))
        row['greedy_readable'] = read_key(record['text'], item['task']) is not None
        row['greedy_truncated'] = record['truncated']
    n = len(rows)
    top = np.array([r['agreement'] for r in rows])
    correct = np.array([r['majority_correct'] for r in rows], dtype=bool)
    no_ties = np.array([not r['tie'] and r['readable_group'] for r in rows])
    summary = {'n': n, 'sampling_seeds': [seed], 'temperature': 1.0,
               'auroc': auroc(top, correct), 'auroc_ci': bootstrap_ci(lambda ix: auroc(top[ix], correct[ix]), n, n_boot, 0),
               'majority_right': int(correct.sum()), 'majority_wrong': int((~correct).sum()),
               'no_ties_n': int(no_ties.sum()), 'no_ties_auroc': auroc(top[no_ties], correct[no_ties])}
    for name in ('sample_accuracy', 'majority_correct', 'majority_expected', 'greedy_correct',
                 'greedy_readable', 'greedy_truncated', 'agreement', 'tie', 'readable', 'truncated',
                 'mean_tokens', 'distinct_readable'):
        values = np.array([r[name] for r in rows], dtype=float)
        summary[name] = float(values.mean())
        if name in ('sample_accuracy', 'majority_expected', 'greedy_correct'):
            summary[name+'_ci'] = bootstrap_ci(lambda ix: values[ix].mean(), n, n_boot, 0)
    gap = np.array([r['majority_expected'] - r['greedy_correct'] for r in rows])
    summary['vote_minus_greedy'] = float(gap.mean())
    summary['vote_minus_greedy_ci'] = bootstrap_ci(lambda ix: gap[ix].mean(), n, n_boot, 0)
    return clean_json(summary), clean_json(rows)


def report(out):
    summary = {}
    for task in ORDER:
        path = out / task / 'summary.json'
        if path.exists(): summary[task] = json.loads(path.read_text())
    lines = ['Exploratory local baseline: Qwen2.5-0.5B, T=1.0, seed 0 only.',
             'AUROC evaluates random tie-breaking on ALL groups; vote accuracy uses expected tie credit.',
             'Intervals bootstrap questions, conditional on this sampling seed. Dataset and problem type are confounded.',
             'Agreement uses normalized exact answer keys (not a semantic judge).',
             'task     n  greedy% sample% vote% agreement% AUROC [95% CI]       right/wrong readable% cutoff%']
    for task, r in summary.items():
        def val(x): return 'NA' if x is None else f'{x:.3f}'
        lines.append(f"{task:8} {r['n']:2d} {100*r['greedy_correct']:7.1f} {100*r['sample_accuracy']:7.1f} "
                     f"{100*r['majority_expected']:5.1f} {100*r['agreement']:10.1f} "
                     f"{val(r['auroc'])} [{val(r['auroc_ci'][0])}, {val(r['auroc_ci'][1])}] "
                     f"{r['majority_right']:2d}/{r['majority_wrong']:2d} {100*r['readable']:12.1f} {100*r['truncated']:7.1f}")
    text = '\n'.join(lines)+'\n'
    (out / 'report.txt').write_text(text)
    write_json(out / 'summary.json', summary)
    print(text, flush=True)


def run(args):
    import torch
    from huggingface_hub import snapshot_download
    from introspect.generate import build_prompts, check_plain_decoding, load_model, run_pass, Decoding, environment

    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple GPU unavailable: run with MPS access; refusing a silent CPU fallback')
    out = args.out
    selections = {}
    for task in ORDER:
        train = read_jsonl(args.data / f'{task}_train.jsonl')
        evaluation = read_jsonl(args.data / f'{task}_eval.jsonl')
        validate_disjoint(train, evaluation, task)
        selections[task] = select_questions(evaluation, args.questions, args.seed)
    root = Path(__file__).resolve().parents[1]
    source = [Path(__file__).resolve(), *sorted((root/'src/introspect').glob('*.py'))]
    snapshot = Path(snapshot_download(MODEL, local_files_only=True))
    identity = {'model': MODEL, 'revision': snapshot.name, 'questions_per_task': args.questions,
                'seed': args.seed, 'group': 8, 'temperature': 1.0, 'limits': LIMITS,
                'batch_sampled': args.batch, 'batch_greedy': args.batch*2, 'environment': environment(),
                'selection_sha256': {t: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest() for t,v in selections.items()},
                'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source}}
    out.mkdir(parents=True, exist_ok=True)
    identity_path = out/'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('run identity changed: use a new --out')
    else:
        if any(out.iterdir()): raise ValueError('nonempty output without identity')
        write_json(identity_path, identity)
    write_json(out/'status.json', {'state': 'loading', 'model': MODEL})
    # Snapshot path and offline environment guarantee no downloads or paid API calls.
    tokenizer, model = load_model(str(snapshot), 'mps')
    probe = build_prompts(tokenizer, ['What is 2 + 3?'], INSTRUCTIONS['gsm8k'])[0]
    check_plain_decoding(tokenizer, model, probe, True)
    check_plain_decoding(tokenizer, model, probe, False)
    for task in ORDER:
        folder = out/task; folder.mkdir(exist_ok=True)
        items = selections[task]
        if not (folder/'questions.jsonl').exists():
            (folder/'questions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items))
        prompts = build_prompts(tokenizer, [r['question'] for r in items], INSTRUCTIONS[task], {'date_string':'26 Jul 2024'})
        for name, n, sample, batch in [('greedy',1,False,args.batch*2), ('sampled',8,True,args.batch)]:
            def progress(info):
                status = {'state': 'running', 'task':task, 'pass':name, **info}
                write_json(out/'status.json',status)
                print(json.dumps(status),flush=True)
            progress({'batch':0,'seconds':0})
            timing = run_pass(tokenizer, model, items, prompts, Decoding(sample,n,LIMITS[task]),
                              folder/f'{name}.jsonl', args.seed, batch, progress=progress)
            with (out/'timing.jsonl').open('a') as f:
                f.write(json.dumps({'task':task,'pass':name,**timing})+'\n')
        qids = {r['qid'] for r in items}
        sampled = groups(folder/'sampled.jsonl',qids,8)
        greedy = groups(folder/'greedy.jsonl',qids,1)
        summary, rows = summarize(items,sampled,greedy,args.seed)
        write_json(folder/'summary.json',summary)
        (folder/'per_question.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        report(out)
    write_json(out/'status.json',{'state':'complete','tasks':list(ORDER),'sampled_responses':6*args.questions*8,
                                 'greedy_responses':6*args.questions})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=('run','report'))
    ap.add_argument('--data',type=Path,default=Path('data/review_v1'))
    ap.add_argument('--out',type=Path,default=Path('runs/local_baseline_v1'))
    ap.add_argument('--questions',type=int,default=50)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--batch',type=int,default=8)
    args=ap.parse_args()
    if args.command=='report': report(args.out)
    else:
        try: run(args)
        except Exception as exc:
            if (args.out/'identity.json').exists():
                write_json(args.out/'status.json',{'state':'error','error':repr(exc)})
            raise


if __name__=='__main__': main()
