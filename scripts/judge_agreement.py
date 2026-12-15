"""E6: agreement on open-ended (TriviaQA) answers when a judge decides which samples say the same thing.

The E3 sweep groups samples by exact match of the normalised short answer. Here the same groups are formed by four
equivalence rules and the agreement AUROC (agreement share -> is the majority answer correct) is compared:

  exact      normalised strings equal (the E3 rule; the baseline)
  nli        DeBERTa-large-MNLI predicts entailment in both directions ("question + answer" as premise/hypothesis)
  bertscore  BERTScore F1 (roberta-large, layer 17, no idf, no rescaling) >= tau; tau is chosen on the labelled dev half
  llm        an instruction model larger than the sampled models answers yes/no to "same thing?"; P(yes) averaged over
             both answer orders >= 0.5

Commands
  judge     GPU. Score every distinct pair of readable answers within a question, for all cells and passes of a sweep
            root; decisions are cached in <out>/pairs.jsonl.
  pairs     CPU. Draw pairs for hand labelling (half judged same by nli or llm, half not), CSV with an empty label column.
  evaluate  CPU. Judge accuracy on the labelled pairs (dev half sets tau, test half reports), then agreement AUROC per
            judge, model and pass, with paired question-bootstrap CIs of judge - exact.

Correctness of a group's majority is unchanged from E3: the majority cluster's most frequent normalised answer must be
one of the gold aliases (secondary: any member matches).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from introspect.answers import extract_boxed
from introspect.integrity import read_jsonl
from introspect.metrics import auroc
from introspect.tasks import _unwrap, gold_keys, read_key
from local_baseline import clean_json, groups as read_groups

ROOT = Path(__file__).resolve().parents[1]
JUDGES = ('exact', 'nli', 'bertscore', 'llm')
NLI_MODEL = 'microsoft/deberta-large-mnli'
BERT_MODEL, BERT_LAYER = 'roberta-large', 17
LLM_PROMPT = ('Question: {q}\nAnswer 1: {a}\nAnswer 2: {b}\n\n'
              'Do Answer 1 and Answer 2 give the same answer to the question (the same entity, place, date, number or '
              'thing, possibly worded differently)? Reply with only "yes" or "no".')


def slug(model: str) -> str:
    return model.rsplit('/', 1)[-1]


def pair_key(qid: str, a: str, b: str) -> str:
    a, b = sorted((a, b))
    return f'{qid}\x1f{a}\x1f{b}'


def raw_answer(text: str) -> str | None:
    boxed = extract_boxed(text)
    return None if boxed is None else _unwrap(boxed).strip() or None


def load_groups(sweep_root: Path, data: Path, task: str, model: str, name: str):
    """Per question (in plan order): item, normalised keys of the 8 samples (None if unreadable), raw answers."""
    plan = json.loads((sweep_root / 'plan.json').read_text())
    by_qid = {r['qid']: r for r in read_jsonl(data / f'{task}_eval.jsonl')}
    qids = plan['qids'][task]
    recs = read_groups(sweep_root / slug(model) / task / f'{name}.jsonl', set(qids), 8)
    out = []
    for qid in qids:
        texts = [r['text'] for r in sorted(recs[qid], key=lambda r: r['sample'])]
        out.append((by_qid[qid], [read_key(t, task) for t in texts], [raw_answer(t) for t in texts]))
    return out


def cluster(keys: list[str | None], same) -> list[list[int]]:
    """Greedy clustering in sample order: a readable answer joins the first cluster whose first member it matches.

    Unreadable answers form singletons. same(a, b) is called on normalised keys with a != b."""
    clusters: list[list[int]] = []
    for i, k in enumerate(keys):
        if k is not None:
            for c in clusters:
                rep = keys[c[0]]
                if rep is not None and (rep == k or same(rep, k)):
                    c.append(i)
                    break
            else:
                clusters.append([i])
        else:
            clusters.append([i])
    return clusters


def group_outcome(keys: list[str | None], golds: set[str], same, qid='', seed=0) -> tuple[float, bool, bool]:
    """Only readable clusters vote. Reproduce E3's seeded tie draw for each question."""
    clusters = [c for c in cluster(keys, same) if keys[c[0]] is not None]
    if not clusters:
        return 0.0, False, False
    top_size = max(map(len, clusters))
    winners = sorted((c for c in clusters if len(c) == top_size), key=lambda c: keys[c[0]])
    digest = int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([seed, digest])
    best = winners[rng.integers(len(winners))]
    members = [keys[i] for i in best]
    counts = Counter(members)
    top = max(counts.values())
    tied = sorted(k for k in counts if counts[k] == top)
    rep = tied[rng.integers(len(tied))]
    return len(best) / len(keys), rep in golds, any(k in golds for k in members)


# ----------------------------------------------------------------------------------------------------------- judge

def distinct_pairs(groups) -> dict[str, tuple[str, str, str, str, str]]:
    """pair_key -> (question, key_a, key_b, raw_a, raw_b) for every pair of distinct readable keys in a group."""
    pairs = {}
    for item, keys, raws in groups:
        first_raw = {}
        for k, r in zip(keys, raws):
            if k is not None and k not in first_raw:
                first_raw[k] = r
        ks = sorted(first_raw)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                pairs[pair_key(item['qid'], ks[i], ks[j])] = (item['question'], ks[i], ks[j],
                                                               first_raw[ks[i]], first_raw[ks[j]])
    return pairs


def nli_scores(pairs: list[tuple], device: str, batch: int = 64) -> list[dict]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(device).eval()
    ent = [i for i, l in model.config.id2label.items() if l.lower().startswith('entail')][0]
    out = []
    with torch.no_grad():
        for b in range(0, len(pairs), batch):
            chunk = pairs[b:b + batch]
            prem = [f'{q} {ra}' for q, _, _, ra, rb in chunk] + [f'{q} {rb}' for q, _, _, ra, rb in chunk]
            hyp = [f'{q} {rb}' for q, _, _, ra, rb in chunk] + [f'{q} {ra}' for q, _, _, ra, rb in chunk]
            enc = tok(prem, hyp, return_tensors='pt', padding=True, truncation=True, max_length=256).to(device)
            logits = model(**enc).logits.float()
            arg = logits.argmax(-1).cpu().numpy()
            p = logits.softmax(-1)[:, ent].cpu().numpy()
            n = len(chunk)
            for i in range(n):
                out.append({'nli_same': bool(arg[i] == ent and arg[n + i] == ent),
                            'nli_p_ab': float(p[i]), 'nli_p_ba': float(p[n + i])})
    return out


def bertscore_f1(pairs: list[tuple], device: str, batch: int = 128) -> list[float]:
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BERT_MODEL)
    model = AutoModel.from_pretrained(BERT_MODEL, output_hidden_states=True).to(device).eval()

    def embed(texts):
        enc = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=64).to(device)
        h = model(**enc).hidden_states[BERT_LAYER]
        h = torch.nn.functional.normalize(h.float(), dim=-1)
        mask = enc['attention_mask'].bool()
        mask[:, 0] = False  # drop <s>
        last = enc['attention_mask'].sum(1) - 1
        mask[torch.arange(len(texts), device=last.device), last] = False  # drop </s>
        return h, mask

    out = []
    with torch.no_grad():
        for b in range(0, len(pairs), batch):
            chunk = pairs[b:b + batch]
            ha, ma = embed([ra for *_, ra, rb in chunk])
            hb, mb = embed([rb for *_, ra, rb in chunk])
            sim = torch.einsum('bid,bjd->bij', ha, hb)
            sim = sim.masked_fill(~ma[:, :, None], -2).masked_fill(~mb[:, None, :], -2)
            p = (sim.max(2).values * ma).sum(1) / ma.sum(1).clamp(min=1)  # each token of a matched in b
            r = (sim.max(1).values * mb).sum(1) / mb.sum(1).clamp(min=1)
            f = (2 * p * r / (p + r).clamp(min=1e-8)).cpu().numpy()
            out.extend(float(x) for x in f)
    return out


def llm_scores(pairs: list[tuple], model_name: str, device: str, batch: int = 32) -> list[float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()
    yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ('yes', 'Yes')})
    no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ('no', 'No')})

    def p_yes(prompts):
        texts = [tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(device)
        logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        ly, ln = logits[:, yes].logsumexp(-1), logits[:, no].logsumexp(-1)
        return torch.sigmoid(ly - ln).cpu().numpy()

    out = []
    with torch.no_grad():
        for b in range(0, len(pairs), batch):
            chunk = pairs[b:b + batch]
            ab = p_yes([LLM_PROMPT.format(q=q, a=ra, b=rb) for q, _, _, ra, rb in chunk])
            ba = p_yes([LLM_PROMPT.format(q=q, a=rb, b=ra) for q, _, _, ra, rb in chunk])
            out.extend(float((x + y) / 2) for x, y in zip(ab, ba))
    return out


def judge(args) -> None:
    cfg = json.loads(args.config.read_text())
    data = ROOT / cfg['data']
    all_pairs = {}
    for model in cfg['models']:
        for name in args.passes:
            pairs = distinct_pairs(load_groups(args.sweep_root, data, args.task, model, name))
            for key, pair in pairs.items():
                all_pairs.setdefault(key, pair)
    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / 'pairs.jsonl'
    spec = {'nli': NLI_MODEL, 'bertscore': [BERT_MODEL, BERT_LAYER],
            'llm': args.llm_judge, 'llm_prompt': LLM_PROMPT}
    spec_path = args.out / 'judges.json'
    cache = {r['key']: r for r in read_jsonl(cache_path)} if cache_path.exists() else {}
    if cache and (not spec_path.exists() or json.loads(spec_path.read_text()) != spec):
        raise ValueError('Judge configuration changed. Use a fresh output directory.')
    for key, r in cache.items():
        if all_pairs.get(key) != (r['question'], r['key_a'], r['key_b'], r['raw_a'], r['raw_b']):
            raise ValueError('Cached pairs differ from the sweep. Use a fresh output directory.')
    todo = [k for k in sorted(all_pairs) if k not in cache]
    print(f'{len(all_pairs)} distinct pairs, {len(todo)} to judge')
    if todo:
        tuples = [all_pairs[k] for k in todo]
        nli = nli_scores(tuples, args.device)
        f1 = bertscore_f1(tuples, args.device)
        llm = llm_scores(tuples, args.llm_judge, args.device)
        with cache_path.open('a') as f:
            for k, t, n, b, l in zip(todo, tuples, nli, f1, llm):
                rec = {'key': k, 'question': t[0], 'key_a': t[1], 'key_b': t[2], 'raw_a': t[3], 'raw_b': t[4],
                       **n, 'bertscore_f1': b, 'llm_p_same': l}
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    spec_path.write_text(json.dumps(spec, indent=1))
    print('wrote', cache_path)


# ----------------------------------------------------------------------------------------------------------- pairs

def pairs_for_labelling(args) -> None:
    recs = list(read_jsonl(args.out / 'pairs.jsonl'))
    rng = np.random.default_rng(args.seed)
    same = [r for r in recs if r['nli_same'] or r['llm_p_same'] >= 0.5]
    diff = [r for r in recs if not (r['nli_same'] or r['llm_p_same'] >= 0.5)]
    half = args.n // 2
    if args.n <= 0 or args.n % 2 or min(len(same), len(diff)) < half:
        raise ValueError(f'Need an even, balanced sample of {args.n}. Available same={len(same)}, different={len(diff)}')
    pick = [same[i] for i in rng.permutation(len(same))[:half]] + \
           [diff[i] for i in rng.permutation(len(diff))[:args.n - min(half, len(same))]]
    pick = [pick[i] for i in rng.permutation(len(pick))]
    path = args.out / 'labels.csv'
    if path.exists():
        raise SystemExit(f'{path} exists; not overwriting labels')
    with path.open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['pair_id', 'split', 'question', 'answer_a', 'answer_b', 'label_same_1_or_0'])
        for i, r in enumerate(pick):
            w.writerow([label_id(r['key']), 'dev' if i < len(pick) // 2 else 'test', r['question'], r['raw_a'], r['raw_b'], ''])
    print(f'wrote {path}: {len(pick)} pairs ({min(half, len(same))} judged same by nli or llm). '
          'Fill label_same_1_or_0 without looking at judge outputs.')


# -------------------------------------------------------------------------------------------------------- evaluate

def label_id(key: str) -> str:
    """CSV-safe ID without control characters or encoded answers."""
    return hashlib.sha256(key.encode()).hexdigest()[:24]


def read_labels(path, cache):
    lookup = {label_id(k): r for k, r in cache.items()}
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if (Counter(r['split'] for r in rows) != {'dev': 50, 'test': 50}
            or len({r['pair_id'] for r in rows}) != 100):
        raise ValueError('Expected 100 unique labelled pairs, 50 dev and 50 test')
    for r in rows:
        pair = lookup.get(r['pair_id'])
        if not pair or (r['question'], r['answer_a'], r['answer_b']) != (pair['question'], pair['raw_a'], pair['raw_b']):
            raise ValueError('Label sheet and judged pairs do not match')
        if r['label_same_1_or_0'].strip() not in ('0', '1'):
            raise ValueError('Complete all 100 labels with 0 or 1 before evaluation')
        r['pair_id'] = pair['key']
    return rows


def fit_threshold(f1, y):
    # Include the all-negative classifier as a candidate.
    grid = np.append(np.unique(f1), np.nextafter(np.max(f1), np.inf))
    return float(max(grid, key=lambda t: ((f1 >= t) == y).mean()))


def decisions(rec: dict, tau: float) -> dict[str, bool]:
    return {'exact': False, 'nli': rec['nli_same'], 'bertscore': rec['bertscore_f1'] >= tau,
            'llm': rec['llm_p_same'] >= 0.5}


def kappa(y: np.ndarray, p: np.ndarray) -> float:
    po = float((y == p).mean())
    pe = float(y.mean() * p.mean() + (1 - y.mean()) * (1 - p.mean()))
    return float('nan') if pe == 1 else (po - pe) / (1 - pe)


def evaluate(args) -> None:
    cfg = json.loads(args.config.read_text())
    data = ROOT / cfg['data']
    cache = {r['key']: r for r in read_jsonl(args.out / 'pairs.jsonl')}
    result = {'judge_check': None}
    labels_path = args.out / 'labels.csv'
    if not labels_path.exists():
        raise SystemExit('Run pairs and complete the 100 hand labels before evaluate.')
    rows = read_labels(labels_path, cache)
    if rows:
        dev = [r for r in rows if r['split'] == 'dev']
        test = [r for r in rows if r['split'] == 'test']
        if dev:
            yd = np.array([int(r['label_same_1_or_0']) for r in dev])
            f1 = np.array([cache[r['pair_id']]['bertscore_f1'] for r in dev])
            tau = fit_threshold(f1, yd)
        check = {'tau': tau, 'n_dev': len(dev), 'n_test': len(test)}
        for split, part in (('dev', dev), ('test', test)):
            if not part:
                continue
            y = np.array([int(r['label_same_1_or_0']) for r in part])
            for j in JUDGES:
                p = np.array([decisions(cache[r['pair_id']], tau)[j] for r in part], int)
                check[f'{split}_{j}'] = {'accuracy': float((p == y).mean()), 'kappa': kappa(y, p),
                                         'labelled_same': int(y.sum())}
        check['usable'] = {j: check[f'test_{j}']['accuracy'] >= 0.85 for j in JUDGES if j != 'exact'}
        result['judge_check'] = check
    rng = np.random.default_rng(3)
    table = []
    for model in cfg['models']:
        for name in args.passes:
            settings = args.sweep_root / slug(model) / args.task / f'{name}.settings.json'
            seed = json.loads(settings.read_text())['seed']
            groups = load_groups(args.sweep_root, data, args.task, model, name)
            per = {}
            for j in JUDGES:
                agree, maj, anyc = [], [], []
                for item, keys, _ in groups:
                    golds = gold_keys(item)
                    same = (lambda a, b: False) if j == 'exact' else \
                        (lambda a, b, q=item['qid']: decisions(cache[pair_key(q, a, b)], tau)[j])
                    a, m, c = group_outcome(keys, golds, same, item['qid'], seed)
                    agree.append(a), maj.append(m), anyc.append(c)
                per[j] = (np.array(agree), np.array(maj), np.array(anyc))
            n = len(groups)
            idx = rng.integers(0, n, size=(2000, n))
            for j in JUDGES:
                a, m, c = per[j]
                row = {'model': model, 'pass': name, 'judge': j, 'auroc': auroc(a, m), 'auroc_any_member': auroc(a, c),
                       'majority_accuracy': float(m.mean()), 'mean_agreement': float(a.mean())}
                if j != 'exact':
                    ae, me, _ = per['exact']
                    diffs = [auroc(a[i], m[i]) - auroc(ae[i], me[i]) for i in idx]
                    diffs = np.array([d for d in diffs if not np.isnan(d)])
                    row.update({'diff_vs_exact': row['auroc'] - auroc(ae, me),
                                'diff_ci': np.percentile(diffs, [2.5, 97.5]).tolist() if diffs.size else [np.nan, np.nan]})
                table.append(row)
    result['agreement_auroc'] = table
    path = args.out / 'e6_report.json'
    path.write_text(json.dumps(clean_json(result), indent=1, allow_nan=False))
    if result['judge_check']:
        print(json.dumps(result['judge_check'], indent=1))
    for r in table:
        extra = f" diff {r['diff_vs_exact']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]" if 'diff_ci' in r else ''
        print(f"{slug(r['model']):22s} {r['pass']:8s} {r['judge']:9s} auroc {r['auroc']:.3f} "
              f"maj-acc {r['majority_accuracy']:.3f} agree {r['mean_agreement']:.3f}{extra}")
    print('wrote', path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('judge', 'pairs', 'evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--sweep-root', type=Path, default=ROOT / 'runs/e6_trivia_v1')
        p.add_argument('--config', type=Path, default=ROOT / 'configs/e6_trivia_sweep.json')
        p.add_argument('--task', default='trivia')
        p.add_argument('--passes', nargs='+', default=[f't1.0_s{i}' for i in range(5)])
        p.add_argument('--out', type=Path, default=ROOT / 'runs/e6_trivia_v1/judged')
        if name == 'judge':
            p.add_argument('--device', default='cuda')
            p.add_argument('--llm-judge', default='Qwen/Qwen2.5-14B-Instruct')
        if name == 'pairs':
            p.add_argument('--n', type=int, default=100)
            p.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    {'judge': judge, 'pairs': pairs_for_labelling, 'evaluate': evaluate}[args.cmd](args)


if __name__ == '__main__':
    main()
