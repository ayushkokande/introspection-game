"""Prepare, cache, run and report an agreement sweep: tasks x model sizes x temperatures x sampling seeds.

CPU: prepare/cache/report. GPU: run, one model/task per process, resumable by pass.
The first cell can use --temperature 1.0; later runs reuse it and the greedy pass.
Configs: configs/agreement_sweep.json (E3: 100 questions, 3 temperatures, seed 0) and
configs/arc_formats_sweep.json (E4: all questions, T=1.0, 5 sampling seeds). With one seed (0) the sampled passes are
named t<T>; with several, t<T>_s<seed>.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from introspect.integrity import read_jsonl, validate_disjoint
from local_baseline import select_questions, groups, summarize, write_json

ROOT = Path(__file__).resolve().parents[1]
BATCHES = {'Qwen2.5-0.5B-Instruct': (256, 48), 'Qwen2.5-1.5B-Instruct': (192, 32),
           'Qwen2.5-3B-Instruct': (128, 16)}


def slug(model):
    return model.rsplit('/', 1)[-1]


def temperature_name(t):
    return f't{t:.1f}'


def pass_name(cfg, t, seed):
    return temperature_name(t) if cfg['sampling_seeds'] == [0] else f'{temperature_name(t)}_s{seed}'


def validate_config(cfg):
    seeds, temps, n = cfg['sampling_seeds'], cfg['temperatures'], cfg['questions_per_task']
    if cfg['samples_per_group'] != 8:
        raise ValueError('groups of 8 only')
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(x, int) or x < 0 for x in seeds):
        raise ValueError('sampling seeds must be distinct non-negative integers')
    if not temps or len(set(temps)) != len(temps) or any(not 0 < t <= 2 for t in temps):
        raise ValueError('unexpected temperatures')
    if n != 'all' and not (isinstance(n, int) and n > 0):
        raise ValueError('questions_per_task must be a positive integer or "all"')
    if len(set(cfg['models'])) != len(cfg['models']) or any(slug(m) not in BATCHES for m in cfg['models']):
        raise ValueError('unknown or duplicate model')


def source_hashes():
    paths = [Path(__file__).resolve(), ROOT/'scripts/local_baseline.py', *sorted((ROOT/'src/introspect').glob('*.py'))]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def prepare(cfg, out):
    validate_config(cfg)
    selections, data_hashes = {}, {}
    data = ROOT / cfg['data']
    for task in cfg['tasks']:
        train = read_jsonl(data/f'{task}_train.jsonl')
        evaluation = read_jsonl(data/f'{task}_eval.jsonl')
        validate_disjoint(train, evaluation, task)
        n = cfg['questions_per_task']
        selections[task] = evaluation if n == 'all' else select_questions(evaluation, n, cfg['question_selection_seed'])
        data_hashes[task] = hashlib.sha256((data/f'{task}_eval.jsonl').read_bytes()).hexdigest()
    plan = {'config': cfg, 'eval_sha256': data_hashes, 'source_sha256': source_hashes(),
            'qids': {k: [r['qid'] for r in v] for k, v in selections.items()},
            'n_sampled': len(cfg['models'])*sum(map(len, selections.values()))*len(cfg['temperatures'])
                         * len(cfg['sampling_seeds'])*8,
            'n_greedy': len(cfg['models'])*sum(map(len, selections.values()))}
    out.mkdir(parents=True, exist_ok=True)
    path = out/'plan.json'
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError('plan/source/data changed; use a new output root')
    else:
        write_json(path, plan)
    return selections


def cache(cfg, out, models):
    from huggingface_hub import snapshot_download
    folder = out/'revisions'; folder.mkdir(exist_ok=True)
    for model in models:
        path = folder/f'{slug(model)}.json'
        revision = json.loads(path.read_text())['revision'] if path.exists() else 'main'
        resolved = Path(snapshot_download(model, revision=revision))
        rec = {'model': model, 'revision': resolved.name}
        if path.exists() and json.loads(path.read_text()) != rec:
            raise ValueError('model revision changed')
        write_json(path, rec)
        print(json.dumps(rec), flush=True)


def verify_temperature(tokenizer, model, prompt, temperature, do_sample):
    import torch
    enc = tokenizer([prompt], return_tensors='pt', add_special_tokens=False).to(model.device)
    model.generation_config.temperature = temperature if do_sample else 1.0
    with torch.no_grad():
        result = model.generate(**enc, do_sample=do_sample, max_new_tokens=4, output_scores=True,
                                output_logits=True, return_dict_in_generate=True,
                                pad_token_id=tokenizer.pad_token_id)
    if not result.logits or len(result.logits) != len(result.scores):
        raise ValueError('cannot verify decoding logits')
    for raw, actual in zip(result.logits, result.scores):
        expected = raw.float() / (temperature if do_sample else 1.0)
        if not torch.allclose(expected, actual.float(), atol=1e-5, rtol=1e-5):
            raise ValueError('unexpected decoding transform beyond the requested temperature')


def run_cell(cfg, out, model_name, task, items, temperatures, seeds):
    import torch
    from huggingface_hub import snapshot_download
    from introspect.generate import load_model, build_prompts, run_pass, Decoding
    from introspect.tasks import INSTRUCTIONS

    if not torch.cuda.is_available():
        raise SystemExit('The full sweep requires CUDA; the separate laptop pilot uses MPS.')
    revision_file = out/'revisions'/f'{slug(model_name)}.json'
    if not revision_file.exists():
        raise SystemExit('Run the CPU cache command before requesting GPU time.')
    revision = json.loads(revision_file.read_text())['revision']
    snapshot = snapshot_download(model_name, revision=revision, local_files_only=True)
    folder = out/slug(model_name)/task; folder.mkdir(parents=True, exist_ok=True)
    identity = {'model': model_name, 'revision': revision, 'task': task,
                'plan_sha256': hashlib.sha256((out/'plan.json').read_bytes()).hexdigest(),
                'packages': {k: version(k) for k in ('torch', 'transformers', 'numpy')},
                'gpu': torch.cuda.get_device_name(), 'dtype': 'bfloat16', 'batches': list(BATCHES[slug(model_name)])}
    old = folder/'identity.json'
    if old.exists() and json.loads(old.read_text()) != identity:
        raise ValueError('cell environment or provenance changed; use a new root')
    write_json(old, identity)
    write_json(folder/'status.json', {'state':'loading'})
    tokenizer, model = load_model(snapshot, 'cuda')
    prompts = build_prompts(tokenizer,[r['question'] for r in items],INSTRUCTIONS[task],{'date_string':'26 Jul 2024'})
    greedy_batch, sample_batch = BATCHES[slug(model_name)]
    limits = cfg['max_new_tokens'][task]
    passes = [('greedy', 1.0, False, 1, greedy_batch, 0)] + [
        (pass_name(cfg, t, s), t, True, 8, sample_batch, s) for t in temperatures for s in seeds]
    for name, temp, do_sample, count, batch, seed in passes:
        verify_temperature(tokenizer, model, prompts[0], temp, do_sample)
        pass_meta = {'model': model_name, 'revision': revision, 'temperature': temp if do_sample else None,
                     'do_sample': do_sample, 'samples': count, 'seed': seed, 'max_new_tokens': limits}
        meta = folder/f'{name}.settings.json'
        if meta.exists() and json.loads(meta.read_text()) != pass_meta:
            raise ValueError('pass settings changed')
        write_json(meta, pass_meta)
        def progress(info):
            state={'state':'running','model':model_name,'task':task,'pass':name,**info}
            write_json(folder/'status.json',state)
            print(json.dumps(state),flush=True)
        progress({'batch':0})
        timing = run_pass(tokenizer, model, items, prompts, Decoding(do_sample,count,limits),
                          folder/f'{name}.jsonl',seed,batch,progress=progress)
        with (folder/'timing.jsonl').open('a') as f:
            f.write(json.dumps({'pass':name,'temperature':temp if do_sample else None,'seed':seed,**timing})+'\n')
        if do_sample:
            qids={r['qid'] for r in items}
            sampled=groups(folder/f'{name}.jsonl',qids,8)
            greedy=groups(folder/'greedy.jsonl',qids,1)
            summary, rows=summarize(items,sampled,greedy,seed)
            summary.update(model=model_name,task=task,temperature=temp,sampling_seed=seed)
            write_json(folder/f'{name}.summary.json',summary)
            write_json(folder/f'{name}.per_question.json',rows)
            print(json.dumps(summary),flush=True)
    wanted=[(t,s) for t in cfg['temperatures'] for s in cfg['sampling_seeds']]
    completed=[[t,s] for t,s in wanted if (folder/f'{pass_name(cfg,t,s)}.summary.json').exists()]
    write_json(folder/'status.json',{'state':'complete' if len(completed)==len(wanted) else 'partial',
                                     'completed_temperature_seeds':completed})


def report(cfg,out):
    from introspect.metrics import auroc, bootstrap_ci
    lines=[f"Agreement sweep: {cfg['questions_per_task']} questions/cell; sampling seeds {cfg['sampling_seeds']}. "
           'No training or judge.',
           'Question-bootstrap intervals are per seed and do not include sampling-seed variability. Strict boxed extraction.',
           'model                   task   T   seed greedy% sample% vote% readable% agreement% AUROC [95% CI]']
    results=[]; contrasts=[]
    for model in cfg['models']:
        for task in cfg['tasks']:
            rows_by_temp={}
            for temp in cfg['temperatures']:
              for seed in cfg['sampling_seeds']:
                base=out/slug(model)/task/pass_name(cfg,temp,seed)
                path=Path(str(base)+'.summary.json')
                if not path.exists(): continue
                r=json.loads(path.read_text());results.append(r)
                if seed==cfg['sampling_seeds'][0]:
                    rows_by_temp[temp]=json.loads(Path(str(base)+'.per_question.json').read_text())
                def number(v): return 'NA' if v is None else f'{v:.3f}'
                lines.append(f"{slug(model):23} {task:6} {temp:.1f} {seed:4} {100*r['greedy_correct']:7.1f} "
                             f"{100*r['sample_accuracy']:7.1f} {100*r['majority_expected']:5.1f} "
                             f"{100*r['readable']:9.1f} {100*r['agreement']:10.1f} "
                             f"{number(r['auroc'])} [{number(r['auroc_ci'][0])}, {number(r['auroc_ci'][1])}]")
            for lo,hi in ((.3,.7),(.3,1.),(.7,1.)):
                if lo not in rows_by_temp or hi not in rows_by_temp: continue
                a,b=rows_by_temp[lo],rows_by_temp[hi]
                if [r['qid'] for r in a] != [r['qid'] for r in b]: raise ValueError('unpaired temperature questions')
                sa=np.array([r['agreement'] for r in a]);sb=np.array([r['agreement'] for r in b])
                ya=np.array([r['majority_correct'] for r in a]);yb=np.array([r['majority_correct'] for r in b])
                stat=lambda ix: auroc(sb[ix],yb[ix])-auroc(sa[ix],ya[ix])
                contrasts.append({'model':model,'task':task,'temperature_high_minus_low':[hi,lo],
                                  'auroc_gap':stat(np.arange(len(a))),
                                  'ci':bootstrap_ci(stat,len(a),2000,0)})
    print('\n'.join(lines))
    (out/'report.txt').write_text('\n'.join(lines)+'\n')
    write_json(out/'summary.json',{'cells':results,'paired_temperature_contrasts':contrasts,
                                 'complete_cells':len(results),
                                 'expected_cells':len(cfg['models'])*len(cfg['tasks'])*len(cfg['temperatures'])*len(cfg['sampling_seeds'])})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=('prepare','cache','run','report'))
    ap.add_argument('--config',type=Path,default=ROOT/'configs/agreement_sweep.json')
    ap.add_argument('--out',type=Path,default=ROOT/'runs/agreement_sweep_v1')
    ap.add_argument('--cell',type=int,help='model/task index, for Slurm arrays')
    ap.add_argument('--model')
    ap.add_argument('--task')
    ap.add_argument('--temperature',type=float,action='append')
    ap.add_argument('--seed',type=int,action='append',help='sampling seed(s) to run; default all configured')
    args=ap.parse_args()
    cfg=json.loads(args.config.read_text())
    if args.cell is not None:
        if args.model or args.task or not 0 <= args.cell < len(cfg['models'])*len(cfg['tasks']):
            ap.error('invalid cell or mixed cell/model/task arguments')
        args.model=cfg['models'][args.cell//len(cfg['tasks'])]
        args.task=cfg['tasks'][args.cell%len(cfg['tasks'])]
    selections=prepare(cfg,args.out)
    if args.command=='prepare':
        plan=json.loads((args.out/'plan.json').read_text())
        print(json.dumps({'root':str(args.out),'sampled':plan['n_sampled'],'greedy':plan['n_greedy'],
                          'model_task_jobs':len(cfg['models'])*len(cfg['tasks'])}))
    elif args.command=='cache':
        if args.model and args.model not in cfg['models']: ap.error('unknown model')
        cache(cfg,args.out,[args.model] if args.model else cfg['models'])
    elif args.command=='report': report(cfg,args.out)
    else:
        if args.model not in cfg['models'] or args.task not in cfg['tasks']: ap.error('run needs a configured --model and --task')
        temps=args.temperature or cfg['temperatures']
        if len(set(temps))!=len(temps) or any(t not in cfg['temperatures'] for t in temps): ap.error('invalid temperatures')
        seeds=args.seed or cfg['sampling_seeds']
        if len(set(seeds))!=len(seeds) or any(s not in cfg['sampling_seeds'] for s in seeds): ap.error('invalid seeds')
        run_cell(cfg,args.out,args.model,args.task,selections[args.task],temps,seeds)


if __name__=='__main__': main()
