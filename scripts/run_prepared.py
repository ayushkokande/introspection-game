"""Print or execute one explicit stage of the prepared runs; printing is the default.

Local backend uses the current Python environment (for an already allocated GPU).
Slurm backend submits to the configured course account. IMAGE/OVERLAY may be set
for the existing Singularity environment. No later stage is auto-submitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


from introspect.integrity import read_jsonl, validate_disjoint

ROOT = Path(__file__).resolve().parents[1]


def verify_manifest(path: Path):
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        target = path.parent / name.strip()
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"checksum mismatch: {target}")


def command(config, run):
    output = Path(config['output']) / run['stage'] / run['id']
    options = {**config['common'], **run, 'model': config['model'], 'data': config['data'], 'out': str(output)}
    if run['cmd'] == 'eval':
        options = {k: v for k, v in options.items() if k in
                   ('task', 'model', 'data', 'out', 'eval-n', 'eval-batch', 'seed')}
    args = [sys.executable, 'scripts/grpo.py', run['cmd']]
    for k, v in options.items():
        if k not in ('id', 'stage', 'cmd', 'hours'):
            args.extend([f'--{k}', str(v)])
    return args


def check_noop(config):
    import torch
    run = next(r for r in config['runs'] if r['stage'] == 'validate')
    path = Path(config['output']) / 'validate' / run['id']
    state = torch.load(path / 'ckpt.pt', map_location='cpu', weights_only=True)
    if state['step'] != run['steps']:
        raise ValueError('zero-reward validation did not finish')
    saved_args = state['args']
    if saved_args['reward'] != 'zero' or saved_args['model'] != config['model']:
        raise ValueError('wrong zero-reward validation model/reward')
    # Validate that this is the same source/environment/data snapshot as the next jobs.
    import grpo
    current = grpo.run_provenance(argparse.Namespace(data=config['data'], task=run['task']))
    if saved_args['provenance'] != current:
        raise ValueError('zero-reward validation used different source/data/environment')
    bs = [v for k, v in state['lora'].items() if k.endswith('lora_B')]
    if not bs or any(torch.count_nonzero(v) for v in bs):
        raise ValueError('zero-reward control changed the model adapters')
    first = read_jsonl(path / 'probe/eval_step000.jsonl')
    last = read_jsonl(path / f"probe/eval_step{run['steps']:03d}.jsonl")
    if first != last:
        raise ValueError('zero-reward control changed greedy outputs')
    logs = read_jsonl(path / 'train_log.jsonl')
    if len(logs) != run['steps'] or any(r['grad_norm'] != 0 or r['kl'] != 0 for r in logs):
        raise ValueError('zero-reward control has nonzero gradients/KL or missing steps')
    print('Zero-reward validation passed: unchanged adapters, greedy outputs, zero gradients and KL.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='configs/review_runs.json')
    choose = ap.add_mutually_exclusive_group(required=True)
    choose.add_argument('--stage', choices=('validate', 'pilot', 'trivia'))
    choose.add_argument('--run-id')
    choose.add_argument('--check-validation', action='store_true')
    ap.add_argument('--backend', choices=('local', 'slurm'), default='slurm')
    ap.add_argument('--execute', action='store_true', help='otherwise print only; no submission')
    args = ap.parse_args()
    os.chdir(ROOT)
    config = json.loads(Path(args.config).read_text())
    if args.check_validation:
        check_noop(config)
        return
    selected = [r for r in config['runs'] if r['id'] == args.run_id] if args.run_id else [
        r for r in config['runs'] if r['stage'] == args.stage]
    if not selected:
        raise SystemExit('no matching run')
    verify_manifest(Path(config['data']) / 'MANIFEST')
    if (ROOT / 'BUNDLE_MANIFEST').exists():
        verify_manifest(ROOT / 'BUNDLE_MANIFEST')
    for task in sorted({r['task'] for r in selected}):
        validate_disjoint(read_jsonl(Path(config['data']) / f'{task}_train.jsonl'),
                          read_jsonl(Path(config['data']) / f'{task}_eval.jsonl'), task)
    if args.execute:
        def preflight(argv):
            if args.backend == 'slurm' and os.environ.get('IMAGE'):
                cmd = ['singularity', 'exec', '--bind', '/scratch']
                if os.environ.get('OVERLAY'):
                    cmd += ['--overlay', os.environ['OVERLAY'] + ':ro']
                cmd += [os.environ['IMAGE'], '/bin/bash', '-c',
                        'set -euo pipefail; source /ext3/env.sh; export PYTHONPATH=src:scripts; exec "$@"',
                        'preflight', 'python', *argv]
            else:
                cmd = [sys.executable, *argv]
            subprocess.run(cmd, check=True, env={**os.environ, 'PYTHONPATH': 'src:scripts'})
        if any(r['stage'] != 'validate' for r in selected):
            preflight(['scripts/run_prepared.py', '--config', args.config, '--check-validation'])
        preflight(['-m', 'pytest', '-q'])
    for run in selected:
        env = {**os.environ, 'PYTHONPATH': 'src:scripts'}
        if args.backend == 'local':
            cmd = command(config, run)
        else:
            logdir = Path(config['output']) / 'slurm'
            env.update(RUN_ID=run['id'], RUN_CONFIG=args.config)
            cmd = ['sbatch', '--parsable', f"--account={config['account']}",
                   f"--partition={config['partition']}", f"--time={run['hours']:02d}:00:00",
                   f"--job-name=review-{run['id']}", f"--output={logdir}/{run['id']}-%j.out",
                   '--export=ALL', 'scripts/slurm/prepared.sbatch']
        print(f"{run['stage']}/{run['id']}: {shlex.join(cmd)}", flush=True)
        if not args.execute:
            if args.backend == 'slurm':
                print('  payload:', shlex.join(command(config, run)))
            continue
        if args.backend == 'local':
            import torch
            if not torch.cuda.is_available():
                raise SystemExit('Prepared training/evaluation requires a CUDA allocation; nothing launched.')
            subprocess.run(cmd, check=True, env=env)
        else:
            logdir.mkdir(parents=True, exist_ok=True)
            marker = logdir / f"{run['id']}.submission.json"
            # Exclusive creation prevents accidental duplicate paid jobs.
            with marker.open('x') as f:
                f.write(json.dumps({'state': 'submitting', 'command': cmd}) + '\n')
            submitted = subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
            marker.write_text(json.dumps({'job_id': submitted.stdout.strip(), 'command': cmd}) + '\n')
            print('Submitted', submitted.stdout.strip())


if __name__ == '__main__':
    main()
