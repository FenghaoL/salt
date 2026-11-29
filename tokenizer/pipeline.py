"""Schedule preparation, matched tokenizer training and the two downstream policies."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent / 'runner'))
from cli import atomic_json, environment, exclusive_lock, file_sha, load, preflight

STEPS = 20000
REVISION = '060db6499f32faf8b98477b0a26969ef7d8b9987'
STAGES = ('prepare', 'rqvae', 'salt', 'policies')


def submit(root, stage, parent=None):
    state_path = root / 'chain.json'
    old = load(state_path) if state_path.is_file() else {}
    count = old.get('count', 0) + 1
    if count > 24:
        raise RuntimeError('Too many tokenizer stage submissions')
    workflow = load(root / 'reference.json')
    resources = workflow['machine']['slurm']
    gpu = stage in ('rqvae', 'salt')
    cmd = ['sbatch', '--parsable', '--nodes=1', '--ntasks=1',
           '--job-name=tok-' + stage, '--account=' + resources['account'],
           '--partition=' + (resources['train_partition'] if gpu else 'standard'),
           '--cpus-per-task=' + str(resources['train_cpus']), '--mem=' + resources['train_memory'],
           '--time=' + (resources['walltime'] if stage != 'policies' else '00:30:00'),
           '--output=' + str(root / 'logs/%j.log')]
    if gpu:
        cmd.append('--gres=' + resources['train_gres'])
    if resources.get('email'):
        cmd.extend(['--mail-user=' + resources['email'], '--mail-type=BEGIN,END,FAIL'])
    if parent:
        cmd.extend(['--dependency=afterok:' + parent, '--kill-on-invalid-dep=yes'])
    cmd += [str(SOURCE / 'pipeline.sbatch'), sys.executable, str(Path(__file__).resolve()), str(root), stage]
    record = dict(state='submission_uncertain', stage=stage, count=count, parent=parent, command=cmd)
    atomic_json(state_path, record)
    outcome = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if outcome.returncode:
        atomic_json(state_path, {**record, 'state': 'submission_failed', 'error': outcome.stderr})
        raise RuntimeError(outcome.stderr)
    job = outcome.stdout.strip().split(';')[0]
    if not job.isdecimal():
        raise RuntimeError('Could not determine job ID. Reconcile the submission before retrying.')
    record.update(state='submitted', job_id=job)
    atomic_json(root / 'logs' / f'submitted-{job}.json', record)
    atomic_json(state_path, record)
    print('SUBMITTED', job, stage, flush=True)


def verify_pair(root):
    a, b = root / 'rqvae', root / 'salt'
    first, second = (load(p / 'status.json') for p in (a, b))
    if first['step'] != STEPS or second['step'] != STEPS:
        raise RuntimeError('Policy launch requires both tokenizers to finish')
    if first['initial_hash'] != second['initial_hash']:
        raise RuntimeError('Tokenizer initial weights differ')

    def samples(p):
        rows = [json.loads(line) for line in (p / 'metrics.jsonl').read_text().splitlines()]
        if [x['step'] for x in rows] != list(range(1, STEPS + 1)):
            raise RuntimeError(f'Incomplete tokenizer metrics: {p}')
        return [(x['samples_sha256'], x['lr']) for x in rows]

    if samples(a) != samples(b):
        raise RuntimeError('Tokenizer sample sequences or learning rates differ')
    atomic_json(root / 'tokenizer-comparison.json', dict(
        steps=STEPS, initial_weights_match=True, samples_and_lr_match=True,
        final_weights_differ=first['final_hash'] != second['final_hash'],
    ))


def stage(root, name):
    current = load(root / 'chain.json')
    job = os.environ['SLURM_JOB_ID']
    if current.get('job_id') != job or current.get('stage') != name:
        raise RuntimeError('Job does not match the recorded pipeline submission')
    reference = root / 'reference.json'
    w = load(reference)
    m = w['machine']
    x = m['paths']
    env = environment(m, m['slurm']['train_cpus'])
    env['PYTHONPATH'] = os.pathsep.join([str(SOURCE.parent), env['PYTHONPATH']])
    env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED='42', HF_HUB_OFFLINE='1')
    qwen = Path(w['tokenizer']['qwen_snapshot'])
    if qwen.name != REVISION:
        raise ValueError('Expected the pinned Qwen2.5-0.5B revision')
    data = root / 'episodes.npz'

    def child(*args):
        subprocess.run([x['train_python'], '-u', *map(str, args)], env=env, check=True)

    if name == 'prepare':
        if not data.exists():
            child(SOURCE / 'episodes.py', reference, data)
        # Compute the immutable input hashes once; check them on each segment.
        atomic_json(root / 'inputs.json', {
            'packed_sha256': file_sha(data),
            'qwen_sha256': {f: file_sha(qwen / f) for f in
                            ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors')},
        })
        next_stage = 'rqvae'
    elif name in ('rqvae', 'salt'):
        inputs = load(root / 'inputs.json')
        if file_sha(data) != inputs['packed_sha256']:
            raise RuntimeError('Packed Bridge trajectories changed')
        for filename, digest in inputs['qwen_sha256'].items():
            if file_sha(qwen / filename) != digest:
                raise RuntimeError(f'Frozen Qwen artifact changed: {filename}')
        info = subprocess.check_output(['scontrol', 'show', 'job', job, '-o'], text=True, timeout=30)
        end = re.search(r'\bEndTime=(\S+)', info)
        if not end:
            raise RuntimeError('No Slurm job deadline found')
        deadline = datetime.fromisoformat(end[1]).timestamp() - m['slurm']['save_margin_seconds']
        destination = root / name
        resume = (destination / 'latest.pt').is_file()
        cmd = [SOURCE/'train.py', '--data', data, '--qwen', qwen, '--output', destination,
               '--weight', '0' if name == 'rqvae' else '0.1', '--steps', STEPS,
               '--microbatch', '4', '--accumulation', '32', '--seed', '42',
               '--stop-at-epoch', deadline]
        if resume:
            cmd.append('--resume')
        with exclusive_lock(root / f'{name}.lock'):
            child(*cmd)
        status = load(destination / 'status.json')
        if status['state'] == 'paused':
            if not (destination / 'latest.pt').is_file():
                raise RuntimeError('No committed tokenizer checkpoint for continuation')
            next_stage = name
        elif status['state'] == 'finished' and status['step'] == STEPS:
            next_stage = 'salt' if name == 'rqvae' else 'policies'
        else:
            raise RuntimeError(f'Unexpected tokenizer segment result: {status}')
    else:
        verify_pair(root)
        for label in ('rqvae', 'salt'):
            policy = root / f'policy-{label}'
            if (policy / 'chain.json').exists():
                submission = load(policy / 'chain.json')
                if submission.get('state') not in ('submitted', 'finished'):
                    raise RuntimeError(f'Policy launch needs reconciliation: {policy}')
                continue
            subprocess.run([sys.executable, str(SOURCE / 'launch_policy.py'), str(reference),
                            str(root / label / 'export'), str(policy)], check=True)
        atomic_json(root / 'chain.json', dict(state='policies_submitted', job_id=job, count=current['count']))
        return
    submit(root, next_stage, job)


def launch(reference, root, qwen):
    w = load(reference)
    w['experiment']['name'] = 'bridge27575_local_rvq_seed42'
    w['experiment']['training'].update(seed=42, strict_determinism=True)
    w['experiment']['evaluation']['group_tasks'] = True
    snapshot = qwen.absolute()
    if snapshot.name != REVISION or not (snapshot / 'model.safetensors').is_file():
        raise ValueError('Supply the pinned local Qwen2.5-0.5B snapshot')
    w['tokenizer'] = {'qwen_snapshot': str(snapshot)}
    assert w['experiment']['training']['selection_episodes'] == 27575
    assert w['experiment']['evaluation']['seed_start'] == 1000
    assert w['experiment']['evaluation']['episodes_per_task'] == 24
    versions = preflight(w['machine'], w['experiment'])
    print('PREFLIGHT', versions, flush=True)
    root.mkdir(parents=True)
    (root / 'logs').mkdir()
    atomic_json(root / 'reference.json', w)
    with exclusive_lock(root / 'chain.lock'):
        submit(root, 'prepare')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    start = sub.add_parser('launch')
    start.add_argument('reference', type=Path)
    start.add_argument('root', type=Path)
    start.add_argument('--qwen', type=Path, required=True)
    execute = sub.add_parser('stage')
    execute.add_argument('root', type=Path)
    execute.add_argument('stage', choices=STAGES)
    args = p.parse_args()
    if args.command == 'launch':
        launch(args.reference, args.root, args.qwen)
    else:
        # A job can start before sbatch returns to its submitter. Wait until
        # the submitter has committed the job ID in the chain journal.
        with (args.root / 'chain.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                stage(args.root, args.stage)
            except Exception as exc:
                atomic_json(args.root / 'failure.json', dict(stage=args.stage, error=repr(exc),
                            job_id=os.environ.get('SLURM_JOB_ID')))
                raise


if __name__ == '__main__':
    main()
