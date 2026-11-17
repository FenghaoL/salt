"""Create/control finite Slurm continuation chains; status reads local files only."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import time
import uuid

from resume_state import atomic_json, exclusive_lock, file_sha

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets')
NOTICE = False


def notice(_signum, _frame):
    global NOTICE
    NOTICE = True


def wall_seconds(value):
    fields = value.split(':')
    if len(fields) != 3 or not all(x.isdigit() for x in fields):
        raise ValueError('Use HH:MM:SS for walltime')
    h,m,s = map(int, fields)
    if m >= 60 or s >= 60:
        raise ValueError('Invalid walltime')
    return h*3600+m*60+s


def load_run(run_dir):
    return json.loads((Path(run_dir) / 'run.json').read_text())


def init(args):
    import importlib.metadata as metadata
    run_dir = args.run_dir.resolve()
    if (run_dir / 'run.json').exists():
        raise RuntimeError('Run already initialized; use start/resume, not init')
    toy = args.mode == 'toy'
    if wall_seconds(args.walltime) <= args.stop_before+60:
        raise ValueError('Walltime must exceed save margin by at least 60 seconds')
    train = {'schema': 1, 'mode': args.mode, 'seed': args.seed, 'cpus': 2,
             'batch_size': args.batch_size or (2 if toy else 32),
             'grad_accum': args.grad_accum or (2 if toy else 4),
             'target_steps': args.target_steps or (6 if toy else 15000),
             'learning_rate': .001 if toy else 1e-4, 'weight_decay': .01 if toy else 0.0,
             'schedule': 'cosine', 'warmup_steps': 2 if toy else 300,
             'min_learning_rate': 0.0 if toy else 2e-6,
             'gradient_checkpointing': False, 'shuffle_buffer': 4096, 'torch_version': metadata.version('torch'),
             'tensorflow_version': metadata.version('tensorflow')}
    train['source_sha256']={name:file_sha(ROOT/'scripts'/name) for name in
                          ['train_bridge6400_lr5_resumable.py','resume_state.py','bridge27575_stream.py','libero_step_timing.py','lr5_schedule.py']}
    if toy:
        train['toy_update_delay']=args.toy_update_delay
    if not toy:
        stats_path = args.statistics.resolve()
        stats = json.loads(stats_path.read_text())
        selection=ROOT/'configs/subsets/bridge6400/selection.json'
        verification=json.loads((ROOT/'outputs/bridge6400-validation.json').read_text())
        if verification.get('status')!='PASS' or verification['selection_sha256']!=file_sha(selection):
            raise RuntimeError('Run full subset membership/iterator verification first')
        if stats['scope'] != 'full_train' and not args.allow_test_statistics:
            raise RuntimeError('Compute full normalization with scripts/prepare_bridge_stats.sbatch first')
        base = ROOT / 'checkpoints/minivla/prism-qwen25-extra-dinosiglip-224px-0_5b'
        vq_dir = ROOT / 'checkpoints/tokenizer/bridge_vqvae'
        if not (base / 'checkpoints/latest-checkpoint.pt').is_file():
            raise RuntimeError('Missing base VLM checkpoint')
        train.update(data_root=stats['data_root'], statistics=str(stats_path),
                     statistics_sha256=file_sha(stats_path), base_vlm=str(base), vq_dir=str(vq_dir),
                     vq_weights=str(vq_dir/'checkpoints/model.pt'),
                     vq_weights_sha256=file_sha(vq_dir/'checkpoints/model.pt'),
                     train_stage='vla-full-train', dataset='bridge6400', train_split='manifest-selected original train', selection=str(selection), selection_sha256=file_sha(selection), selection_episodes=6400, allow_test_statistics=args.allow_test_statistics)
    config = {'training': train,
              'slurm': {'account': args.account, 'walltime': args.walltime, 'stop_before': args.stop_before,
                        'partition': 'standard' if toy else 'gpu-rtx6000', 'memory': '2G' if toy else '64G'},
              'automation': {'auto_continue': not args.no_auto_continue,
                             'checkpoint_every': args.checkpoint_every, 'max_segments': args.max_segments,
                             'screening_step': 0 if toy else 3000,
                             'segment_updates': args.segment_updates,
                             'test_signal_after_updates': args.test_signal_after_updates}}
    if min(train['batch_size'], train['grad_accum'], train['target_steps'], args.checkpoint_every, args.max_segments) < 1:
        raise ValueError('Counts must be positive')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'logs').mkdir(exist_ok=True)
    atomic_json(run_dir/'run.json', config)
    print('Initialized:', run_dir)
    print(json.dumps(config, indent=2))


def submit(run_dir, parent=None, segment=0, clear_pause=False):
    run_dir = Path(run_dir).resolve()
    config = load_run(run_dir)
    with exclusive_lock(run_dir/'submission.lock'):
        chain_path = run_dir/'chain.json'
        old = json.loads(chain_path.read_text()) if chain_path.exists() else {}
        if old.get('state') == 'submission_uncertain':
            raise RuntimeError('Previous submission is uncertain; reconcile its job before retrying')
        if parent and old.get('parent') == str(parent) and old.get('state') == 'submitted':
            return old['job_id']  # Idempotent continuation submission.
        if parent is None and old.get('job_id'):
            # One explicit control request, not a scheduler polling loop.
            query = subprocess.run(['squeue','-h','-j',str(old['job_id']),'-o','%T'], text=True,capture_output=True,timeout=30)
            if query.returncode and 'Invalid job id' not in query.stderr and 'Invalid job ID' not in query.stderr:
                raise RuntimeError('Cannot verify old job state; refusing duplicate submission: '+query.stderr)
            active = query.stdout.strip()
            if active:
                raise RuntimeError('This run already has an active/queued job: ' + str(old['job_id']))
        if clear_pause:
            run_dir.joinpath('PAUSE').unlink(missing_ok=True)
        if (run_dir/'PAUSE').exists():
            raise RuntimeError('Run is manually paused; use resume to clear PAUSE')
        name = 'salt-resume-' + hashlib.sha256(str(run_dir).encode()).hexdigest()[:10]
        slurm = config['slurm']
        cmd = ['sbatch','--parsable', '--job-name='+name, '--account='+slurm['account'],
               '--partition='+slurm['partition'], '--time='+slurm['walltime'],
               '--cpus-per-task='+str(config['training']['cpus']), '--mem='+slurm['memory'],
               '--signal=B:USR1@'+str(slurm['stop_before']),
               '--output='+str(run_dir/'logs/%j.log')]
        if config['training']['mode'] != 'toy':
            cmd.append('--gres=gpu:rtx_pro_6000_blackwell:1')
        if parent:
            cmd += ['--dependency=afterok:'+str(parent), '--kill-on-invalid-dep=yes']
        cmd += [str(ROOT/'scripts/train_bridge6400_lr5_resumable.sbatch'), str(run_dir), str(segment)]
        intent = {'state': 'submission_uncertain', 'parent': str(parent) if parent else None,
                  'segment': segment, 'submission_token': uuid.uuid4().hex, 'command': cmd}
        atomic_json(chain_path, intent)  # Crash after sbatch must not cause blind duplicate submissions.
        completed = subprocess.run(cmd, text=True, capture_output=True,timeout=60)
        if completed.returncode:
            atomic_json(chain_path, {**intent, 'state': 'submission_failed', 'error': completed.stderr})
            raise RuntimeError('sbatch rejected continuation: '+completed.stderr)
        job_id = completed.stdout.strip().split(';')[0]
        if not re.fullmatch(r'\d+', job_id):
            raise RuntimeError('Cannot parse submission response; reconcile before retrying: '+completed.stdout)
        atomic_json(chain_path, {**intent, 'state': 'submitted', 'job_id': job_id})
        print('SUBMITTED', job_id, 'segment', segment, 'parent', parent, flush=True)
        return job_id


def next_milestone(step, milestones):
    return next((s for s in sorted(set(milestones)) if s > step), None)


def archive_milestone(run_dir, step):
    """Hard links retain immutable checkpoint files after rolling copies are deleted."""
    latest = json.loads((run_dir/'latest.json').read_text())
    if latest['global_step'] != step:
        raise RuntimeError('Milestone checkpoint is not committed')
    name = latest['current']
    destination = run_dir/'milestones'/f'step-{step:08d}'
    if destination.exists():
        if json.loads((destination/'latest.json').read_text())['current'] != name:
            raise RuntimeError('Milestone archive conflicts with current checkpoint')
        return destination
    temporary = destination.with_name(destination.name+'.tmp')
    temporary.parent.mkdir(exist_ok=True)
    if temporary.exists():
        shutil.rmtree(temporary)
    (temporary/'checkpoints').mkdir(parents=True)
    shutil.copytree(run_dir/'checkpoints'/name,temporary/'checkpoints'/name,copy_function=os.link)
    for filename in ['run.json','latest.json','status.json']:
        atomic_json(temporary/filename,json.loads((run_dir/filename).read_text()))
    os.replace(temporary,destination)
    print('MILESTONE_RETAINED',destination,flush=True)
    return destination


def supervise(run_dir, segment):
    global NOTICE
    run_dir = run_dir.resolve()
    config = load_run(run_dir)
    signal.signal(signal.SIGUSR1, notice)
    signal.signal(signal.SIGTERM, notice)
    job_id = os.environ['SLURM_JOB_ID']
    if (run_dir/'PAUSE').exists():
        atomic_json(run_dir/'chain.json',{'state':'paused','job_id':job_id,'segment':segment})
        print('MANUALLY_PAUSED_BEFORE_START',flush=True)
        return
    previous_status = run_dir/'status.json'
    if previous_status.exists() and json.loads(previous_status.read_text()).get('state')=='finished':
        print('ALREADY_FINISHED_NO_TRAINING',flush=True)
        return
    # Query once per segment. Both the watchdog and trainer subsequently use local clocks.
    description = subprocess.check_output(['scontrol','show','job',job_id,'-o'], text=True,timeout=30)
    end = re.search(r'\bEndTime=(\S+)', description)
    if not end or end[1] in ('Unknown', 'N/A'):
        raise RuntimeError('Cannot obtain scheduler end time; refusing an unbounded segment')
    stop_at = datetime.datetime.fromisoformat(end[1]).timestamp() - config['slurm']['stop_before']
    print('SAVE_DEADLINE_EPOCH', stop_at, 'margin_seconds', config['slurm']['stop_before'], flush=True)
    ready = run_dir/('signal-ready-'+job_id)
    command = [sys.executable, '-u', str(ROOT/'scripts/train_bridge6400_lr5_resumable.py'), '--run-dir', str(run_dir),
               '--stop-at-epoch', str(stop_at), '--ready-file', str(ready)]
    automation = config['automation']
    command += ['--pause-at-step',str(automation.get('screening_step',0))]
    if automation['segment_updates']:
        command += ['--segment-updates',str(automation['segment_updates'])]
    if automation['test_signal_after_updates']:
        command += ['--test-signal-after-updates',str(automation['test_signal_after_updates'])]
    child = subprocess.Popen(command)
    forwarded = False
    try:
        while child.poll() is None:
            if (NOTICE or time.time() >= stop_at) and not forwarded and ready.exists():
                child.send_signal(signal.SIGUSR1)
                forwarded = True
                print('FORWARDED_SAVE_SIGNAL', 'slurm_signal' if NOTICE else 'deadline_watchdog', flush=True)
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        child.send_signal(signal.SIGTERM)
        child.wait()
        raise
    finally:
        ready.unlink(missing_ok=True)
    if child.returncode != 0:
        raise RuntimeError('Trainer failed; automatic chain stopped. Exit='+str(child.returncode))
    status = json.loads((run_dir/'status.json').read_text())
    if status.get('job_id') != job_id or not (run_dir/'latest.json').exists():
        raise RuntimeError('Missing current committed checkpoint/status; refusing continuation')
    if status['state'] == 'finished':
        atomic_json(run_dir/'chain.json',{'state':'finished','job_id':job_id,'segment':segment})
        print('TRAINING_FINISHED', status['global_step'], flush=True)
        return
    if status['global_step'] <= status['start_step']:
        raise RuntimeError('Segment made no progress; refusing an infinite resubmission loop')
    if status.get('reason') == 'screening_limit':
        step = status['global_step']
        archive_milestone(run_dir, step)
        atomic_json(run_dir/'chain.json',{'state':'validating','job_id':job_id,'segment':segment,'step':step})
        print('SCREENING_VALIDATION_START',step,flush=True)
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/validate_lr5_screen.py'),'--run-dir',str(run_dir),
                        '--output',str(run_dir/f'validation-step-{step:08d}.json')],check=True)
        if not (run_dir/'baseline-validation.json').exists():
            subprocess.run([sys.executable,'-u',str(ROOT/'scripts/validate_lr5_screen.py'),'--run-dir',
                            str(run_dir.parent/'bridge6400_vq_minivla_15k'),'--output',str(run_dir/'baseline-validation.json')],check=True)
        next_step = next_milestone(step, automation.get('milestones',[]))
        if next_step is not None and not (run_dir/'PAUSE').exists():
            config['automation']['screening_step'] = next_step
            atomic_json(run_dir/'run.json',config)
            print('MILESTONE_VALIDATED_CONTINUING',step,'next',next_step,flush=True)
        else:
            atomic_json(run_dir/'chain.json',{'state':'paused','job_id':job_id,'segment':segment,'step':step})
            print('MILESTONE_VALIDATED_PAUSED',step,flush=True)
            return
    if not automation['auto_continue'] or (run_dir/'PAUSE').exists():
        atomic_json(run_dir/'chain.json',{'state':'paused','job_id':job_id,'segment':segment})
        print('PAUSED_WITHOUT_CONTINUATION', flush=True)
        return
    if segment+1 >= automation['max_segments']:
        raise RuntimeError('Maximum segment count reached; saved state retained, chain stopped')
    submit(run_dir, parent=job_id, segment=segment+1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    create=sub.add_parser('init')
    create.add_argument('--run-dir',type=Path,required=True)
    create.add_argument('--mode',choices=['minivla','toy'],default='minivla')
    create.add_argument('--statistics',type=Path,default=DATA/'bridge_train_statistics.json')
    create.add_argument('--allow-test-statistics',action='store_true',help='Explicit integration tests only')
    create.add_argument('--account',default='cse595f26_class')
    create.add_argument('--walltime',default='04:00:00')
    create.add_argument('--stop-before',type=int,default=600)
    create.add_argument('--batch-size',type=int)
    create.add_argument('--grad-accum',type=int)
    create.add_argument('--target-steps',type=int)
    create.add_argument('--seed',type=int,default=7)
    create.add_argument('--checkpoint-every',type=int,default=100)
    create.add_argument('--max-segments',type=int,default=512)
    create.add_argument('--no-auto-continue',action='store_true')
    create.add_argument('--segment-updates',type=int,default=0)
    create.add_argument('--test-signal-after-updates',type=int,default=0)
    create.add_argument('--toy-update-delay',type=float,default=0,help='Test-only slowdown, ignored for real training')
    for name in ['start','resume','pause','status','segment']:
        s=sub.add_parser(name)
        s.add_argument('--run-dir',type=Path,required=True)
        if name=='segment':
            s.add_argument('--segment-index',type=int,required=True)
    args=p.parse_args()
    if args.command=='init':
        init(args)
    elif args.command=='segment':
        supervise(args.run_dir,args.segment_index)
    elif args.command=='status':
        for name in ['status.json','chain.json','latest.json','failure.json']:
            path=args.run_dir/name
            if path.exists():
                print(name, path.read_text())
    elif args.command=='pause':
        args.run_dir.joinpath('PAUSE').write_text('User requested pause; do not auto-continue.\n')
        print('Pause requested; current optimizer update will finish before saving.')
    else:
        status_path=args.run_dir/'status.json'
        if status_path.exists() and json.loads(status_path.read_text()).get('state')=='finished':
            print('Training is already complete; no job submitted.')
            return
        with exclusive_lock(args.run_dir/'training.lock'):
            submit(args.run_dir,clear_pause=args.command=='resume')


if __name__=='__main__':
    main()
