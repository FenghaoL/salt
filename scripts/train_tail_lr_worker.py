"""Single-GPU training segment. Complete snapshots are compatible across jobs."""
import argparse
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

# Disable inherited torch2.2 FlashAttention extension in the Blackwell environment.
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
import transformers.utils
import transformers.utils.import_utils
transformers.utils.is_flash_attn_2_available=lambda:False
transformers.utils.import_utils.is_flash_attn_2_available=lambda:False
STOP = None


def request_stop(signum, _frame):
    global STOP
    STOP = signal.Signals(signum).name


# Register before importing the ML frameworks: a warning during setup is remembered.
signal.signal(signal.SIGUSR1, request_stop)
signal.signal(signal.SIGTERM, request_stop)

from resume_state import Snapshots, atomic_json, exclusive_lock, file_sha
from libero_step_timing import report as timing_report
from bridge27575_stream import setup_runtime, training_dataset


def build(config, branch):
    import numpy as np
    import tensorflow as tf
    import torch
    import importlib.metadata as metadata
    for package, key in [('torch','torch_version'), ('tensorflow','tensorflow_version')]:
        if metadata.version(package) != config[key]:
            raise RuntimeError('Environment changed since run initialization: '+package)
    for filename, digest in config.get('source_sha256', {}).items():
        if file_sha(Path(__file__).parent/filename) != digest:
            raise RuntimeError('Training/data source changed since run initialization: '+filename)
    setup_runtime(config['seed'], config['cpus'])
    if config['mode'] == 'toy':
        data = tf.data.Dataset.range(97).shuffle(16, seed=config['seed']).repeat()
        options = tf.data.Options()
        options.deterministic = True
        options.threading.private_threadpool_size = 1
        data = data.with_options(options)
        model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(.2), torch.nn.Linear(8, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'])
        iterator = iter(data)
        def microbatch():
            ids = [int(next(iterator).numpy()) for _ in range(config['batch_size'])]
            # Exercise Python, NumPy, and PyTorch stochastic state in the same loop as production.
            x = torch.tensor([[i/97, (i % 7)/7, random.random()+np.random.normal()] for i in ids], dtype=torch.float32)
            y = torch.tensor([[i/97] for i in ids], dtype=torch.float32)
            return torch.nn.functional.mse_loss(model(x), y), [str(i) for i in ids]
        vq = None
    else:
        if not torch.cuda.is_available() or 'Blackwell' not in torch.cuda.get_device_name(0):
            raise RuntimeError('Production configuration requires one Blackwell GPU; CPU fallback is disabled')
        for path_key, hash_key in [('statistics', 'statistics_sha256'), ('vq_weights', 'vq_weights_sha256'), ('selection', 'selection_sha256')]:
            if file_sha(config[path_key]) != config[hash_key]:
                raise RuntimeError('Frozen training artifact changed: ' + path_key)
        stats = json.loads(Path(config['statistics']).read_text())
        if stats['scope'] != 'full_train' and not config.get('allow_test_statistics', False):
            raise RuntimeError('Production requires full-train normalization, not pilot statistics')
        if stats['data_root'] != config['data_root']:
            raise RuntimeError('Normalization statistics belong to another data root')
        data = training_dataset(config, stats)
        iterator = iter(data)
        from prismatic.models import load
        from prismatic.vla.action_tokenizer import VQActionTokenizer
        from prismatic.vla.datasets.datasets import RLDSBatchTransform
        from prismatic.util.data_utils import PaddedCollatorForActionPrediction
        from PIL import Image
        model = load(Path(config['base_vlm'])).to('cuda')
        model.freeze_backbones(config['train_stage'])
        if config['gradient_checkpointing']:
            model.llm_backbone.enable_gradient_checkpointing()
        else:
            model.llm_backbone.llm.gradient_checkpointing_disable()
        if bool(model.llm_backbone.llm.is_gradient_checkpointing)!=config['gradient_checkpointing']:
            raise RuntimeError('Gradient checkpointing setting mismatch')
        model.llm_backbone.llm.config.use_cache = False
        tokenizer = model.llm_backbone.tokenizer
        action_tokenizer = VQActionTokenizer(tokenizer, vq_vae_path=config['vq_dir'], device='cpu', use_extra=True)
        vq = action_tokenizer.vq_vae
        for module in (vq.encoder, vq.decoder, vq.vq_layer):
            module.eval().requires_grad_(False)
        transform = RLDSBatchTransform(action_tokenizer, tokenizer, model.vision_backbone.get_image_transform(),
                                       model.llm_backbone.prompt_builder_fn)
        collator = PaddedCollatorForActionPrediction(min(tokenizer.model_max_length, 2048), tokenizer.pad_token_id)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                     lr=config['learning_rate'], weight_decay=config['weight_decay'])
        def microbatch():
            batch, ids = [], []
            for _ in range(config['batch_size']):
                record = tf.nest.map_structure(lambda x: x.numpy(), next(iterator))
                ids.append(record.pop('sample_id').decode())
                image = Image.open(io.BytesIO(record['observation']['image_primary'][0])).convert('RGB')
                record['observation']['image_primary'] = np.asarray(image.resize((224,224)))[None]
                batch.append(transform(record))
            batch = collator(batch)
            batch.pop('dataset_names', None)
            pixels = batch.pop('pixel_values')
            pixels = {k: v.cuda() for k,v in pixels.items()} if isinstance(pixels, dict) else pixels.cuda()
            batch = {k: v.cuda() for k,v in batch.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**batch, pixel_values=pixels, use_cache=False).loss
            return loss, ids
    from tail_lr_common import multiplier
    def schedule(step):
        return multiplier(step, branch, config)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    return model, optimizer, scheduler, iterator, microbatch, vq


def run(args):
    import torch
    run_dir = args.run_dir.resolve()
    full = json.loads((run_dir / 'run.json').read_text())
    config = full['training']
    # A monotonic deadline survives wall-clock corrections after segment startup.
    deadline = time.monotonic()+max(0, args.stop_at_epoch-time.time()) if args.stop_at_epoch else float('inf')
    branch = full['branch']
    model, optimizer, scheduler, iterator, microbatch, vq = build(config, branch)
    snapshots = Snapshots(run_dir, config, model, optimizer, scheduler, iterator, vq, keep=2)
    step, samples_seen, loaded = snapshots.restore()
    from tail_lr_common import apply_restored_lr, read_metrics
    apply_restored_lr(optimizer, scheduler, step, branch, config)
    metrics_path=run_dir/'metrics.jsonl'
    if metrics_path.exists():
        previous=read_metrics(run_dir)
        uncommitted=[r for r in previous if r['step']>step]
        if uncommitted:
            backup=run_dir/f'metrics-interrupted-{time.time_ns()}.jsonl'
            backup.write_text(''.join(json.dumps(r)+'\n' for r in uncommitted))
            temp=run_dir/'metrics-recovered.tmp'
            temp.write_text(''.join(json.dumps(r)+'\n' for r in previous if r['step']<=step))
            os.replace(temp,metrics_path)
    reference={}
    if branch in ['B','C','D']:
        reference={r['step']:r['sample_digest'] for r in read_metrics(run_dir.parent/'branch_A')}
        if not reference:
            raise RuntimeError('Reference branch A has no samples; refusing unverified branch')
    def save_checkpoint(at_step, seen):
        print('SAVE_START',at_step,'epoch',time.time(),flush=True)
        began=time.monotonic()
        location=snapshots.save(at_step,seen,extra={'branch':branch})
        print('SAVE_FINISHED',at_step,'seconds',time.monotonic()-began,flush=True)
        return location
    gc.collect()
    start_step = step
    atomic_json(run_dir / 'status.json', {'state': 'running', 'global_step': step,
        'start_step': start_step, 'loaded_checkpoint': loaded, 'job_id': os.environ.get('SLURM_JOB_ID')})
    print('RESUME', step, 'samples_seen', samples_seen, 'checkpoint', loaded, flush=True)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    params = [p for p in model.parameters() if p.requires_grad]
    reason = None
    last_snapshot_step = step if loaded else None
    while step < config['target_steps']:
        if STOP or time.monotonic() >= deadline or (run_dir / 'PAUSE').exists():
            reason = STOP or ('manual_pause' if (run_dir / 'PAUSE').exists() else 'time_budget')
            break
        if args.pause_at_step and step >= args.pause_at_step:
            reason = 'screening_limit'
            break
        started = time.monotonic()
        update_lr = optimizer.param_groups[0]['lr']
        digest, first, last, losses = hashlib.sha256(), None, None, []
        for _ in range(config['grad_accum']):
            loss, ids = microbatch()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            (loss / config['grad_accum']).backward()
            losses.append(loss.detach())
            for sample_id in ids:
                first = sample_id if first is None else first
                last = sample_id
                digest.update((sample_id+'\n').encode())
        if reference and reference.get(step+1) != digest.hexdigest():
            raise RuntimeError('Training sample order mismatch at step '+str(step+1))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError('Non-finite gradient norm')
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        samples_seen += config['batch_size'] * config['grad_accum']
        if config.get('toy_update_delay', 0):
            time.sleep(config['toy_update_delay'])
        audit = {'branch': branch, 'step': step, 'loss': float(torch.stack(losses).mean()), 'lr': update_lr, 'next_lr': scheduler.get_last_lr()[0],
                 'first_sample': first, 'last_sample': last, 'sample_digest': digest.hexdigest(),
                 'seconds': time.monotonic()-started, 'samples_per_step': config['batch_size']*config['grad_accum']}
        if config['mode'] != 'toy':
            audit['gpu'] = torch.cuda.get_device_name(0)
            audit['peak_gpu_gib'] = torch.cuda.max_memory_allocated()/2**30
        with (run_dir / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(audit)+'\n')
            f.flush()
        print(json.dumps(audit), flush=True)
        if step <= 10 or step % 10 == 0:
            atomic_json(run_dir/'step-timing.json',timing_report(run_dir))
        atomic_json(run_dir/'status.json', {'state':'running', 'global_step':step,
                    'start_step':start_step, 'samples_seen':samples_seen,
                    'loaded_checkpoint':loaded, 'last_checkpoint_step':last_snapshot_step,
                    'job_id':os.environ.get('SLURM_JOB_ID')})
        # Test hook uses the same actual Unix signal handler, during the real training process.
        if args.test_signal_after_updates and step-start_step >= args.test_signal_after_updates:
            os.kill(os.getpid(), signal.SIGUSR1)
        if step % full['automation']['checkpoint_every'] == 0 and step < config['target_steps']:
            location = save_checkpoint(step, samples_seen)
            last_snapshot_step = step
            print('PERIODIC_CHECKPOINT', location, flush=True)
        if args.segment_updates and step-start_step >= args.segment_updates:
            reason = 'segment_update_limit'
            break
    finished = step >= config['target_steps']
    reason = 'target_reached' if finished else reason or STOP or 'time_budget'
    started = time.monotonic()
    if last_snapshot_step != step:
        save_checkpoint(step, samples_seen)
    checkpoint_seconds = time.monotonic()-started
    atomic_json(run_dir / 'status.json', {'state': 'finished' if finished else 'paused',
        'reason': reason, 'global_step': step, 'start_step': start_step,
        'samples_seen': samples_seen, 'loaded_checkpoint': loaded,
        'job_id': os.environ.get('SLURM_JOB_ID'), 'checkpoint_seconds': checkpoint_seconds})
    print('SEGMENT_COMPLETE', reason, 'step', step, 'checkpoint_seconds', checkpoint_seconds, flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--stop-at-epoch', type=float)
    p.add_argument('--pause-at-step',type=int,default=0)
    p.add_argument('--segment-updates', type=int, default=0)
    p.add_argument('--test-signal-after-updates', type=int, default=0)
    p.add_argument('--ready-file', type=Path)
    args=p.parse_args()
    with exclusive_lock(args.run_dir / 'training.lock'):
        if args.ready_file:
            args.ready_file.write_text('SIGUSR1 handler installed\n')
        try:
            run(args)
        except BaseException as error:
            atomic_json(args.run_dir / 'failure.json', {'error': repr(error), 'job_id': os.environ.get('SLURM_JOB_ID')})
            raise


if __name__ == '__main__':
    main()
