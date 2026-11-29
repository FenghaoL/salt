"""Train matched residual tokenizers, with or without frozen Qwen instruction recovery."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from episodes import Episodes, sha
from salt_model import FrozenInstructionModel, ResidualTokenizer, objective

PROMPT = 'Describe the robot action: '
QWEN_REVISION = '060db6499f32faf8b98477b0a26969ef7d8b9987'
STOP = False


def stop(*_):
    global STOP
    STOP = True


def tensor_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(f'{name}:{tensor.dtype}:{tuple(tensor.shape)}\n'.encode())
        data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        h.update(memoryview(data))
    return h.hexdigest()


def atomic_save(value, path):
    from resume_state import sync_directory
    temp = path.with_suffix('.partial')
    with temp.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    sync_directory(path.parent)


def run(args):
    from blackwell import disable_legacy_flash_attention
    from resume_state import atomic_json, capture_rng, restore_rng

    disable_legacy_flash_attention()

    if not torch.cuda.is_available() or 'Blackwell' not in torch.cuda.get_device_name():
        raise RuntimeError('Allocate one RTX PRO 6000 Blackwell for this workflow')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '2')))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    data = Episodes(args.data)
    if args.qwen.name != QWEN_REVISION or not (args.qwen / 'model.safetensors').is_file():
        raise ValueError('Expected the pinned Qwen2.5-0.5B snapshot')
    settings = dict(seed=args.seed, weight=args.weight, microbatch=args.microbatch,
                    accumulation=args.accumulation, data_sha256=sha(args.data),
                    lr=1e-4, warmup_steps=200, weight_decay=1e-4, prompt=PROMPT,
                    qwen_revision=QWEN_REVISION, torch_version=str(torch.__version__),
                    input=data.metadata, source_sha256={
                        path.name: sha(path) for path in [
                            *(Path(__file__).parent / name for name in ('train.py', 'episodes.py', 'blackwell.py')),
                            Path(__file__).resolve().parents[1] / 'runner/runtime/salt_model.py',
                        ]})
    if args.verify and not data.metadata.get('smoke_limit'):
        raise ValueError('Use --verify on the small prepared smoke dataset')
    tokenizer = ResidualTokenizer().to(device)
    initial_hash = tensor_hash(tokenizer.state_dict())
    tokenizer.gain.requires_grad_(args.weight > 0)
    aligner = FrozenInstructionModel(args.qwen, PROMPT).to(device) if args.weight else None
    frozen_before = tensor_hash(aligner.lm.state_dict()) if aligner is not None and args.verify else None
    params = [p for p in tokenizer.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=settings['lr'], weight_decay=settings['weight_decay'])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / settings['warmup_steps']))
    # Keep the sampled episode stream independent from auxiliary LM construction.
    generator = torch.Generator(device='cpu').manual_seed(args.seed)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    latest = output / 'latest.pt'
    log = output / 'metrics.jsonl'
    start = 0
    if latest.exists():
        if not args.resume:
            raise FileExistsError(f'{latest} already exists. Use --resume')
        snapshot = torch.load(latest, map_location='cpu', weights_only=False)
        if snapshot['settings'] != settings or snapshot['initial_hash'] != initial_hash:
            raise RuntimeError('Resume settings or initialization differ')
        tokenizer.load_state_dict(snapshot['tokenizer'])
        opt.load_state_dict(snapshot['optimizer'])
        sch.load_state_dict(snapshot['scheduler'])
        generator.set_state(snapshot['sampler'])
        restore_rng(snapshot['rng'])
        start = snapshot['step']
        del snapshot
        if log.is_file():
            rows = []
            for line in log.read_text().splitlines():
                try:
                    if json.loads(line)['step'] <= start:
                        rows.append(line)
                except json.JSONDecodeError:
                    continue
            temporary = log.with_suffix('.partial')
            temporary.write_text(''.join(line + '\n' for line in rows))
            os.replace(temporary, log)
    elif args.resume:
        raise FileNotFoundError(latest)
    if start > args.steps:
        raise ValueError('Target is before saved step')
    step = start
    deadline = args.stop_at_epoch or float('inf')
    verification = None
    atomic_json(output / 'status.json', dict(state='running', step=step, initial_hash=initial_hash))
    for step in range(start + 1, args.steps + 1):
        begin = time.monotonic()
        opt.zero_grad(set_to_none=True)
        sums = np.zeros(3)
        digest = hashlib.sha256()
        for micro in range(args.accumulation):
            indices = torch.randint(len(data), (args.microbatch,), generator=generator).tolist()
            digest.update(np.asarray(data.ids[indices], dtype='<i8').tobytes())
            loss, components = objective(tokenizer, data.batch(indices, device), aligner, args.weight)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite tokenizer objective')
            if args.verify and aligner is not None and step == start + 1 and micro == 0:
                gradients = torch.autograd.grad(
                    components[2], (tokenizer.encoder[-1].weight, tokenizer.codebooks, tokenizer.gain),
                    retain_graph=True)
                verification = {name: float(grad.norm()) for name, grad in
                                zip(('encoder', 'codebooks', 'gain'), gradients, strict=True)}
                if any(not np.isfinite(value) or value <= 0 for value in verification.values()):
                    raise RuntimeError(f'Missing alignment gradient: {verification}')
            (loss / args.accumulation).backward()
            sums += [float(x.detach()) / args.accumulation for x in components]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError('Non-finite tokenizer gradient')
        lr = opt.param_groups[0]['lr']
        opt.step()
        sch.step()
        row = dict(step=step, lr=lr, samples_sha256=digest.hexdigest(),
                   reconstruction_l1=sums[0], vq_loss=sums[1], alignment_loss=sums[2],
                   seconds=time.monotonic() - begin, gradient_norm=float(norm))
        if args.verify:
            row['model_sha256'] = tensor_hash(tokenizer.state_dict())
        with log.open('a') as f:
            f.write(json.dumps(row) + '\n')
        if args.verify or step % 50 == 0:
            print(json.dumps(row), flush=True)
        halt = STOP or time.time() >= deadline
        if step % 500 == 0 or step == args.steps or halt:
            atomic_save(dict(step=step, tokenizer=tokenizer.state_dict(), optimizer=opt.state_dict(),
                             scheduler=sch.state_dict(), sampler=generator.get_state(), rng=capture_rng(),
                             initial_hash=initial_hash, settings=settings), latest)
        if halt:
            break
    if args.verify and aligner is not None:
        unchanged = tensor_hash(aligner.lm.state_dict()) == frozen_before
        if not unchanged or any(p.grad is not None for p in aligner.lm.parameters()):
            raise RuntimeError('Frozen Qwen was modified or acquired parameter gradients')
        atomic_json(output / f'gradient-check-{start:05d}.json',
                    dict(alignment_gradient_norms=verification, qwen_frozen=unchanged))
    status = dict(state='finished' if step == args.steps else 'paused', step=step,
                  initial_hash=initial_hash, final_hash=tensor_hash(tokenizer.state_dict()))
    if step == args.steps:
        export = output / 'export'
        (export / 'checkpoints').mkdir(parents=True, exist_ok=True)
        atomic_save(dict(backend='salt-rvq-v1', state=tokenizer.state_dict(), settings=settings,
                         step=step, tensor_sha256=status['final_hash']), export / 'checkpoints/model.pt')
        atomic_json(export / 'config.json', dict(backend='salt-rvq-v1', weight_sha256=sha(export/'checkpoints/model.pt')))
    atomic_json(output / 'status.json', status)
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--qwen', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weight', type=float, required=True, choices=(0.0, 0.1))
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--microbatch', type=int, default=4)
    parser.add_argument('--accumulation', type=int, default=32)
    parser.add_argument('--stop-at-epoch', type=float)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.steps, args.microbatch, args.accumulation) < 1:
        parser.error('Step and batch counts must be positive')
    for signum in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(signum, stop)
    run(args)
