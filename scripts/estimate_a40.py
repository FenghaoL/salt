"""Short real-data training pilot; estimates wall time, never trains to convergence."""
import argparse
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets')
BASE = ROOT / 'checkpoints/minivla/prism-qwen25-extra-dinosiglip-224px-0_5b'


def readiness(args):
    version = args.data_root / 'bridge_orig/1.0.0'
    downloaded = ROOT / 'logs/bridgev2-download-result.json'
    download = json.loads(downloaded.read_text()) if downloaded.exists() else {}
    vq_module = importlib.util.find_spec('vqvae') is not None
    vq_weights = args.vq_dir / 'checkpoints/model.pt'
    checks = {
        'dataset_info_present': (version / 'dataset_info.json').is_file(),
        'download_report_pass': download.get('status') == 'PASS' and download.get('destination') == str(version),
        'base_vlm_config_present': (args.base_vlm / 'config.json').is_file(),
        'base_vlm_weights_present': (args.base_vlm / 'checkpoints/latest-checkpoint.pt').is_file(),
        'vqvae_module_installed': vq_module,
        'vq_config_present': (args.vq_dir / 'config.json').is_file(),
        'vq_weights_present': vq_weights.is_file(),
    }
    checks['minivla_bins_pilot_ready'] = all(checks[k] for k in (
        'dataset_info_present', 'download_report_pass', 'base_vlm_config_present', 'base_vlm_weights_present'))
    checks['vqvae_pretrain_pilot_ready'] = checks['dataset_info_present'] and checks['download_report_pass'] and vq_module
    checks['vq_minivla_pilot_ready'] = all(checks.values())
    checks['salt_aligned_tokenizer_ready'] = False  # Published Bridge RVQ is the reconstruction-only baseline.
    return checks


def projections(seconds, samples, args):
    effective_batch = args.batch_size * args.grad_accum
    epochs = []
    for epoch_count in args.epochs:
        updates = math.ceil(samples / effective_batch) * epoch_count
        hours = updates * seconds / 3600
        epochs.append({'epochs': epoch_count, 'optimizer_updates': updates,
                       'training_hours': hours, 'hours_with_overhead': hours * (1 + args.overhead_fraction)})
    return {'effective_batch_size': effective_batch, 'epoch_estimates': epochs,
            'specified_updates': args.target_steps,
            'specified_updates_hours': args.target_steps * seconds / 3600,
            'specified_updates_hours_with_overhead': args.target_steps * seconds / 3600 * (1 + args.overhead_fraction)}


def pilot(args, result):
    import numpy as np
    import torch
    import tensorflow as tf
    # TensorFlow reads RLDS on CPU; reserve the GPU for PyTorch.
    tf.config.set_visible_devices([], 'GPU')
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    tf.config.threading.set_intra_op_parallelism_threads(cpus)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    torch.set_num_threads(cpus)
    import tensorflow_datasets as tfds
    import dlimp as dl
    from PIL import Image
    from prismatic.vla.datasets.rlds.oxe.transforms import bridge_orig_dataset_transform

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required: run the pilot through Slurm, not on a login node')
    gpu = torch.cuda.get_device_name(0)
    if 'A40' not in gpu:
        raise RuntimeError('This estimate requires A40; allocated GPU is ' + gpu)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    result.update(gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda,
                  gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 1024**3)

    version = args.data_root / 'bridge_orig/1.0.0'
    builder = tfds.builder_from_directory(str(version))
    train_episodes = builder.info.splits['train'].num_examples
    def episodes():
        data = dl.DLataset.from_rlds(builder, split='train', shuffle=True, num_parallel_reads=4)
        # Same Bridge relabeling as upstream: discard first/last steps, use reached-state deltas.
        data = data.traj_map(bridge_orig_dataset_transform, num_parallel_calls=2)
        options = tf.data.Options()
        options.threading.private_threadpool_size = cpus
        return data.with_options(options).as_numpy_iterator()

    # Small pilot only. Never scan all 123 GiB merely to initialize normalization.
    started = time.perf_counter()
    counts, sampled_actions = [], []
    for _, episode in zip(range(args.sample_episodes), episodes()):
        valid = np.array([bool(text.strip()) for text in episode['language_instruction']])
        counts.append(int(valid.sum()))
        if valid.any():
            sampled_actions.append(episode['action'][valid])
    if len(counts) < 2 or not sampled_actions:
        raise RuntimeError('Not enough usable Bridge episodes in pilot sample')
    actions = np.concatenate(sampled_actions)
    low, high = np.quantile(actions, [0.01, 0.99], axis=0)
    samples = args.train_samples or int(round(train_episodes * statistics.mean(counts)))
    # A rough episode-length sensitivity band, not a statistical confidence interval.
    length_se = statistics.stdev(counts) / math.sqrt(len(counts))
    count_band = [max(1, int(train_episodes * (statistics.mean(counts) - 2 * length_se))),
                  int(train_episodes * (statistics.mean(counts) + 2 * length_se))]
    if args.train_samples:
        count_band = [samples, samples]
    result['data'] = {
        'train_episodes_exact': train_episodes, 'sampled_episodes': len(counts),
        'sampled_valid_transition_counts': counts, 'train_samples_used_for_projection': samples,
        'sample_count_source': 'user_supplied' if args.train_samples else 'episode_sample_extrapolation',
        'rough_sample_count_band_not_confidence_interval': count_band,
        'sample_setup_seconds': time.perf_counter() - started,
        'normalization': 'pilot-sample q01/q99; gripper left unscaled; NOT production statistics',
    }
    print('DATA:', json.dumps(result['data']), flush=True)

    def records():
        for episode in episodes():
            raw = episode['action']
            normalized = np.clip(2 * (raw - low) / (high - low + 1e-8) - 1, -1, 1).astype(np.float32)
            normalized[:, -1] = raw[:, -1]
            for i, text in enumerate(episode['language_instruction']):
                if not text.strip():
                    continue
                stop = min(i + args.horizon, len(raw))
                chunk = normalized[i:stop]
                if len(chunk) < args.horizon:
                    chunk = np.concatenate([chunk, np.repeat(chunk[-1:], args.horizon-len(chunk), axis=0)])
                yield episode['observation']['image_0'][i], text, chunk
    stream = iter(records())

    started = time.perf_counter()
    if args.stage == 'minivla':
        from prismatic.models import load
        from prismatic.vla.action_tokenizer import ActionTokenizer, VQActionTokenizer
        from prismatic.vla.datasets.datasets import RLDSBatchTransform
        from prismatic.util.data_utils import PaddedCollatorForActionPrediction
        # Inference construction initializes the architecture and then restores ALL local
        # checkpoint weights. freeze_backbones below explicitly re-enables training.
        # This avoids downloading redundant base-Qwen weights and default flash-attn selection.
        model = load(args.base_vlm).to('cuda')
        model.freeze_backbones(args.train_stage)
        model.train()
        model.llm_backbone.llm.config.use_cache = False
        model.llm_backbone.enable_gradient_checkpointing()
        tokenizer = model.llm_backbone.tokenizer
        if args.tokenizer == 'vq':
            action_tokenizer = VQActionTokenizer(tokenizer, vq_vae_path=str(args.vq_dir), device='cpu', use_extra=True)
            if action_tokenizer.required_future_horizon + 1 != args.horizon:
                raise ValueError('VQ checkpoint horizon differs from --horizon')
            for module in (action_tokenizer.vq_vae.encoder, action_tokenizer.vq_vae.decoder, action_tokenizer.vq_vae.vq_layer):
                module.eval().requires_grad_(False)
            vq_modules = [action_tokenizer.vq_vae.encoder, action_tokenizer.vq_vae.decoder, action_tokenizer.vq_vae.vq_layer]
            frozen_vq_state = [{k: v.detach().clone() for k, v in module.state_dict().items()} for module in vq_modules]
            _, _, probe_chunk = next(stream)
            with torch.no_grad():
                latent, codes = action_tokenizer.vq_vae.get_code(torch.from_numpy(probe_chunk[None]))
                reconstruction = action_tokenizer.vq_vae.get_action_from_latent(latent)
            expected_ids = (len(tokenizer) - 1 - codes[0].numpy()).tolist()
            encoded_ids = tokenizer(action_tokenizer(probe_chunk), add_special_tokens=False).input_ids
            if list(codes.shape) != [1, 7] or not ((codes >= 0) & (codes < 256)).all():
                raise RuntimeError('Bridge VQ did not return seven valid code IDs')
            if list(reconstruction.shape) != [1, 8, 7] or not torch.isfinite(reconstruction).all():
                raise RuntimeError('Bridge VQ action reconstruction shape/values invalid')
            if encoded_ids != expected_ids:
                raise RuntimeError('VQ code IDs did not round-trip through Qwen extra tokens')
            result['vq_verification'] = {
                'code_shape': list(codes.shape), 'reconstruction_shape': list(reconstruction.shape),
                'qwen_extra_token_roundtrip': True, 'all_parameters_frozen': True,
                'pilot_sample_reconstruction_mae_not_quality_benchmark': float((reconstruction - torch.from_numpy(probe_chunk[None])).abs().mean()),
                'provenance': json.loads((args.vq_dir / 'provenance.json').read_text()) if (args.vq_dir / 'provenance.json').exists() else None}
            print('VQ_CHECK:', json.dumps(result['vq_verification']), flush=True)
        else:
            action_tokenizer = ActionTokenizer(tokenizer, use_extra=True)
        transform = RLDSBatchTransform(action_tokenizer, tokenizer,
            model.vision_backbone.get_image_transform(), model.llm_backbone.prompt_builder_fn)
        collator = PaddedCollatorForActionPrediction(min(tokenizer.model_max_length, 2048), tokenizer.pad_token_id)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
        result.update(total_parameters=sum(p.numel() for p in model.parameters()),
                      trainable_parameters=sum(p.numel() for p in params),
                      attention=model.llm_backbone.llm.config._attn_implementation)

        def update():
            optimizer.zero_grad(set_to_none=True)
            last_loss = None
            for _ in range(args.grad_accum):
                batch = []
                for _ in range(args.batch_size):
                    encoded, text, chunk = next(stream)
                    image = np.asarray(Image.open(io.BytesIO(encoded)).convert('RGB').resize((224, 224)))
                    batch.append(transform({'dataset_name': b'bridge_orig', 'action': chunk,
                        'task': {'language_instruction': text},
                        'observation': {'image_primary': image[None]}}))
                batch = collator(batch)
                batch.pop('dataset_names', None)
                pixels = batch.pop('pixel_values')
                pixels = {k: v.cuda() for k, v in pixels.items()} if isinstance(pixels, dict) else pixels.cuda()
                batch = {k: v.cuda() for k, v in batch.items()}
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(**batch, pixel_values=pixels, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss')
                (loss / args.grad_accum).backward()
                last_loss = loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(norm):
                raise RuntimeError('Non-finite gradient norm')
            optimizer.step()
            return float(last_loss.item())
    else:
        from vqvae.vqvae import VqVae
        if args.grad_accum != 1:
            raise ValueError('VqVae.vqvae_update owns its optimizer: use --grad-accum 1')
        model = VqVae(input_dim_w=7, input_dim_h=args.horizon, n_latent_dims=512,
                      vqvae_n_embed=256, vqvae_groups=7, eval=False, device='cuda',
                      load_dir=None, encoder_loss_multiplier=1.0, act_scale=1.0)
        def update():
            actions = np.stack([next(stream)[2] for _ in range(args.batch_size)])
            output = model.vqvae_update(torch.from_numpy(actions).cuda())
            return float(output[0].detach().item())
    result['model_setup_seconds'] = time.perf_counter() - started

    timings, losses = [], []
    for i in range(args.warmup + args.steps):
        if i == args.warmup:
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        loss = update()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if i >= args.warmup:
            timings.append(elapsed)
            losses.append(loss)
        print('update {}/{}: {:.3f}s loss={:.5f} {}'.format(i+1, args.warmup+args.steps, elapsed, loss,
              'warmup' if i < args.warmup else 'measured'), flush=True)
    mean = statistics.mean(timings)
    result.update(status='PASS', seconds_per_optimizer_update=mean,
                  median_seconds_per_update=statistics.median(timings),
                  update_seconds=timings, losses=losses,
                  samples_per_second=args.batch_size * args.grad_accum / mean,
                  peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                  projections=projections(mean, samples, args))
    result['sensitivity'] = {
        'optimistic': projections(float(np.quantile(timings, .1)), count_band[0], args),
        'pessimistic': projections(float(np.quantile(timings, .9)), count_band[1], args),
        'meaning': 'sampling/step-time sensitivity only; not a confidence interval or convergence estimate',
    }
    if args.stage == 'minivla' and args.tokenizer == 'vq':
        unchanged = all(torch.equal(saved[k], v) for module, saved in zip(vq_modules, frozen_vq_state)
                        for k, v in module.state_dict().items())
        if not unchanged:
            raise RuntimeError('Frozen VQ state changed during VLA training')
        result['vq_verification']['unchanged_after_vla_updates'] = True
        print('FROZEN_TOKENIZER_UNCHANGED: PASS', flush=True)
    print('ESTIMATE:', json.dumps(result['projections'], indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['preflight', 'minivla', 'vqvae'], default='preflight')
    p.add_argument('--tokenizer', choices=['bins', 'vq'], default='vq')
    p.add_argument('--data-root', type=Path, default=DATA)
    p.add_argument('--base-vlm', type=Path, default=BASE)
    p.add_argument('--vq-dir', type=Path, default=ROOT / 'checkpoints/tokenizer/bridge_vqvae')
    p.add_argument('--train-stage', choices=['vla-full-train', 'vla-train'], default='vla-full-train')
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--grad-accum', type=int, default=None)
    p.add_argument('--steps', type=int, default=10, help='Measured optimizer updates')
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--sample-episodes', type=int, default=64)
    p.add_argument('--horizon', type=int, default=8)
    p.add_argument('--epochs', type=int, nargs='+', default=[1, 10])
    p.add_argument('--target-steps', type=int, default=15000)
    p.add_argument('--train-samples', type=int, help='Known effective train transition count; otherwise extrapolate sample')
    p.add_argument('--learning-rate', type=float, default=2e-5)
    p.add_argument('--overhead-fraction', type=float, default=.15, help='User planning allowance, NOT measured overhead')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--output', type=Path, default=ROOT / 'outputs/a40-estimate.json')
    args = p.parse_args()
    if args.batch_size is None:
        args.batch_size = 1024 if args.stage == 'vqvae' else 2
    if args.grad_accum is None:
        args.grad_accum = 1 if args.stage == 'vqvae' else 64
    if min(args.batch_size, args.grad_accum, args.steps, args.warmup, args.horizon, args.target_steps, *args.epochs) < 1 or args.sample_episodes < 2:
        p.error('Counts must be positive; sample-episodes must be at least 2')
    if args.train_samples is not None and args.train_samples < 1:
        p.error('train-samples must be positive')
    if args.overhead_fraction < 0:
        p.error('overhead-fraction must be nonnegative')
    os.environ.setdefault('PRISMATIC_DATA_ROOT', str(args.data_root))
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    sys.path.insert(0, str(ROOT / 'external/openvla-mini'))
    sys.path.insert(0, str(ROOT / 'external/vq_bet_official'))
    result = {'status': 'RUNNING', 'config': {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              'readiness': readiness(args), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'limitations': ['Pilot is not full training and does not estimate convergence.',
                  'Episode-sample extrapolation is approximate; TFDS split counts are trajectories, not action samples.',
                  'No FSDP/DDP, validation, checkpoint I/O, or external experiment logging is benchmarked.',
                  'Pilot uses sample normalization and sequential Python batching; production RLDS pipeline may differ.',
                  'The VQ checkpoint is a reconstruction-only baseline, not a SALT-aligned tokenizer.',
                  'VLA pilot excludes tokenizer pretraining; tokenizer weights stay frozen during VLA updates.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        print('READINESS:', json.dumps(result['readiness'], indent=2), flush=True)
        if args.stage == 'preflight':
            result['status'] = 'PREFLIGHT_ONLY'
        else:
            key = 'vqvae_pretrain_pilot_ready' if args.stage == 'vqvae' else (
                  'vq_minivla_pilot_ready' if args.tokenizer == 'vq' else 'minivla_bins_pilot_ready')
            if not result['readiness'][key]:
                raise RuntimeError('Required components missing: ' + key + '; see readiness report')
            pilot(args, result)
    except Exception:
        result.update(status='FAIL', error=traceback.format_exc())
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print('Report:', args.output, flush=True)


if __name__ == '__main__':
    main()
