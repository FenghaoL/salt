# A40 training-time pilot

Current readiness is recorded in `outputs/readiness.json`:

- BridgeV2 TFDS 1.0.0: downloaded, 1,158 files verified by count and byte size.
- Base MiniVLA VLM: local Qwen2.5-0.5B + DINOv2/SigLIP weights available. This is
  the base VLM for action training, not an already Bridge-trained VLA policy.
- `vector_quantize_pytorch.ResidualVQ`: installed and previously checked on A40.
- Full VQ-Bet `vqvae.vqvae.VqVae`: installed from the official VQ-BeT repository.
- Stanford Bridge RVQ checkpoint: available in `checkpoints/tokenizer/bridge_vqvae`.
  Its exact source revision, implementation commit, and SHA256 hashes are in
  `checkpoints/tokenizer/bridge_vqvae/provenance.json`.
- SALT language-aligned tokenizer: not implemented/trained; the downloaded
  checkpoint is the paper's reconstruction-only baseline family.

Do not treat the ResidualVQ check as a VQ-VAE training/checkpoint check.

## Commands

```bash
cd /home/bcsu/cs595final/salt
source scripts/env.sh

# No GPU or model loading: report readiness.
python scripts/estimate_a40.py --stage preflight --output outputs/readiness.json

# Actual single-A40 pilot; finite 30-minute batch job. Default: Bridge RVQ MiniVLA.
sbatch --wait scripts/estimate_a40.sbatch

# Override planning/training settings. CLI arguments are forwarded by the batch script.
sbatch --wait scripts/estimate_a40.sbatch \
  --batch-size 2 --grad-accum 64 --steps 10 --warmup 3 \
  --epochs 1 5 10 --target-steps 15000

# Freeze vision encoders, train projector + LLM; a different timing configuration.
sbatch --wait scripts/estimate_a40.sbatch --train-stage vla-train
```

For each job, see `logs/a40-estimate-<jobid>.log` and
`outputs/a40-estimate-<jobid>.json`. An OOM or other error is saved as `FAIL`;
the script does not silently change batch size or switch training modes.

The VQ-Bet module is installed. Its separate tokenizer-pretraining pilot can be requested:

```bash
sbatch --wait scripts/estimate_a40.sbatch --stage vqvae \
  --batch-size 1024 --grad-accum 1 --epochs 1 200
```

The published Bridge tokenizer is now available. The default MiniVLA pilot uses it:

```bash
sbatch --wait scripts/estimate_a40.sbatch --tokenizer vq \
  --vq-dir checkpoints/tokenizer/bridge_vqvae --horizon 8
```

The run directory must contain `config.json` and `checkpoints/model.pt`.
Missing/incompatible artifacts remain blocked by preflight. SALT training is a
separate implementation task and must not be inferred from the RVQ readiness flags.

## What the measurements mean

The default pilot samples 64 real training episodes from shuffled TFDS shards,
uses upstream Bridge action relabeling, and estimates the number of effective
language-labelled action frames. TFDS reports **53,192 training episodes**, not
53,192 action frames. No full dataset scan is performed just for this pilot.
If an exact effective training sample count is available, supply `--train-samples`.

The default MiniVLA pilot trains **all model weights**, uses BF16 autocast with
FP32 master weights, LLM gradient checkpointing, AdamW at 2e-5, microbatch 2,
gradient accumulation 64 (effective batch 128), and the upstream Bridge RVQ action
tokenizer. It performs 3 warmup and 10 measured optimizer updates on freshly
streamed examples. Measured time includes Python image decoding/transforms,
tokenization, host-to-device transfers, forward/backward, gradient clipping, and
optimizer updates. Synchronization brackets each measured update. The short run
does not save trained weights or overwrite the base checkpoint.

The estimates use:

```text
updates_per_epoch = ceil(effective_train_samples / (microbatch * accumulation))
hours = updates * mean_measured_seconds_per_update / 3600
```

The report includes 1/10-epoch projections and a configurable optimizer-step
budget (default 15,000 updates, matching the SALT paper policy budget). The +15%
number is a **user planning allowance**, not measured overhead.
Sampling/step-time sensitivity is reported separately; it is not a formal
confidence interval. Sparse or clustered samples can bias the epoch estimate.

Pilot normalization uses sample q01/q99 and leaves the gripper unscaled. It is
not a replacement for full production normalization statistics. Data loading is
sequential Python batching on top of the TFDS reader, rather than the full
production RLDS shuffle/prefetch/augmentation pipeline. FSDP/DDP, validation,
checkpoint writes, and experiment logging are not measured. GPU contention,
storage load, final batch size, tokenizer choice, and training stage can change
the final runtime. The script predicts a chosen training budget, **not the time
to reach a target task success rate**.

The default uses a frozen, pretrained reconstruction-only VQ-VAE. It excludes
tokenizer pretraining and SALT language-alignment training, and must not be
reported as a complete SALT pipeline estimate. Use `--tokenizer bins` only for an
explicitly labelled non-VQ diagnostic.

## Historical non-VQ A40 pilot result

Job `65274681` completed with exit code `0:0` in 1 minute 40 seconds.
Report: `outputs/a40-estimate-65274681.json`.

- GPU: NVIDIA A40, PyTorch 2.2.0+cu121, SDPA attention.
- Full model: 1,252,496,448 trainable parameters; BF16 autocast, FP32 weights.
- Microbatch 2, accumulation 4, effective batch 8; 5 warmup + 30 measured updates.
- Mean optimizer-update time: 1.050 seconds; throughput: 7.62 samples/second.
- Peak PyTorch allocated GPU memory: 23.23 GiB.
- 64 sampled episodes extrapolate to 1,557,528 labelled training action frames.
  The rough sample-count sensitivity range is 1,363,798–1,751,258; this is not
  an exact sample count or a formal confidence interval.

| Budget | Extrapolated training time | With 15% planning allowance |
| --- | --- | --- |
| 1 epoch | 56.8 hours | 65.3 hours |
| 10 epochs | 567.9 hours | 653.1 hours |
| 100,000 optimizer updates | 29.2 hours | 33.5 hours |

The sampled count / step-time sensitivity gives roughly 49.6–64.1 hours per
epoch before the planning allowance. These numbers apply to this exact non-VQ,
single-GPU pilot configuration. Production input pipelines or a larger batch
can change throughput; rerun the pilot with the intended final configuration.

Validation performed: the real-data A40 forward/backward/AdamW pilot passed,
30 measured timings and effective-batch math were checked in the JSON report,
and the VQ-VAE mode was confirmed to fail preflight before loading a GPU/model
when the required module was absent. Shell/Python syntax checks passed.
That historical result used bins and effective batch 8; it is superseded by a
new RVQ pilot for the paper baseline. Do not reuse its update time for batch 128.

## Current Bridge RVQ pilot result

Job `65275335` completed successfully (`0:0`) on A40. Report:
`outputs/a40-estimate-65275335.json`. It used the published Stanford Bridge
RVQ checkpoint, all MiniVLA weights trainable, and global batch 128
(microbatch 2, accumulation 64). Three warmups and ten measured updates ran.

- Mean update: 14.688 seconds; throughput 8.71 chunks/second.
- Peak allocated GPU memory: 23.22 GiB.
- **15,000 policy updates: 61.2 hours; 70.4 hours with the 15% allowance.**
- True action chunk/code/reconstruction shapes and Qwen token round-trip passed.
- Tokenizer weights and codebook buffers were bitwise unchanged across policy updates.

This supersedes the bins pilot for the VQ-VAE baseline. Published checkpoint
provenance is recorded; exact identity with the SALT authors' unpublished
experiment revision is not claimed. SALT language-alignment training is still
outside this benchmark. The fixed 15k-update projection does not depend on the
sample-based epoch size estimate.
