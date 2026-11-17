# RTX PRO 6000 Blackwell training speed benchmark

Production LIBERO training remains paused at step24. This separate benchmark never writes to that run.

Environment: `/home/bcsu/.venvs/salt-blackwell`, venv inheriting salt's non-PyTorch packages, with local torch2.7.1+cu128, torchvision0.22.1+cu128 and numpy1.26.4. Original salt environment unchanged. Old flash-attn2.5.5 binary is disabled for this benchmark; PyTorch/Transformers native attention path is used. Actual full forward/backward compatibility is verified only after GPU allocation.

Job resources: `cse595f26_class`, `gpu-rtx6000`, `gpu:rtx_pro_6000_blackwell:1`,4CPU,64GB RAM,20min.

Single-image LIBERO-90, official frozen LIBERO RVQ, full VLM training, global batch256. Fresh base VLM for timing only. Two configurations: microbatch2/accum128 and microbatch8/accum32; each6 updates, first2 warmup, last4 measured. Compare both to A40 microbatch2 baseline25.87s/update; differences include hardware and required PyTorch stack.

Submit:

```bash
sbatch scripts/benchmark_blackwell.sbatch
```

Read queue estimate once (do not poll scheduler in a loop or use watch):

```bash
squeue --start -j JOB_ID
```

Logs: `logs/blackwell-speed-JOB_ID.log`; results: `outputs/blackwell-benchmark-JOB_ID/summary.json` with seconds/update, memory and relative speed. Startup/model loading excluded from measured update time.
