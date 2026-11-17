# Bridge6400 learning-rate screening

Independent run from original base VLM, same data, seed7, batch128=micro32*accum4, full BF16 training, frozen official Bridge RVQ, shuffle4096, no LLM gradient checkpointing, PRO6000, 2CPU/64G, 4h segments and 120s save margin, email BEGIN/END/FAIL.

Peak LR1e-4; linear warmup first300 updates (first update uses1e-4/300); cosine decay to2e-6 at update15000. target_steps=15000 determines the schedule; automation.screening_step=3000 stops and saves at global update3000, even across time-limit continuation. The supervisor runs fixed validation after this pause, then stops automatic continuation. Validation uses deterministic first1024 original val trajectories, at most4 evenly spaced nonempty instruction frames per trajectory; frozen training normalization, BF16 teacher-forced CE. Sample IDs SHA256 recorded. A separate process evaluates the existing constant-LR model at15000 on the same samples; results written only into new run. This is a screening subset, not full val or rollout success. Validation failure retains the already-saved training checkpoint.

Run: /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_lr5_cosine_15k_screen3k

After reviewing screening results, resume to15000 by changing only automation.screening_step to0 in run.json and invoking train_bridge6400_lr5_chain.py resume. Do not alter training config, target_steps or hashed source files; fingerprints enforce exact continuation. Checkpoints every100, keep2, full optimizer/RNG/data iterator state.

Validation results: screen-validation.json and baseline-validation.json. Compare sample_sha256 before comparing metrics. lr in metrics is the rate actually used for that update; next_lr is the next update's rate.

Checks: schedule endpoints/monotonic decay and restored optimizer/scheduler test; CPU toy stopped exactly at3, resumed from3 to6 with continuous LR and unique steps.

## Approved continuation after 3000-step screening

Continue to6000, archive complete checkpoint using same-filesystem hard links under milestones/step-00006000, validate on same fixed samples, then automatically submit next segment to10000. At10000 archive and validate, then pause for review. Validation reports use unique validation-step-XXXXXXXX.json names; existing screening/baseline results retained. Training fingerprint/source hashes remain unchanged. Change only slurm.memory from64G to32G; retain2 CPU and program threads to preserve training/data behavior. 32G allows margin over first segment's15GiB peak, but first full-state resume still needs observation. Memory quota is host RAM, separate from GPU VRAM.


后续新实验的保存余量已调整为600秒（10分钟），替代此前120秒。新run初始化默认值和start_bridge6400.sh显式参数均已同步；已有run需单独修改slurm.stop_before，不能仅依赖脚本默认值。Slurm信号与本地截止时间均由此值生成。
