# Bridge27575 constant-prefix/cosine-tail experiment

Run root: /scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge27575_cosine_tail_15k
Start: bash scripts/start_27575_cosine_experiment.sh
Status: python scripts/train_27575_cosine_experiment.py status --root RUN_ROOT

From original base VLM, no prior trained policy. Dataset27575 selection uses existing verified original Bridge train manifest (SHA0695e5f2346b70597eefa141cb36e7719132d1a423bdf8ed3a6752eba60a2d62), not6400. Original frozen full-train normalization and official frozen Bridge RVQ h8 unchanged. All vision/projector/Qwen parameters trained BF16, micro32*accum4=global128, gradient checkpointing off, seed7, shuffle4096, weight decay0, clip1, torch2.7.1+cu128. These match the latest6400 optimization setting; previous27575 baseline used micro8*accum16 with gradient checkpointing on and4CPU, so comparison with it is not strictly learning-rate-only.

Steps1..10000 constant2e-5. Full checkpoint permanently retained at10000. One controlled C tail fork, complete AdamW/scheduler epoch/RNG/TF iterator restored; runtime changes only next-update LR. Update10001 uses2e-5, update15000 uses1e-5 with cosine interpolation across last5000updates. No warmup. No four-branch sweep. Periodic save500, keep2 plus permanent milestones12000/13500/15000. Prefix permanent10000 is shared by hard links, no duplicated datasets.

595 account, PRO6000, 2CPU, hostRAM32GiB, max4h segments, save margin600seconds. Notifications BEGIN/END/FAIL to bcsu@umich.edu. Automatic finite serial continuation and separate fixed validation jobs. Same3072-frame validation sampling as6400 experiments, sample SHA checked between stages. Training complete only after15000 and all validation reports; then auto-submit one four-task serialized V100 SimplerEnv WidowX array: each24episodes (96total), seeds1000..1023, seed7, max150, openloop8, CPUfp32 policy, V100render. First5videos/task and all actions saved. Reuses already tested eval_tail_lr_widowx wrapper and summaries.

Simulation journal: RUN_ROOT/widowx-submission.json, pinned model manifest: RUN_ROOT/widowx-manifest.json.
Simulation output: /scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge27575-cosine-tail-15k-24-openloop8-h150-v2
Training logs: RUN_ROOT/logs/JOBID.log. Simulation logs: /home/bcsu/cs595final/salt/logs/tail-lr-widowx-ARRAYID_TASK.log

No scheduler polling loops; one description query per segment; source hashes freeze scripts. Duplicate/uncertain submissions fail closed. All state is independent of earlier6400 and27575 runs. No cross-branch data-order audit is claimed because this experiment has only one tail. Sample digests are recorded; completeness of5000tail updates is checked. Test outputs/bridge27575-cosine-toy-test.json verifies actual full-state restore versus uninterrupted cosine trajectory, identical sample order, LR endpoints; mocked Slurm verifies eval afterok dependency and submission idempotence.

## Updated: continuous training, no intermediate validation stops

User explicitly removed all10000/12000/13500 stage stops. New experiments initialize branch_C directly from base atstep0; curve remains constant2e-5 through10000, then cosine to1e-5 at15000. No prefix fork, no mid-training milestone validation or dedicated retained10000/12000/13500 snapshots. Worker target is always15000, normal500-step rolling checkpoint and walltime-safe600s save remain. Only final15000 is archived/validated, followed automatically by96-rollout WidowX simulation. This update supersedes staged workflow descriptions above. Tests test_27575_continuous_plan.py verify no intermediate stop and curve boundary; earlier actual CPU uninterrupted-C integration already verified the same worker path and zero loss difference against resumed training.

## Latest user update: hold at10000

hold_step=10000 now overrides continuous plan: train to10000, permanently archive full checkpoint under branch_C/milestones/step-00010000, set chain.state=paused/reason=user_hold, and submit no successor/validation/simulation. Learning-rate horizon remains15000, constant2e-5 for first10000; future continuation needs explicit review and hold_step=0. No12000/13500 pauses. Original pending job66179315 was canceled before training and replaced after source/config hash refresh (no checkpoint migration).
