# Bridge6400 shared-prefix tail learning-rate experiment

Independent experiment root:
`/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_tail_lr_abcd_15k`

Start with `bash scripts/start_tail_lr_experiment.sh`. Init refuses existing experiments; start refuses duplicate active jobs and uncertain submission states. Status reads local files only:
`python scripts/tail_lr_experiment.py status --root ROOT`

## Protocol

Original base VLM, same6400 manifest, frozen original Bridge train q01/q99 statistics and official Bridge RVQ8, full vision+projector+Qwen training BF16, batch128=micro32*accum4, gradient checkpointing off, seed7, shuffle4096, weight decay0, clip1. All four branch configs share one training fingerprint. Runtime branch selection is deliberately separated and recorded in run.json, metric records and checkpoint extra metadata; controlled fork retains full AdamW, scheduler epoch, RNG and TF iterator, then applies ONLY the branch-specific next-update LR. Source hashes protect all critical scripts.

Prefix: constant2e-5 through update10000. Prefix target15000 is retained for schedule consistency but worker stops at10000, archives complete snapshot permanently, then atomically creates independent A/B/C/D runs with hard links to immutable source files. Branch rolling histories contain only their own initial snapshot so cleanup cannot traverse into prefix. Latest checkpoints keep2; periodic save every500 updates.

A: constant2e-5.
B: constant1e-5 starting update10001.
C: cosine2e-5 at update10001 to1e-5 at update15000.
D: linear2e-5 at update10001 to1e-5 at update15000.

Retain and validate each branch at12000,13500,15000. Fixed validation uses first1024 original val trajectories, up to4 evenly spaced nonempty instruction frames each (previously3072frames), BF16 teacher-forced CE/action-token accuracy. All reports must match sample SHA256. Validation runs in separate scheduled GPU jobs, retaining checkpoints before scoring and leaving full save margin for training. Final summary compares all schedules; simulation is a later decision, NOT automatically launched.

## Resources and automation

595 billing, one PRO6000 Blackwell, CPU2, hostRAM32GiB, max4h/job, stop-before600seconds, BEGIN/END/FAIL mail to bcsu@umich.edu. One successor submitted after successful current job with afterok dependency; prefix, train milestones, validation and branches all run sequentially. Max512jobs, crash-safe uncertain submission guard, fail closed on child error, no scheduler polling loops (one job description per segment). Job names identify branch and kind; root/logs/JOBID.log stores all phases. Root chain.json records active action/job. Prefix/run.json and branch_A/B/C/D/run.json hold individual metadata. summary.json/summary.md are updated after each action.

Branches B/C/D check every training sample digest against completed A before each optimizer update; final summary independently rechecks all5000updates. Uncommitted metrics after interruption are archived and rolled back to checkpoint before resuming, avoiding duplicated steps. Existing run data/weights untouched.

Root PAUSE stops training at next safe update/save and prevents successor; if validation is active, it finishes then pauses. Remove PAUSE only after verifying no active job, then invoke start. A TIMEOUT may interrupt the supervisor before successor submission; after diagnosis, start resumes from last complete snapshot. Ten-minute margin reduces risk but does not guarantee completion during prolonged storage stalls.

## Verification

Unit tests: LR boundaries and monotonicity, fork hardlink survival and immutable training config, mismatch rejection, validation-before-training sequencing. CPU toy integration exercises actual dropout/Python/NumPy/PyTorch RNG, AdamW and TensorFlow iterator snapshots: prefix fork, A interrupted/resumed, B/C/D restored from same snapshot, identical sample digests; A compared against uninterrupted constant-rate run. Test report: outputs/tail-lr-toy-test.json.

## Storage

SI630 allocation last checked386.8GiB/10TiB and102813/1048576files. Each snapshot14.02GiB. Shared prefix files and archived milestone files use same-filesystem hardlinks, no dataset duplication. Budget300-400GiB additional including staging/retained snapshots.
