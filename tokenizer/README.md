# Bridge27575 tokenizer experiments

The local tokenizer implementation compares reconstruction-only residual VQ
with a language-aligned objective and a frozen Qwen2.5 auxiliary model.
The architecture and objective follow the independent reference implementation
and [SALT paper](https://arxiv.org/html/2608.10484v1#S4). The 20,000-update
tokenizer schedule is a reproduction choice.

## Train both local tokenizers and policies

Use the existing [runner setup](../runner/USAGE.md) and a reference
`workflow.json` from a 27575 experiment on your cluster. Supply the local
Qwen2.5-0.5B snapshot directory for revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`.

```bash
python3 tokenizer/pipeline.py launch REFERENCE/workflow.json NEW_OUTPUT --qwen QWEN_SNAPSHOT
```

The pipeline extracts action and instruction data from the original selection,
then trains the two tokenizers from a shared initialization with seed 42
and global batch 128 trajectories. The language weights are 0 and 0.1.
After both finish, the pipeline checks the matching sample streams and
submits their MiniVLA jobs. Each policy starts from the same base VLM.

## Train with a frozen native VQ-BeT bundle

Supply a bundle containing `config.json`, `checkpoints/model.pt`,
`dataset_statistics.json`, and `SHA256SUMS`. Keep it outside tracked files.

```bash
python3 tokenizer/prepare_bundle.py TOKENIZER.zip EXTERNAL_TOKENIZER_DIR
```

Use the printed `vq_dir` and `statistics` values in your local machine
configuration. Check that the export was trained with the expected action
coordinate convention. The stats apply during policy training and validation
and are inverted during rollout. To train the Stanford control instead, point
these fields at the published Stanford Bridge tokenizer and the frozen
original full-train statistics.

```bash
bash run.sh experiment --machine runner/configs/machine.local.json \
  --config runner/configs/bridge27575_cosine_seed42_strict.json --dry-run
```

Remove `--dry-run` to submit. This config trains 15,000 updates with
seed 42 and a cosine tail from 10,000 to 15,000. It evaluates four
WidowX tasks, with 24 episodes per task and episode seeds 1000–1023.

Keep the runner checkout used to initialize a run when resuming it. Runtime
source hashes are checked against each run's recorded configuration.

See [results](../results/seed42-tokenizer-comparison.json) for completed
policy evaluations. The external tokenizer weights and manifests are not
distributed with this branch.
