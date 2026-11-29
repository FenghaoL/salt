"""Start a new deterministic MiniVLA run using a frozen local RVQ export."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runner'))
from cli import TASKS, environment, initialize, load, preflight, submit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference_workflow', type=Path)
    p.add_argument('tokenizer_export', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--pilot', action='store_true', help='Four policy updates and one simulated episode')
    p.add_argument('--check', action='store_true', help='Validate inputs without submitting')
    args = p.parse_args()
    w = load(args.reference_workflow)
    machine, experiment = w['machine'], w['experiment']
    experiment['training'].update(seed=42, strict_determinism=True)
    experiment['evaluation']['group_tasks'] = True
    export = args.tokenizer_export.resolve()
    weights = export / 'checkpoints/model.pt'
    if load(export / 'config.json').get('backend') != 'salt-rvq-v1':
        raise ValueError('Expected a locally trained SALT/RQ-VAE export')
    code = (
        "import sys,torch; x=torch.load(sys.argv[1],map_location='cpu',weights_only=True);"
        " assert x['backend']=='salt-rvq-v1'; settings=x['settings'];"
        " assert settings['input']['selection_sha256']==sys.argv[2];"
        " assert sys.argv[3]=='pilot' or (not settings['input']['smoke_limit']"
        " and settings['microbatch']*settings['accumulation']==128 and x['step']==20000),"
        " 'Formal policy training requires a full 20000-step, batch-128 tokenizer export'"
    )
    subprocess.run([machine['paths']['eval_python'], '-c', code, str(weights),
                    experiment['training']['selection_sha256'], 'pilot' if args.pilot else 'formal'],
                   env=environment(machine, machine['slurm']['eval_cpus']), check=True, timeout=60)
    machine['paths']['vq_dir'] = str(export)
    experiment['name'] = 'bridge27575_local_rvq_pilot' if args.pilot else 'bridge27575_local_rvq'
    if args.pilot:
        experiment['training'].update(steps=4, decay_start=2, global_batch=2, microbatch=1, checkpoint_every=2)
        experiment['validation']['enabled'] = False
        experiment['evaluation'].update(tasks=TASKS[:1], episodes_per_task=1, video_episodes=1)
        experiment['smoke_segment_updates'] = 2
    versions = preflight(machine, experiment)
    print('PREFLIGHT', versions, flush=True)
    if not args.check:
        output = args.output.resolve()
        initialize(machine, experiment, output, versions)
        submit(output)


if __name__ == '__main__':
    main()
