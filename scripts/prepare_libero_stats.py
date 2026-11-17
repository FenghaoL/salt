"""Compute frozen action normalization from real training episodes; no image decoding."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from libero_stream import setup_runtime, episode_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-episodes', type=int, help='TEST ONLY: resulting statistics are marked test_subset')
    args = p.parse_args()
    if args.output.exists():
        raise RuntimeError('Refusing to overwrite frozen normalization: ' + str(args.output))
    setup_runtime(7, int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    data, builder = episode_dataset(args.data_root, parallel_reads=4)
    arrays, episodes, valid = [], 0, 0
    started = time.monotonic()
    for episode in data.as_numpy_iterator():
        arrays.append(episode['action'])
        valid += sum(bool(x.strip()) for x in episode['language_instruction'])
        episodes += 1
        if episodes % 1000 == 0:
            print('statistics:', episodes, '/', builder.info.splits['train'].num_examples,
                  'episodes, elapsed', round(time.monotonic()-started), flush=True)
        if args.max_episodes and episodes >= args.max_episodes:
            break
    action = np.concatenate(arrays)
    stats = {'scope': 'test_subset' if args.max_episodes else 'full_train',
             'data_root': str(args.data_root.resolve()), 'dataset_version': '1.0.0', 'dataset': 'libero_90', 'train_split': 'train[:95%]',
             'num_trajectories': episodes, 'num_transitions': len(action),
             'num_labelled_transitions': int(valid),
             'preprocessing': 'upstream libero_dataset_transform; train[:95%] only',
             'action': {k: v.tolist() for k,v in dict(mean=action.mean(0), std=action.std(0),
                 min=action.min(0), max=action.max(0), q01=np.quantile(action,.01,axis=0),
                 q99=np.quantile(action,.99,axis=0)).items()}}
    if not args.max_episodes and episodes != round(builder.info.splits['train'].num_examples*.95):
        raise RuntimeError('Incomplete statistics scan')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(stats, indent=2)+'\n')
    tmp.replace(args.output)
    print('STATS_PASS', episodes, len(action), args.output, flush=True)


if __name__ == '__main__':
    main()
