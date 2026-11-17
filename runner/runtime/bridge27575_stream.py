"""Deterministic, checkpointable Bridge RLDS input pipeline (single-process)."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ['SALT_OPENVLA_ROOT']) if os.environ.get('SALT_OPENVLA_ROOT') else None
sys.path.insert(0, os.environ['SALT_VQ_ROOT']) if os.environ.get('SALT_VQ_ROOT') else None


def setup_runtime(seed, cpus=4):
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    # Data root is always passed through the explicit run configuration.
    import tensorflow as tf
    import torch
    import random
    import numpy as np
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(cpus)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.random.set_seed(seed)
    tf.random.set_global_generator(tf.random.Generator.from_seed(seed))
    torch.set_num_threads(cpus)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def episode_dataset(data_root, parallel_reads=1, selection_path=None):
    import tensorflow_datasets as tfds
    import dlimp as dl
    from prismatic.vla.datasets.rlds.oxe.transforms import bridge_orig_dataset_transform
    builder = tfds.builder_from_directory(str(Path(data_root) / 'bridge_orig/1.0.0'))
    data = dl.DLataset.from_rlds(builder, split='train', shuffle=False, num_parallel_reads=parallel_reads)
    data = data.traj_map(bridge_orig_dataset_transform, num_parallel_calls=1)
    if selection_path is not None:
        import json
        import tensorflow as tf
        selection=json.loads(Path(selection_path).read_text())
        keep=[False]*selection['original_train_episodes']
        for index in selection['indices']:keep[index]=True
        keep=tf.constant(keep,tf.bool)
        data=data.filter(lambda ep:tf.gather(keep,ep['_traj_index'][0]))
    return data, builder


def training_dataset(config, stats):
    import tensorflow as tf
    from prismatic.vla.datasets.rlds.traj_transforms import chunk_act_obs
    data, _ = episode_dataset(config['data_root'],selection_path=config['selection'])
    low = tf.constant(stats['action']['q01'], tf.float32)
    high = tf.constant(stats['action']['q99'], tf.float32)
    def prepare(episode):
        action = episode['action']
        normalized = tf.clip_by_value(2 * (action - low) / (high - low + 1e-8) - 1, -1, 1)
        normalized = tf.concat([normalized[:, :6], action[:, -1:]], axis=1)
        length = tf.shape(action)[0]
        trajectory = {
            'observation': {'image_primary': episode['observation']['image_0']},
            'task': {'language_instruction': episode['language_instruction']},
            'action': normalized,
            'dataset_name': tf.repeat('bridge_orig', length),
            'sample_id': tf.strings.join([tf.strings.as_string(episode['_traj_index']),
                                         tf.strings.as_string(episode['_frame_index'])], separator=':'),
            'absolute_action_mask': tf.tile(tf.constant([[False]*6+[True]]), [length, 1]),
        }
        return chunk_act_obs(trajectory, window_size=1, future_action_window_size=7)
    data = data.filter(lambda x: tf.reduce_any(x['language_instruction'] != ''))
    data = data.traj_map(prepare, num_parallel_calls=1).flatten(num_parallel_calls=1)
    data = data.filter(lambda x: x['task']['language_instruction'] != '')
    data = data.repeat().shuffle(config['shuffle_buffer'], seed=config['seed'], reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.deterministic = True
    options.autotune.enabled = False
    options.threading.private_threadpool_size = config['cpus']
    options.experimental_external_state_policy = tf.data.experimental.ExternalStatePolicy.FAIL
    options.experimental_optimization.inject_prefetch = False
    return data.with_options(options)
