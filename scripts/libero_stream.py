"""Deterministic, checkpointable LIBERO-90 RLDS input; single external image."""
from pathlib import Path
from bridge_stream import setup_runtime


def episode_dataset(data_root, parallel_reads=1, split='train[:95%]'):
    import tensorflow_datasets as tfds
    import dlimp as dl
    from prismatic.vla.datasets.rlds.oxe.transforms import libero_dataset_transform
    builder = tfds.builder_from_directory(str(Path(data_root)/'libero_90/1.0.0'))
    data = dl.DLataset.from_rlds(builder, split=split, shuffle=False, num_parallel_reads=parallel_reads)
    return data.traj_map(libero_dataset_transform,num_parallel_calls=1),builder


def training_dataset(config, stats):
    import tensorflow as tf
    from prismatic.vla.datasets.rlds.traj_transforms import chunk_act_obs
    data,_=episode_dataset(config['data_root'],split=config['train_split'])
    low=tf.constant(stats['action']['q01'],tf.float32)
    high=tf.constant(stats['action']['q99'],tf.float32)
    def prepare(ep):
        action=ep['action']
        norm=tf.clip_by_value(2*(action-low)/(high-low+1e-8)-1,-1,1)
        norm=tf.concat([norm[:,:6],action[:,-1:]],axis=1)
        length=tf.shape(action)[0]
        trajectory={
            'observation':{'image_primary':ep['observation']['image']},
            'task':{'language_instruction':ep['language_instruction']},
            'action':norm, 'dataset_name':tf.repeat('libero_90',length),
            'sample_id':tf.strings.join([tf.strings.as_string(ep['_traj_index']),tf.strings.as_string(ep['_frame_index'])],separator=':'),
            'absolute_action_mask':tf.tile(tf.constant([[False]*6+[True]]),[length,1])}
        return chunk_act_obs(trajectory,window_size=1,future_action_window_size=7)
    data=data.filter(lambda x:tf.reduce_any(x['language_instruction']!=''))
    data=data.traj_map(prepare,num_parallel_calls=1).flatten(num_parallel_calls=1)
    data=data.filter(lambda x:x['task']['language_instruction']!='')
    data=data.repeat().shuffle(config['shuffle_buffer'],seed=config['seed'],reshuffle_each_iteration=True)
    options=tf.data.Options();options.deterministic=True;options.autotune.enabled=False
    options.threading.private_threadpool_size=config['cpus']
    options.experimental_external_state_policy=tf.data.experimental.ExternalStatePolicy.FAIL
    options.experimental_optimization.inject_prefetch=False
    return data.with_options(options)
