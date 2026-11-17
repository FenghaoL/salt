"""Finite, resumable offline validation on Bridge TFDS val (6,872 trajectories)."""
import argparse
from contextlib import nullcontext
import faulthandler
import io
import json
import os
from pathlib import Path
import signal
import time

from bridge_stream import setup_runtime
from eval_minivla_simpler import DEFAULT_RUN, Policy
from resume_state import atomic_json, exclusive_lock, file_sha

STOP = False


def stop(_signum, _frame):
    global STOP
    STOP = True


signal.signal(signal.SIGUSR1,stop)
signal.signal(signal.SIGTERM,stop)


def validation_episodes(config, stats, cpus):
    import tensorflow as tf
    import tensorflow_datasets as tfds
    import dlimp as dl
    from prismatic.vla.datasets.rlds.oxe.transforms import bridge_orig_dataset_transform
    from prismatic.vla.datasets.rlds.traj_transforms import chunk_act_obs
    builder = tfds.builder_from_directory(str(Path(config['data_root'])/'bridge_orig/1.0.0'))
    count = builder.info.splits['val'].num_examples
    if count!=6872:
        raise RuntimeError(f'Expected the original val split with 6872 trajectories, found {count}')
    data = dl.DLataset.from_rlds(builder,split='val',shuffle=False,num_parallel_reads=1)
    data = data.traj_map(bridge_orig_dataset_transform,num_parallel_calls=1)
    low = tf.constant(stats['action']['q01'],tf.float32)
    high = tf.constant(stats['action']['q99'],tf.float32)
    def prepare(episode):
        action = episode['action']
        normalized = tf.clip_by_value(2*(action-low)/(high-low+1e-8)-1,-1,1)
        normalized = tf.concat([normalized[:,:6],action[:,-1:]],axis=1)
        length = tf.shape(action)[0]
        trajectory = {'observation':{'image_primary':episode['observation']['image_0']},
                      'task':{'language_instruction':episode['language_instruction']},
                      'action':normalized, 'dataset_name':tf.repeat('bridge_orig',length),
                      'absolute_action_mask':tf.tile(tf.constant([[False]*6+[True]]),[length,1])}
        return chunk_act_obs(trajectory,window_size=1,future_action_window_size=7)
    data = data.traj_map(prepare,num_parallel_calls=1)
    options = tf.data.Options()
    options.deterministic = True
    options.autotune.enabled = False
    options.threading.private_threadpool_size = cpus
    options.experimental_optimization.inject_prefetch = False
    return data.with_options(options), count


def score_batch(policy, batch):
    import torch
    batch.pop('dataset_names',None)
    pixels = batch.pop('pixel_values')
    pixels = {k:v.to(policy.device) for k,v in pixels.items()} if isinstance(pixels,dict) else pixels.to(policy.device)
    batch = {k:v.to(policy.device) for k,v in batch.items()}
    context = torch.autocast('cuda',dtype=policy.dtype) if policy.dtype else nullcontext()
    with torch.inference_mode(), context:
        out = policy.model(**batch,pixel_values=pixels,use_cache=False,return_dict=True)
        if not torch.isfinite(out.loss):
            raise RuntimeError('Non-finite validation loss')
        labels = batch['labels']
        # The VLM inserts vision tokens immediately after the first text token.
        visual_count = out.logits.shape[1]-labels.shape[1]
        if visual_count<0:
            raise RuntimeError('Unexpected model output sequence length')
        fused = torch.cat([labels[:,:1],labels.new_full((len(labels),visual_count),-100),labels[:,1:]],dim=1)
        targets = fused[:,1:]
        action_mask = (targets>=policy.action_tokenizer.tokenizer_len-policy.action_tokenizer.n_bins) & \
                      (targets<policy.action_tokenizer.tokenizer_len)
        total = int((targets!=-100).sum().item())
        action_total = int(action_mask.sum().item())
        if action_total!=len(labels)*policy.groups:
            raise RuntimeError('Expected exactly seven labelled action tokens per frame')
        predicted = out.logits[:,:-1].argmax(-1)
        correct = int(((predicted==targets)&action_mask).sum().item())
        exact = int(((predicted==targets)|~action_mask).all(dim=1).sum().item())
        return {'supervised_tokens':total, 'nll_sum':float(out.loss)*total,
                'action_tokens':action_total, 'correct_action_tokens':correct,
                'exact_code_chunks':exact}


def run(args):
    print('VAL_IMPORT_FRAMEWORKS',flush=True)
    import torch
    import numpy as np
    import tensorflow as tf
    from PIL import Image
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK','4'))
    print('VAL_SETUP_RUNTIME',flush=True)
    setup_runtime(7,cpus)
    print('VAL_RUNTIME_READY',flush=True)
    if args.device=='cuda:0' and not torch.cuda.is_available():
        raise RuntimeError('Submit the validation batch job; do not run model validation on the login node')
    run_dir, output = args.run_dir.resolve(), args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    config = json.loads((run_dir/'run.json').read_text())['training']
    stats = json.loads(Path(config['statistics']).read_text())
    print('VAL_BUILD_INPUT',flush=True)
    data, count = validation_episodes(config,stats,cpus)
    print('VAL_INPUT_READY',count,flush=True)
    target = min(args.max_episodes,count) if args.max_episodes else count
    print('VAL_LOAD_POLICY',flush=True)
    # CPU diagnostics can use mmap like the simulation evaluator; A40 validation
    # retains the standard loader exercised by training resumes.
    policy = Policy(run_dir,args.dtype,args.device,mmap=args.device=='cpu')
    policy.model.llm_backbone.llm.config.use_cache = False
    from prismatic.vla.datasets.datasets import RLDSBatchTransform
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    tokenizer = policy.model.llm_backbone.tokenizer
    transform = RLDSBatchTransform(policy.action_tokenizer,tokenizer,
        policy.model.vision_backbone.get_image_transform(),policy.model.llm_backbone.prompt_builder_fn)
    collate = PaddedCollatorForActionPrediction(min(tokenizer.model_max_length,2048),tokenizer.pad_token_id)
    protocol = {'checkpoint':policy.checkpoint,'global_step':policy.step,'split':'val',
                'dataset_trajectories':count,'target_trajectories':target,'batch_size':args.batch_size,
                'dtype':args.dtype,'device':args.device,'vq_reconstruction':args.vq_reconstruction,
                'normalization':'frozen train statistics; never fitted on val',
                'statistics_sha256':config['statistics_sha256'],
                'source_sha256':{name:file_sha(Path(__file__).parent/name) for name in
                                 ['validate_bridge_val.py','eval_minivla_simpler.py']},
                'metrics':'teacher-forced supervised-token CE, action-token accuracy, complete seven-code exact match; optional VQ L1',
                'empty_instruction':'scan trajectory; exclude empty instruction frames from supervised metrics'}
    protocol_path = output/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise RuntimeError('Validation protocol changed; choose a new output directory')
    atomic_json(protocol_path,protocol)
    progress_path = output/'progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {
        'completed_trajectories':0,'frames':0,'unlabelled_frames':0,'empty_trajectories':0,
        'supervised_tokens':0,'nll_sum':0.0,'action_tokens':0,'correct_action_tokens':0,
        'vq_l1_sum':0.0,'vq_action_values':0,'exact_code_chunks':0}
    for episode in data.skip(progress['completed_trajectories']).take(target-progress['completed_trajectories']).as_numpy_iterator():
        if STOP:
            break
        local = {'frames':0,'unlabelled_frames':0,'empty_trajectories':0,
                 'supervised_tokens':0,'nll_sum':0.0,'action_tokens':0,'correct_action_tokens':0,
                 'vq_l1_sum':0.0,'vq_action_values':0,'exact_code_chunks':0}
        samples = []
        length = len(episode['action'])
        def flush():
            if samples:
                scores = score_batch(policy,collate(samples))
                for key,value in scores.items():
                    local[key] += value
                samples.clear()
        for index in range(length):
            record = tf.nest.map_structure(lambda x:x[index],episode)
            if record['task']['language_instruction']==b'':
                local['unlabelled_frames'] += 1
                continue
            if args.vq_reconstruction and index+8<=length:
                # Only score full real chunks; exclude synthetic future padding.
                target_actions=torch.tensor(record['action'],dtype=torch.float32)
                vq=policy.action_tokenizer.vq_vae
                with torch.inference_mode():
                    _,codes=vq.get_code(target_actions[None])
                    reconstructed=vq.get_action_from_latent(vq.draw_code_forward(codes))[0]
                local['vq_l1_sum']+=float((reconstructed-target_actions).abs().sum())
                local['vq_action_values']+=target_actions.numel()
            image = Image.open(io.BytesIO(record['observation']['image_primary'][0])).convert('RGB')
            record['observation']['image_primary'] = np.asarray(image.resize((224,224)))[None]
            samples.append(transform(record))
            local['frames'] += 1
            if len(samples)==args.batch_size:
                flush()
        flush()
        local['empty_trajectories'] = int(local['frames']==0)
        for key,value in local.items():
            progress[key] += value
        progress['completed_trajectories'] += 1
        progress['state'] = 'finished' if progress['completed_trajectories']==target else 'running'
        # Model is read-only: only aggregate metrics / next episode index need saving.
        atomic_json(progress_path,progress)
        if progress['completed_trajectories']%100==0 or progress['completed_trajectories']==target:
            print('VALIDATION_PROGRESS',json.dumps(progress),flush=True)
    complete = progress['completed_trajectories']==target
    progress['state'] = 'finished' if complete else 'paused'
    atomic_json(progress_path,progress)
    result = {**protocol,**progress,'scope':'full_val' if target==count else 'test_subset',
              'complete':complete,
              'supervised_token_cross_entropy':progress['nll_sum']/progress['supervised_tokens'] if progress['supervised_tokens'] else None,
              'teacher_forced_action_token_accuracy':progress['correct_action_tokens']/progress['action_tokens'] if progress['action_tokens'] else None,
              'teacher_forced_seven_code_exact_match':progress['exact_code_chunks']/progress['frames'] if progress['frames'] else None,
              'vq_reconstruction_l1_normalized_full_chunks':progress['vq_l1_sum']/progress['vq_action_values'] if progress['vq_action_values'] else None}
    atomic_json(output/'summary.json',result)
    print('VALIDATION_RESULT',json.dumps(result),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--dtype',choices=['bf16','fp16','fp32'],default='bf16')
    parser.add_argument('--device',choices=['cuda:0','cpu'],default='cuda:0')
    parser.add_argument('--vq-reconstruction',action='store_true',help='Also measure normalized L1 on real full action chunks')
    parser.add_argument('--max-episodes',type=int,help='Short validation test only; omit to scan all 6872')
    parser.add_argument('--debug-startup',action='store_true',help='Dump a one-time startup stack after 90 seconds')
    args = parser.parse_args()
    if args.batch_size<1 or (args.max_episodes is not None and args.max_episodes<1):
        parser.error('Counts must be positive')
    if args.device=='cpu' and args.dtype!='fp32':
        parser.error('CPU validation requires --dtype fp32')
    if args.debug_startup:
        faulthandler.dump_traceback_later(90,repeat=False)
    try:
        with exclusive_lock(args.output/'validation.lock'):
            run(args)
    finally:
        faulthandler.cancel_dump_traceback_later()
