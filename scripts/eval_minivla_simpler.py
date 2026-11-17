"""Evaluate this project's complete MiniVLA snapshots in prepackaged WidowX tasks."""
import argparse
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import re
import time

from bridge_stream import setup_runtime
from resume_state import atomic_json, exclusive_lock, file_sha, fingerprint

TASKS = ['widowx_spoon_on_towel', 'widowx_carrot_on_plate', 'widowx_stack_cube',
         'widowx_put_eggplant_in_basket']
DEFAULT_RUN = Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge_vq_minivla')


def make_environment(make_fn, task, renderer_kwargs, max_steps):
    """Override Gym's registered 60/120-step limits with the declared horizon."""
    env = make_fn(task,renderer_kwargs=renderer_kwargs,max_episode_steps=max_steps)
    effective = env.spec.max_episode_steps
    if effective!=max_steps:
        env.close()
        raise RuntimeError(f'Environment horizon {effective} differs from requested {max_steps}')
    print('EVAL_ENV_HORIZON',task,effective,flush=True)
    return env


def tcp_pose(obs):
    if isinstance(obs,dict):
        pose=obs.get('extra',{}).get('tcp_pose')
        if pose is not None:
            return pose.tolist()
    return None


def decode_action_chunk(action_tokenizer, token_ids, low, high):
    """Decode all eight actions; the upstream helper returns only the first."""
    import numpy as np
    import torch
    from transforms3d.euler import euler2axangle
    vq = action_tokenizer.vq_vae
    codes = action_tokenizer.tokenizer_len-1-np.asarray(token_ids,dtype=np.int64)
    invalid = int(((codes<0)|(codes>=action_tokenizer.n_bins)).sum())
    indices = torch.from_numpy(np.clip(codes,0,action_tokenizer.n_bins-1)).reshape(1,vq.vqvae_groups)
    with torch.inference_mode():
        decoded = vq.get_action_from_latent(vq.draw_code_forward(indices.to(action_tokenizer.device)))
    actions = decoded[0].detach().cpu().numpy().astype(np.float64).copy()
    if actions.shape!=(8,7) or not np.isfinite(actions).all():
        raise RuntimeError('Expected a finite 8 x 7 action chunk')
    actions[:,:6] = .5*(actions[:,:6]+1)*(high[:6]-low[:6])+low[:6]
    for action in actions:
        axis, angle = euler2axangle(*action[3:6])
        action[3:6] = axis*angle
    actions[:,6] = np.sign(2*actions[:,6]-1)
    return actions, invalid


def rollout(env, policy, obs, image_fn, max_steps, capture_frame=None):
    """Replan only after executing a whole chunk, unless the episode ends."""
    actions, frames = [], []
    steps = planning_calls = invalid = 0
    success = False
    while steps < max_steps:
        chunk, tokens, bad = policy.predict(image_fn(env,obs),env.unwrapped.get_language_instruction())
        if len(chunk)!=8:
            raise RuntimeError('Open-loop evaluation requires eight actions per plan')
        planning_calls += 1
        invalid += bad
        for chunk_step, action in enumerate(chunk):
            if steps>=max_steps:
                break
            if capture_frame:
                frames.append(capture_frame(image_fn(env,obs)))
            pose_before = tcp_pose(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            actions.append({'step':steps, 'plan':planning_calls, 'chunk_step':chunk_step,
                            'tokens':tokens, 'action':action.tolist(),
                            'tcp_pose_before':pose_before,'tcp_pose_after':tcp_pose(obs)})
            success = bool(info.get('success',False))
            if success or terminated or truncated:
                reason = 'success' if success else 'terminated' if terminated else 'truncated'
                return success, steps, planning_calls, invalid, actions, frames, reason
    return success, steps, planning_calls, invalid, actions, frames, 'max_steps'


class Policy:
    def __init__(self, run_dir, dtype, device, mmap=True):
        import numpy as np
        import torch
        from prismatic.models import load
        from prismatic.vla.action_tokenizer import VQActionTokenizer
        run_dir = run_dir.resolve()
        config = json.loads((run_dir/'run.json').read_text())['training']
        latest = json.loads((run_dir/'latest.json').read_text())
        name = latest['current']
        if not re.fullmatch(r'step-\d{8}-[0-9a-f]{8}', name):
            raise RuntimeError('Invalid checkpoint name')
        directory = run_dir/'checkpoints'/name
        manifest = json.loads((directory/'manifest.json').read_text())
        if manifest['fingerprint'] != fingerprint(config):
            raise RuntimeError('Checkpoint/run configuration mismatch')
        weights = directory/'training.pt'
        if weights.stat().st_size != manifest['files']['training.pt']:
            raise RuntimeError('Incomplete checkpoint')
        if file_sha(config['statistics']) != config['statistics_sha256']:
            raise RuntimeError('Normalization statistics changed')
        # mmap avoids reading/allocating the unused ~10 GB AdamW state for inference.
        print('EVAL_READ_CHECKPOINT',str(weights),'mmap',mmap,flush=True)
        state = torch.load(str(weights), map_location='cpu', mmap=mmap, weights_only=False)
        print('EVAL_CHECKPOINT_READ',flush=True)
        if state['fingerprint'] != fingerprint(config) or state['schema'] != 1:
            raise RuntimeError('Invalid checkpoint payload')
        self.model = load(Path(config['base_vlm']))
        self.model.load_state_dict(state['model'], strict=True)
        self.action_tokenizer = VQActionTokenizer(self.model.llm_backbone.tokenizer,
                vq_vae_path=config['vq_dir'], device='cpu', use_extra=True)
        vq = self.action_tokenizer.vq_vae
        vq.load_state_dict(state['vq'])
        for module in (vq.encoder, vq.decoder, vq.vq_layer):
            module.eval().requires_grad_(False)
        self.step = state['global_step']
        self.checkpoint = str(directory)
        del state
        gc.collect()
        self.device = torch.device(device)
        self.model.eval().requires_grad_(False).to(self.device)
        self.model.vision_backbone_requires_grad = False
        self.model.llm_backbone.llm.config.use_cache = True
        self.dtype = {'fp32':None, 'fp16':torch.float16, 'bf16':torch.bfloat16}[dtype]
        if dtype=='bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 requires a newer GPU; use fp16/fp32 on V100')
        self.stats = json.loads(Path(config['statistics']).read_text())['action']
        self.low, self.high = np.array(self.stats['q01']), np.array(self.stats['q99'])
        self.groups = vq.vqvae_groups
        print('EVAL_LOADED', self.checkpoint, 'step', self.step, 'policy_device',str(self.device),
              'dtype', dtype, flush=True)

    def inputs(self, image, instruction):
        import torch
        from PIL import Image
        if self.device.type=='cuda':
            torch.cuda.set_device(0)
        model = self.model
        tokenizer = model.llm_backbone.tokenizer
        # Use exactly the human prompt and PIL resize used by train_resumable.py.
        prompt = model.llm_backbone.prompt_builder_fn('openvla')
        prompt.add_turn('human', f'What action should the robot take to {instruction.lower()}?')
        ids = tokenizer(prompt.get_prompt(), return_tensors='pt').input_ids.to(self.device)
        pixels = model.vision_backbone.get_image_transform()(Image.fromarray(image).convert('RGB').resize((224,224)))
        pixels = {k:v[None].to(self.device) for k,v in pixels.items()} if isinstance(pixels,dict) else pixels[None].to(self.device)
        return ids,pixels

    def predict(self, image, instruction):
        import numpy as np
        import torch
        model=self.model
        ids,pixels=self.inputs(image,instruction)
        tokens, past = [], None
        # Unrestricted greedy generation of exactly seven RVQ tokens, matching upstream.
        # Explicit KV decoding avoids the VLM's text-only generate() wrapper.
        context = torch.autocast('cuda',dtype=self.dtype) if self.dtype else nullcontext()
        with torch.inference_mode(), context:
            for _ in range(self.groups):
                out = model(input_ids=ids, pixel_values=pixels if past is None else None,
                            past_key_values=past, use_cache=True, return_dict=True)
                if not torch.isfinite(out.logits[:,-1]).all():
                    raise RuntimeError('Non-finite inference logits; try --dtype fp32')
                ids = out.logits[:,-1].argmax(-1).view(1,1)
                tokens.append(int(ids.item()))
                past = out.past_key_values
                if past is None:
                    raise RuntimeError('KV cache unavailable')
            token_ids = np.array(tokens, dtype=np.int64)
        actions, invalid = decode_action_chunk(self.action_tokenizer,token_ids,self.low,self.high)
        return actions, tokens, invalid

    def check_generation(self,image,instruction):
        """Compare custom cached decoding with HF and a cache-free reference."""
        import torch
        from prismatic.models.vlms.prismatic import PrismaticVLM
        _,manual,_=self.predict(image,instruction)
        ids,pixels=self.inputs(image,instruction)
        context=torch.autocast('cuda',dtype=self.dtype) if self.dtype else nullcontext()
        with torch.inference_mode(),context:
            generated=super(PrismaticVLM,self.model).generate(
                input_ids=ids,pixel_values=pixels,max_new_tokens=self.groups,
                min_new_tokens=self.groups,do_sample=False,use_cache=True,
                pad_token_id=self.model.llm_backbone.tokenizer.pad_token_id)
            hf=generated[0,-self.groups:].tolist()
            full=ids
            uncached=[]
            for _ in range(self.groups):
                out=self.model(input_ids=full,pixel_values=pixels,use_cache=False,return_dict=True)
                token=out.logits[:,-1].argmax(-1).view(1,1)
                uncached.append(int(token.item()))
                full=torch.cat([full,token],dim=1)
        return {'manual_tokens':manual,'hf_tokens':hf,'uncached_tokens':uncached,
                'manual_matches_hf':manual==hf,'manual_matches_uncached':manual==uncached}


def evaluate(args):
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Allocate a GPU for SAPIEN rendering')
    if args.policy_device=='cuda:0' and torch.cuda.device_count()<2:
        raise RuntimeError('GPU inference needs two GPUs: CUDA 0 for PyTorch, CUDA 1 for SAPIEN')
    setup_runtime(args.seed, int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Pick the allocated CUDA device explicitly. Automatic Vulkan selection can
    # otherwise choose an inaccessible GPU on a shared multi-GPU Slurm node.
    render_device = 'cuda:0' if args.policy_device=='cpu' else 'cuda:1'
    renderer_kwargs = {'device':render_device, 'offscreen_only':True}
    print('EVAL_RENDER_PREFLIGHT', os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)
    first_env = make_environment(simpler_env.make,args.tasks[0],renderer_kwargs,args.max_steps)
    first_env.reset(seed=args.seed_start)
    print('EVAL_RENDER_READY', flush=True)
    if args.policy_device=='cuda:0':
        torch.cuda.set_device(0)
    probe = torch.ones(1,device=args.policy_device)
    if args.policy_device=='cuda:0':
        torch.cuda.synchronize(0)
    del probe
    print('EVAL_RENDER_AND_TORCH_READY', flush=True)
    try:
        policy = Policy(args.run_dir, args.dtype, args.policy_device)
    except BaseException:
        first_env.close()
        raise
    protocol = {'protocol_version':2,'checkpoint':policy.checkpoint, 'global_step':policy.step,
                'episodes_per_task':args.episodes_per_task, 'seed_start':args.seed_start,
                'seed':args.seed, 'max_steps':args.max_steps, 'dtype':args.dtype,
                'action_execution':'open_loop_8; execute all eight RVQ actions before replanning',
                'image_preprocess':'PIL RGB resize 224; no center crop; training image transform',
                'success':'info.success (never inferred from termination alone)',
                'simulation':'SimplerEnv prepackaged visual matching; WidowX; 5 Hz',
                'policy_device':args.policy_device, 'render_device':render_device,
                'environment_step_limit':args.max_steps}
    for task in args.tasks:
        task_dir = output/task
        task_dir.mkdir(exist_ok=True)
        with exclusive_lock(task_dir/'eval.lock'):
            config_path = task_dir/'protocol.json'
            if config_path.exists() and json.loads(config_path.read_text())!=protocol:
                raise RuntimeError('Output contains a different evaluation protocol; choose another --output')
            atomic_json(config_path, protocol)
            env = first_env if task==args.tasks[0] else make_environment(
                simpler_env.make,task,renderer_kwargs,args.max_steps)
            try:
                if args.check_generation and task==args.tasks[0]:
                    obs,_=env.reset(seed=args.seed_start)
                    check=policy.check_generation(get_image_from_maniskill2_obs_dict(env,obs),
                                                  env.unwrapped.get_language_instruction())
                    atomic_json(task_dir/'generation-check.json',check)
                    print('GENERATION_CHECK',json.dumps(check),flush=True)
                    if not (check['manual_matches_hf'] and check['manual_matches_uncached']):
                        raise RuntimeError('Generation implementations disagree; diagnose before scoring rollouts')
                for episode in range(args.episodes_per_task):
                    result_path = task_dir/f'episode-{episode:04d}.json'
                    if result_path.exists():
                        continue  # Rerunning a timed-out evaluation keeps completed trials.
                    start = time.monotonic()
                    obs, _ = env.reset(seed=args.seed_start+episode)
                    from PIL import Image
                    capture = (lambda image: np.asarray(Image.fromarray(image).resize((320,240)))) \
                              if episode < args.video_episodes else None
                    success, steps, plans, invalid, actions, frames, reason = rollout(
                        env,policy,obs,get_image_from_maniskill2_obs_dict,args.max_steps,capture)
                    if frames:
                        import imageio.v2 as imageio
                        imageio.mimsave(str(task_dir/f'episode-{episode:04d}.mp4'),frames,fps=5)
                    atomic_json(task_dir/f'actions-{episode:04d}.json',actions)
                    result = {'task':task, 'episode':episode, 'seed':args.seed_start+episode,
                              'success':success, 'steps':steps, 'end_reason':reason,
                              'environment_step_limit':env.spec.max_episode_steps,
                              'invalid_action_tokens':invalid,
                              'planning_calls':plans, 'action_tokens':plans*policy.groups,
                              'seconds':time.monotonic()-start,
                              'job_id':os.environ.get('SLURM_JOB_ID')}
                    atomic_json(result_path,result)
                    print('EPISODE',json.dumps(result),flush=True)
                    rows = [json.loads((task_dir/f'episode-{i:04d}.json').read_text())
                            for i in range(episode+1)]
                    atomic_json(task_dir/'summary.json', {
                        **protocol, 'task':task, 'completed':len(rows),
                        'successes':sum(row['success'] for row in rows),
                        'success_rate':sum(row['success'] for row in rows)/len(rows),
                        'mean_episode_seconds':sum(row['seconds'] for row in rows)/len(rows),
                        'invalid_token_rate':sum(row['invalid_action_tokens'] for row in rows)/sum(row['action_tokens'] for row in rows),
                        'complete':len(rows)==args.episodes_per_task})
            finally:
                env.close()
    print('EVALUATION_FINISHED',output,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=DEFAULT_RUN)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    p.add_argument('--episodes-per-task',type=int,default=24)
    p.add_argument('--max-steps',type=int,default=150)
    p.add_argument('--seed-start',type=int,default=1000)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--dtype',choices=['fp16','fp32','bf16'],default='fp32')
    p.add_argument('--policy-device',choices=['cpu','cuda:0'],default='cpu')
    p.add_argument('--video-episodes',type=int,default=5)
    p.add_argument('--check-generation',action='store_true',help='Check cached generation against HF and cache-free references')
    args = p.parse_args()
    if args.episodes_per_task<1 or args.max_steps<1 or args.video_episodes<0:
        p.error('episode/step counts must be positive, video count nonnegative')
    if args.policy_device=='cpu' and args.dtype!='fp32':
        p.error('CPU inference currently requires --dtype fp32')
    evaluate(args)


if __name__=='__main__':
    main()
