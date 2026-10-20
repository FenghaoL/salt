"""Reset/step/render four WidowX tasks; zero-action check, NOT a policy evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import imageio.v2 as imageio

TASKS=['widowx_spoon_on_towel','widowx_carrot_on_plate','widowx_stack_cube','widowx_put_eggplant_in_basket']


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='artifacts/sim_smoke'); p.add_argument('--steps',type=int,default=8); a=p.parse_args()
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); results=[]
    for task in TASKS:
        env=simpler_env.make(task); obs,info=env.reset(seed=1000)
        frames=[get_image_from_maniskill2_obs_dict(env,obs)]
        for _ in range(a.steps):
            obs,_,terminated,truncated,info=env.step(np.array([0,0,0,0,0,0,1],dtype=np.float32))
            frames.append(get_image_from_maniskill2_obs_dict(env,obs))
            if terminated or truncated: break
        imageio.imwrite(root/(task+'.png'),frames[0]); imageio.mimsave(root/(task+'.mp4'),frames,fps=5)
        results.append(dict(task=task,seed=1000,steps=len(frames)-1,image_shape=list(frames[0].shape),instruction=env.get_language_instruction(),reset_step_render='passed',policy_evaluation=False))
        (root/'results.json').write_text(json.dumps(results,indent=2)); env.close(); print(results[-1],flush=True)


if __name__=='__main__': main()
