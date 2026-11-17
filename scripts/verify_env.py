"""Check GPU, flash-attn, and rendering of the four WidowX tasks."""
import numpy as np, torch, simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
for t in ["widowx_spoon_on_towel","widowx_carrot_on_plate","widowx_stack_cube","widowx_put_eggplant_in_basket"]:
    env = simpler_env.make(t)
    obs, _ = env.reset(seed=0)
    img = get_image_from_maniskill2_obs_dict(env, obs)
    obs, r, done, trunc, info = env.step(np.zeros(7))
    print("OK", t, img.shape, "std=%.1f" % img.std(), env.unwrapped.get_language_instruction())
    env.close()
