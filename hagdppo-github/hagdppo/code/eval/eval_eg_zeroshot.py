# -*- coding: utf-8 -*-
"""零样本能量护栏测试：现有 predictive 模型 + predictive_eg 掩码评估。
对照：10U-30T（分布内，护栏应无害）+ 10U-50T（crash 重灾区）。"""
import numpy as np
import torch

from onestage import DispatcherActorCritic
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

DEVICE = torch.device("cuda")
MODEL_PATH = "eval_cache/curve_ckpts/gcc_seed42_final_gcc_mask-predictive_seed42.pth"
model = DispatcherActorCritic(16, 20, 256, 11).to(DEVICE).eval()
sd = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
if "model_state_dict" in sd:
    sd = sd["model_state_dict"]
model.load_state_dict(sd)

EP = 30


def run(nu, nt, mask_mode):
    env = TestEnv(n_uav=nu, n_task=nt, max_resource=10, world_size=50,
                  max_steps=2000, mask_mode=mask_mode)
    mk, feas, crash, to, dead = [], [], [], [], []
    for ep in range(EP):
        obs, _ = env.reset(episode_count=ep, seed=10000 + ep)
        done, info, steps = False, {}, 0
        with torch.no_grad():
            while not done and steps < 3000:
                mask = env.get_action_mask()
                po = numpy_dict_to_heterodata_cpu(obs).to(DEVICE)
                a = model.act(po, mask, deterministic=True)[0]
                obs, _, done, info = env.step(a, 0)
                steps += 1
        v = float(info.get("makespan") or 8000)
        mk.append(v)
        feas.append(v < 8000)
        crash.append(int(info.get("crash", False)))
        to.append(int(info.get("timeout", False)))
        dead.append(int(info.get("deadlock", False)))
    del env
    done_mk = [v for v, f in zip(mk, feas) if f]
    print(f"{nu}U-{nt}T {mask_mode:14s}: feas={np.mean(feas)*100:5.1f}%  "
          f"mk={np.mean(mk):6.0f} (done-only {np.mean(done_mk) if done_mk else 0:.0f})  "
          f"crash={np.mean(crash)*100:.0f}%  to={np.mean(to)*100:.0f}%  dead={np.mean(dead)*100:.0f}%",
          flush=True)


# 对照组（已知基线: predictive 10U-30T=100%/1005, 10U-50T=70%）
run(10, 30, "predictive_eg")
run(10, 50, "predictive_eg")
