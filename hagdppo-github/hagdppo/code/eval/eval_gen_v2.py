# -*- coding: utf-8 -*-
"""泛化评估（与训练共享 GPU）。"""
import json
import os

import numpy as np
import torch

DEVICE = torch.device("cuda")

from onestage import DispatcherActorCritic
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

MODEL_PATH = os.path.join("eval_cache", "curve_ckpts",
                           "gcc_seed42_final_gcc_mask-predictive_seed42.pth")

model = DispatcherActorCritic(16, 20, 256, 11).to(DEVICE).eval()
sd = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
if "model_state_dict" in sd:
    sd = sd["model_state_dict"]
model.load_state_dict(sd)
print("model loaded on", DEVICE, flush=True)

EP = 30

def eval_config(n_uav, n_task, two_stage=False, ep_count=EP):
    env = TestEnv(n_uav=n_uav, n_task=n_task, max_resource=10,
                  world_size=50, max_steps=3000, mask_mode="predictive")
    makespans, feasible = [], []
    for ep in range(ep_count):
        obs, _ = env.reset(seed=20000 + ep, episode_count=ep % 4)
        if two_stage:
            _patch_two_stage(env)
        done, info, steps = False, {}, 0
        while not done and steps < 4000:
            mask = env.get_action_mask()
            pyg = numpy_dict_to_heterodata_cpu(obs).to(DEVICE)
            with torch.no_grad():
                action = model.act(pyg, mask, deterministic=True)[0]
            obs, _, done, info = env.step(action, 0)
            steps += 1
        makespans.append(float(info.get("makespan", 8000)))
        feasible.append(int(info.get("feasible", False)))
    del env
    return {"mk": round(float(np.mean(makespans)), 1), "std": round(float(np.std(makespans)), 1),
            "feas": round(float(np.mean(feasible)), 3)}

def _patch_two_stage(env):
    original_step = env.step
    def patched_step(action, cur_iter):
        obs, reward, done, info = original_step(action, cur_iter)
        assess = (env.task_stage == env.T_STAGE["assess"])
        if assess.any():
            env.task_stage[assess] = env.T_STAGE["done"]
            env.pair_mask()
        return obs, reward, done, info
    env.step = patched_step

print("\n=== A. 10U × diff T ===", flush=True)
res_a = {}
for nt in (15, 20, 30, 40, 50):
    r = eval_config(10, nt)
    res_a[f"10U{nt}T"] = r
    print(f"  10U-{nt}T: mk={r['mk']}±{r['std']} feas={r['feas']}", flush=True)

print("\n=== B. diff U × 30T ===", flush=True)
res_b = {}
for nu in (5, 10, 15, 20, 25):
    r = eval_config(nu, 30)
    res_b[f"{nu}U30T"] = r
    print(f"  {nu}U-30T: mk={r['mk']}±{r['std']} feas={r['feas']}", flush=True)

print("\n=== C. 2stage vs 3stage ===", flush=True)
res_c = {}
for nu, nt in [(5, 5), (5, 10), (10, 30)]:
    r2 = eval_config(nu, nt, two_stage=True)
    r3 = eval_config(nu, nt, two_stage=False)
    res_c[f"{nu}U{nt}T"] = {"2stage": r2, "3stage": r3}
    print(f"  {nu}U-{nt}T: 2s mk={r2['mk']} feas={r2['feas']} | 3s mk={r3['mk']} feas={r3['feas']}", flush=True)

json.dump({"A": res_a, "B": res_b, "C": res_c}, open("generalization_results.json", "w"), indent=1)
print("\n[saved]", flush=True)
