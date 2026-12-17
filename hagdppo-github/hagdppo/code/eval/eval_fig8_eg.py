# -*- coding: utf-8 -*-
"""Fig 8 全量 energy-guard (predictive_eg) 版评估。
与 eval_gen_v2 同协议（EP=30, seed=10000+ep, TestEnv 布局轮换）。
覆盖: A 任务规模 10U×{15,20,40}T; B 机队 {5,10,15,20,25}U×30T; C 链型 5 种 @10U-30T。
已测: 10U-30T=994/100%, 10U-50T=2079/100%。
"""
import json
import os

import numpy as np
import torch

from onestage import DispatcherActorCritic
from test_env import TestEnv
from chain_env import ChainEnv
from train import numpy_dict_to_heterodata_cpu

DEVICE = torch.device("cuda")
MODEL_PATH = "eval_cache/curve_ckpts/gcc_seed42_final_gcc_mask-predictive_seed42.pth"
model = DispatcherActorCritic(16, 20, 256, 11).to(DEVICE).eval()
sd = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
if "model_state_dict" in sd:
    sd = sd["model_state_dict"]
model.load_state_dict(sd)

EP = 30
OUT = "_mask_rates/fig8_eg.json"
results = {}
if os.path.exists(OUT):
    results = json.load(open(OUT, encoding="utf-8"))


def rollout(env):
    mk, feas = [], []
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
        v = float(info.get("makespan", 8000))
        mk.append(v)
        feas.append(v < 8000)
    del env
    done_mk = [v for v, f in zip(mk, feas) if f]
    return {"mk": round(float(np.mean(mk)), 1),
            "mk_done": round(float(np.mean(done_mk)), 1) if done_mk else None,
            "std": round(float(np.std(done_mk)), 1) if done_mk else None,
            "feas": round(float(np.mean(feas)), 3)}


def key_save(k, env):
    if k in results:
        print(f"[skip] {k}", flush=True)
        return
    results[k] = rollout(env)
    print(f"[done] {k}: {results[k]}", flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


# A: 任务规模
for nt in (15, 20, 40):
    key_save(f"10U{nt}T", TestEnv(n_uav=10, n_task=nt, max_resource=10,
                                   world_size=50, max_steps=2000, mask_mode="predictive_eg"))

# B: 机队规模
for nu in (5, 10, 15, 20, 25):
    key_save(f"{nu}U30T", TestEnv(n_uav=nu, n_task=30, max_resource=10,
                                   world_size=50, max_steps=2000, mask_mode="predictive_eg"))

# C: 链型 @10U-30T（eg 掩码）
def declared_two_stage():
    env = TestEnv(n_uav=10, n_task=30, max_resource=10, world_size=50,
                  max_steps=2000, mask_mode="predictive_eg")
    _orig_reset = env.reset

    def reset2(**kw):
        obs = _orig_reset(**kw)
        env.task_assess_time[:] = 0.0
        env.pair_mask()
        return obs

    env.reset = reset2
    return env


key_save("2stage", declared_two_stage())
key_save("A_all5", ChainEnv(n_uav=10, n_task=30, max_resource=10, world_size=50,
                            max_steps=2000, mask_mode="predictive_eg",
                            extra_pattern=["delivery"] * 30))
key_save("B_mix50", ChainEnv(n_uav=10, n_task=30, max_resource=10, world_size=50,
                             max_steps=2000, mask_mode="predictive_eg",
                             extra_pattern=["delivery" if i % 2 == 0 else None for i in range(30)]))
key_save("C_resurvey", ChainEnv(n_uav=10, n_task=30, max_resource=10, world_size=50,
                                max_steps=2000, mask_mode="predictive_eg",
                                extra_pattern=["recon" if i % 2 == 0 else None for i in range(30)]))

print("\n=== Fig8 energy-guard 版汇总 ===")
for k, v in results.items():
    print(f"  {k:12s} mk={v['mk']:7.1f} (done {v['mk_done']}) feas={v['feas']:.0%}")
