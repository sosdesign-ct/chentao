# -*- coding: utf-8 -*-
"""评估 random_extra 模型 @ iter1350，与 imm/pred 同协议对比。"""
import json
import time

import numpy as np
import torch

from benchmark import DEVICE, MODELS, load_ckpt
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

EP = 100
CKPT = r"runs/model_gcc_mask-random_extra_seed42/ckpt_gcc_seed42_iter_1350.pth"
OUT = "_mask_rates/rand1350_42.json"

m = MODELS["gcc"](16, 20, 256, 11).to(DEVICE).eval()
load_ckpt(m, CKPT)
env = TestEnv(n_uav=10, n_task=30, max_resource=10,
              world_size=50, max_steps=2000, mask_mode="random_extra")

mk, comp, dead, to, crash = [], [], [], [], []
t0 = time.time()
with torch.no_grad():
    for ep in range(EP):
        obs, _ = env.reset(seed=10000 + ep, episode_count=ep)
        done, info, steps = False, {}, 0
        while not done and steps < 3000:
            mask = env.get_action_mask()
            po = numpy_dict_to_heterodata_cpu(obs).to(DEVICE)
            a = m.act(po, mask, deterministic=True)[0]
            obs, _, done, info = env.step(a, 0)
            steps += 1
        v = float(info.get("makespan", 8000))
        mk.append(v)
        comp.append(v < 8000)
        dead.append(int(info.get("deadlock", False)))
        to.append(int(info.get("timeout", False)))
        crash.append(int(info.get("crash", False)))
        if (ep + 1) % 20 == 0:
            print(f"  ep {ep+1}/{EP}: comp={np.mean(comp)*100:.0f}% "
                  f"mk={np.mean(mk):.0f} ({time.time()-t0:.0f}s)", flush=True)

res = {
    "tag": "rand1350_42",
    "makespan_mean": round(float(np.mean(mk)), 1),
    "makespan_std": round(float(np.std(mk)), 1),
    "completion_pct": round(float(np.mean(comp)) * 100, 1),
    "deadlock_pct": round(float(np.mean(dead)) * 100, 1),
    "timeout_pct": round(float(np.mean(to)) * 100, 1),
    "crash_pct": round(float(np.mean(crash)) * 100, 1),
    "seconds": round(time.time() - t0, 1),
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False))
