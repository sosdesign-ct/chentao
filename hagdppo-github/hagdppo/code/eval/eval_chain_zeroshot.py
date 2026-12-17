# -*- coding: utf-8 -*-
"""零样本穿插评估：现有 3 阶段 Ours 模型直接测穿插链。
A: 全体 5 阶段（+重新投递）  B: 50% 混合  C: 50% 双周期（+重新侦察）。"""
import json

import numpy as np
import torch

from onestage import DispatcherActorCritic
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
NU, NT = 10, 30


def run(pattern_fn, label):
    mk, feas, crash, to = [], [], [], []
    for ep in range(EP):
        pattern = list(pattern_fn(ep))
        env = ChainEnv(n_uav=NU, n_task=NT, max_resource=10, world_size=50,
                       max_steps=2000, mask_mode="predictive", extra_pattern=pattern)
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
        del env
    done_mk = [v for v, f in zip(mk, feas) if f]
    r = {
        "label": label,
        "feas_pct": round(float(np.mean(feas)) * 100, 1),
        "mk_mean": round(float(np.mean(mk)), 1),
        "mk_done_only": round(float(np.mean(done_mk)), 1) if done_mk else None,
        "crash_pct": round(float(np.mean(crash)) * 100, 1),
        "timeout_pct": round(float(np.mean(to)) * 100, 1),
    }
    print(json.dumps(r, ensure_ascii=False), flush=True)
    return r


results = {}
results["A_all5"] = run(lambda ep: ["delivery"] * NT, "A: all tasks +redelivery")
results["B_mix50"] = run(lambda ep: (["delivery"] if i % 2 == 0 else None for i in range(NT)),
                         "B: 50% +redelivery")
results["C_resurvey"] = run(lambda ep: ("recon" if i % 2 == 0 else None for i in range(NT)),
                            "C: 50% +resurvey (full 2nd cycle)")

with open("_mask_rates/chain_zeroshot.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print("DONE", flush=True)
