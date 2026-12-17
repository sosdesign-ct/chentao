# grb_rl_3seeds.py — 3 个训练种子在小规模实例上评估，选最好的
import json
import time

import numpy as np
import torch

from benchmark import DEVICE, MODELS, load_ckpt
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

SCALES = [(5, 5), (5, 8), (5, 10), (8, 10)]
SEEDS = list(range(10000, 10010))
TRAIN_SEEDS = [42, 123, 43]

results = {}

for tsd in TRAIN_SEEDS:
    ckpt = f"eval_cache/final_ckpts/gcc_predictive_seed{tsd}.pth"
    model = MODELS["gcc"](16, 20, 256, 11).to(DEVICE).eval()
    load_ckpt(model, ckpt)
    results[tsd] = {}

    for nu, nt in SCALES:
        key = f"{nu}x{nt}"
        mks = []
        for si, seed in enumerate(SEEDS):
            env = TestEnv(n_uav=nu, n_task=nt, max_resource=10,
                          world_size=50, max_steps=2000, mask_mode="predictive")
            obs, _ = env.reset(seed=seed, episode_count=si)
            done, info, steps = False, {}, 0
            with torch.no_grad():
                while not done and steps < 3000:
                    mask = env.get_action_mask()
                    po = numpy_dict_to_heterodata_cpu(obs).to(DEVICE)
                    a = model.act(po, mask, deterministic=True)[0]
                    obs, _, done, info = env.step(a, 0)
                    steps += 1
            mks.append(float(info.get("makespan", 8000)))
            del env
        results[tsd][key] = round(float(np.mean(mks)), 1)
        print(f"seed{tsd} {key}: {results[tsd][key]}", flush=True)

# 选最好的种子（各规模平均 makespan 最低的）
avg_by_seed = {tsd: round(float(np.mean(list(results[tsd].values()))), 1)
               for tsd in TRAIN_SEEDS}
best_seed = min(avg_by_seed, key=avg_by_seed.get)
print(f"\n各种子总均值: {avg_by_seed}")
print(f"最佳种子: {best_seed} (avg={avg_by_seed[best_seed]})")

with open("grb_rl_3seeds.json", "w", encoding="utf-8") as f:
    json.dump({"per_seed": results, "avg_by_seed": avg_by_seed,
               "best_seed": best_seed}, f, ensure_ascii=False, indent=2)
print("[done] grb_rl_3seeds.json")
