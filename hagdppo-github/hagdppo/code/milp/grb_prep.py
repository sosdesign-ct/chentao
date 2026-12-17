# grb_prep.py — Gurobi 对比准备：(1) 新模型在 10 种子小规模上评估  (2) 导出实例参数给 Gurobi
# 规模：5×5, 5×8, 5×10, 8×10（与原表一致），seeds 10000-10009
import json
import time

import numpy as np
import torch

from benchmark import DEVICE, MODELS, load_ckpt
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

SCALES = [(5, 5), (5, 8), (5, 10), (8, 10)]
SEEDS = list(range(10000, 10010))  # 10 个种子
CKPT = "eval_cache/final_ckpts/gcc_predictive_seed42.pth"

# 加载模型（用 seed42 的 checkpoint，与主表同源）
model = MODELS["gcc"](16, 20, 256, 11).to(DEVICE).eval()
load_ckpt(model, CKPT)
print(f"Loaded: {CKPT}", flush=True)

results = {}
instances = {}  # 导出给 Gurobi 的实例参数

for nu, nt in SCALES:
    scale_key = f"{nu}x{nt}"
    results[scale_key] = {"makespans": [], "inference_s": []}
    instances[scale_key] = []

    for si, seed in enumerate(SEEDS):
        env = TestEnv(n_uav=nu, n_task=nt, max_resource=10,
                      world_size=50, max_steps=2000, mask_mode="predictive")
        obs, _ = env.reset(seed=seed, episode_count=si)

        # 记录实例参数（给 Gurobi 用）
        inst = {
            "seed": seed,
            "n_uav": nu,
            "n_task": nt,
            "uav_pos": env.uav_pos.tolist(),
            "uav_type": env.uav_type.tolist(),
            "uav_energy": env.max_energy,
            "uav_resource": env.uav_resource.tolist(),
            "task_pos": env.task_pos.tolist(),
            "task_req": env.task_req.tolist(),
            "task_recon_time": env.task_recon_time.tolist(),
            "task_assess_time": env.task_assess_time.tolist(),
            "task_delivery_time": env.task_delivery_time.tolist(),
            "task_tier": np.argmax(env.task_tier_onehot, axis=1).tolist(),
            "layout": env.current_style,
        }
        instances[scale_key].append(inst)

        # RL 评估
        t0 = time.perf_counter()
        done, info, steps = False, {}, 0
        with torch.no_grad():
            while not done and steps < 3000:
                mask = env.get_action_mask()
                po = numpy_dict_to_heterodata_cpu(obs).to(DEVICE)
                a = model.act(po, mask, deterministic=True)[0]
                obs, _, done, info = env.step(a, 0)
                steps += 1
        elapsed = time.perf_counter() - t0

        mk = float(info.get("makespan", 8000))
        results[scale_key]["makespans"].append(mk)
        results[scale_key]["inference_s"].append(elapsed)
        print(f"  {scale_key} seed{seed}: mk={mk:.1f} ({elapsed:.1f}s, "
              f"feasible={info.get('feasible')}, steps={steps})", flush=True)
        del env

    # 统计
    mks = results[scale_key]["makespans"]
    results[scale_key]["mean"] = round(float(np.mean(mks)), 1)
    results[scale_key]["std"] = round(float(np.std(mks)), 1)
    results[scale_key]["feasible_rate"] = sum(1 for m in mks if m < 8000) / len(mks)
    print(f"[{scale_key}] mean={results[scale_key]['mean']}±{results[scale_key]['std']} "
          f"feasible={results[scale_key]['feasible_rate']*100:.0f}%", flush=True)

# 保存
with open("grb_rl_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

with open("grb_instances.json", "w", encoding="utf-8") as f:
    json.dump(instances, f, ensure_ascii=False, indent=2)

print(f"\n[done] grb_rl_results.json + grb_instances.json", flush=True)
print("实例参数已导出，可用 grb_instances.json 中的数据构建 MILP 并用 Gurobi 求解", flush=True)
