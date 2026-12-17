# grb_small.py — 4×4 和 4×8 规模：RL 评估 + Gurobi 求解 + 实例导出
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\admin\Desktop\paper2\0516")
from grb import IntegerTimeMILP, U_TYPE

from benchmark import DEVICE, MODELS, load_ckpt
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

SCALES = [(4, 4), (4, 8)]
SEEDS = list(range(10000, 10010))
RL_CKPT = "eval_cache/final_ckpts/gcc_predictive_seed43.pth"

BASE_POS = np.array([0.0, 0.0])
MAX_ENERGY = 300
MAX_RESOURCE = 10
T_REPLENISH = 15
TYPE_MAP = {0: "rec", 1: "del", 2: "com"}

model = MODELS["gcc"](16, 20, 256, 11).to(DEVICE).eval()
load_ckpt(model, RL_CKPT)
print(f"Loaded RL: {RL_CKPT}", flush=True)


def build_milp_data(inst):
    nu, nt = inst["n_uav"], inst["n_task"]
    positions = {0: tuple(BASE_POS)}
    for t in range(nt):
        positions[t + 1] = tuple(inst["task_pos"][t])
    uav_types = {u: TYPE_MAP[inst["uav_type"][u]] for u in range(nu)}
    max_payload = {u: 0 if inst["uav_type"][u] == 0 else MAX_RESOURCE for u in range(nu)}
    travel_time = {}
    nodes = list(positions.keys())
    for u in range(nu):
        for n1 in nodes:
            for n2 in nodes:
                if n1 == n2:
                    travel_time[(u, n1, n2)] = 0
                else:
                    travel_time[(u, n1, n2)] = int(math.ceil(math.dist(positions[n1], positions[n2])))
    return {
        "n_uavs": nu, "n_tasks": nt, "positions": positions,
        "uav_types": uav_types, "speeds": {u: 1 for u in range(nu)},
        "max_energy": {u: MAX_ENERGY for u in range(nu)},
        "max_payload": max_payload,
        "task_demand": {t + 1: int(inst["task_req"][t]) for t in range(nt)},
        "task_rec_time": {t + 1: int(inst["task_recon_time"][t]) for t in range(nt)},
        "task_eval_time": {t + 1: int(inst["task_assess_time"][t]) for t in range(nt)},
        "task_delivery_time": {t + 1: int(inst["task_delivery_time"][t]) for t in range(nt)},
        "travel_time": travel_time, "time_granularity": 1,
        "T_replenish": T_REPLENISH,
        "task_tier_onehot": {t + 1: [0, 0, 0] for t in range(nt)},
    }


all_results = {}
for nu, nt in SCALES:
    scale_key = f"{nu}x{nt}"
    rl_mks, grb_mks, grb_details = [], [], []

    print(f"\n{'='*60}")
    print(f"规模: {scale_key}")
    print(f"{'='*60}")

    for si, seed in enumerate(SEEDS):
        # 生成实例 + RL 评估
        env = TestEnv(n_uav=nu, n_task=nt, max_resource=10,
                     world_size=50, max_steps=2000, mask_mode="predictive")
        obs, _ = env.reset(seed=seed, episode_count=si)

        # 导出实例参数
        inst = {
            "seed": seed, "n_uav": nu, "n_task": nt,
            "uav_pos": env.uav_pos.tolist(), "uav_type": env.uav_type.tolist(),
            "uav_resource": env.uav_resource.tolist(),
            "task_pos": env.task_pos.tolist(), "task_req": env.task_req.tolist(),
            "task_recon_time": env.task_recon_time.tolist(),
            "task_assess_time": env.task_assess_time.tolist(),
            "task_delivery_time": env.task_delivery_time.tolist(),
        }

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
        rl_time = time.perf_counter() - t0
        rl_mk = float(info.get("makespan", 8000))
        rl_mks.append(rl_mk)
        del env

        # Gurobi 求解
        data = build_milp_data(inst)
        total_demand = sum(data["task_demand"].values())
        max_pl = max([v for v in data["max_payload"].values() if v > 0], default=1)
        refuels = int(math.ceil(total_demand / max_pl)) + 1

        t1 = time.time()
        try:
            solver = IntegerTimeMILP(data, max_refuels=refuels)
            sol = solver.solve(time_limit=1800, mip_gap=0.05, threads=4)
            grb_time = time.time() - t1
            if sol is not None:
                grb_mk = sol["makespan"]
                gap = sol.get("gap", 0)
                grb_mks.append(grb_mk)
                grb_details.append({"seed": seed, "mk": grb_mk, "gap": gap,
                                    "time": round(grb_time, 1)})
            else:
                grb_details.append({"seed": seed, "mk": None, "gap": None,
                                    "time": round(grb_time, 1)})
        except Exception as e:
            grb_details.append({"seed": seed, "mk": None, "gap": None,
                                "time": 0, "err": str(e)[:50]})

        grb_mk = grb_details[-1]["mk"]
        grb_gap = grb_details[-1].get("gap", 0) or 0
        diff = f"{(rl_mk - grb_mk) / grb_mk * 100:+.1f}%" if grb_mk else "N/A"
        gap_str = f"{grb_gap*100:.0f}%" if grb_details[-1].get("gap") else "N/A"
        print(f"  seed {seed}: RL={rl_mk:.0f}({rl_time:.1f}s) "
              f"GRB={grb_mk}({grb_details[-1]['time']:.0f}s, gap={gap_str}) "
              f"diff={diff}", flush=True)

        # 写盘
        all_results[scale_key] = {
            "rl_makespans": rl_mks,
            "rl_mean": round(float(np.mean(rl_mks)), 1),
            "rl_std": round(float(np.std(rl_mks)), 1),
            "grb_details": grb_details,
            "grb_mean": round(float(np.mean(grb_mks)), 1) if grb_mks else None,
        }
        with open("grb_small_results.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

    # 汇总
    print(f"\n  [{scale_key}] RL: {np.mean(rl_mks):.1f}  "
          f"GRB: {np.mean(grb_mks):.1f} ({len(grb_mks)}/{len(SEEDS)} solved)")

print("\n[done] grb_small_results.json")
