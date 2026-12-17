# grb_solve.py — 从 grb_instances.json 构建数据，用 Gurobi 求解 MILP
# 与 RL 评估用的完全相同的实例（新 TestEnv 生成，seeds 10000-10009）
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Users\admin\Desktop\paper2\0516")
from grb import IntegerTimeMILP, U_TYPE

BASE_POS = np.array([0.0, 0.0])
MAX_ENERGY = 300
MAX_RESOURCE = 10
T_REPLENISH = 15

TYPE_MAP = {0: "rec", 1: "del", 2: "com"}


def build_data(inst):
    """从导出的实例参数构建 MILP 求解器需要的 data 字典"""
    nu, nt = inst["n_uav"], inst["n_task"]

    # 位置：0=基地, 1..n_task=任务
    positions = {0: tuple(BASE_POS)}
    for t in range(nt):
        positions[t + 1] = tuple(inst["task_pos"][t])

    # UAV 类型
    uav_types = {u: TYPE_MAP[inst["uav_type"][u]] for u in range(nu)}

    # 载荷（侦察机为 0）
    max_payload = {}
    for u in range(nu):
        max_payload[u] = 0 if inst["uav_type"][u] == 0 else MAX_RESOURCE

    # 旅行时间：ceil(欧氏距离 / speed)，speed=1，time_granularity=1
    travel_time = {}
    nodes = list(positions.keys())
    for u in range(nu):
        for n1 in nodes:
            for n2 in nodes:
                if n1 == n2:
                    travel_time[(u, n1, n2)] = 0
                else:
                    d = math.dist(positions[n1], positions[n2])
                    travel_time[(u, n1, n2)] = int(math.ceil(d))

    return {
        "n_uavs": nu,
        "n_tasks": nt,
        "positions": positions,
        "uav_types": uav_types,
        "speeds": {u: 1 for u in range(nu)},
        "max_energy": {u: MAX_ENERGY for u in range(nu)},
        "max_payload": max_payload,
        "task_demand": {t + 1: int(inst["task_req"][t]) for t in range(nt)},
        "task_rec_time": {t + 1: int(inst["task_recon_time"][t]) for t in range(nt)},
        "task_eval_time": {t + 1: int(inst["task_assess_time"][t]) for t in range(nt)},
        "task_delivery_time": {t + 1: int(inst["task_delivery_time"][t]) for t in range(nt)},
        "travel_time": travel_time,
        "time_granularity": 1,
        "T_replenish": T_REPLENISH,
        "task_tier_onehot": {t + 1: [0, 0, 0] for t in range(nt)},
    }


def main():
    instances = json.load(open("grb_instances.json"))

    # 加载已有结果（断点续跑）
    existing = {}
    if os.path.exists("grb_results.json"):
        existing = json.load(open("grb_results.json"))
        done_count = sum(len(v) for v in existing.values())
        print(f"已有 {done_count} 个实例的结果，跳过已完成的", flush=True)

    results = existing

    for scale_key, inst_list in instances.items():
        if scale_key not in results:
            results[scale_key] = []
        # 获取已完成的种子集合
        done_seeds = {r["seed"] for r in results[scale_key]}

        pending = [inst for inst in inst_list if inst["seed"] not in done_seeds]
        if not pending:
            print(f"\n{scale_key}: 全部完成，跳过")
            continue

        print(f"\n{'='*60}")
        print(f"规模: {scale_key} (待跑 {len(pending)}/{len(inst_list)})")
        print(f"{'='*60}")

        for inst in pending:
            seed = inst["seed"]
            data = build_data(inst)

            # 动态补给上限（与原 grb.py 一致）
            total_demand = sum(data["task_demand"].values())
            max_pl = max([v for v in data["max_payload"].values() if v > 0], default=1)
            dynamic_refuels = int(math.ceil(total_demand / max_pl)) + 1

            print(f"\n  seed={seed}: {data['n_uavs']}U×{data['n_tasks']}T, "
                  f"补给上限={dynamic_refuels}", flush=True)

            t0 = time.time()
            try:
                solver = IntegerTimeMILP(data, max_refuels=dynamic_refuels)
                sol = solver.solve(time_limit=1800, mip_gap=0.05, threads=4)
                elapsed = time.time() - t0

                if sol is not None:
                    mk = sol["makespan"]
                    gap = sol.get("gap", 0)
                    status = sol.get("status", "?")
                    results[scale_key].append({
                        "seed": seed, "makespan": mk, "gap": gap,
                        "status": status, "time_s": round(elapsed, 1)
                    })
                    print(f"    → makespan={mk}, gap={gap*100:.1f}%, "
                          f"status={status}, {elapsed:.0f}s", flush=True)
                else:
                    results[scale_key].append({
                        "seed": seed, "makespan": None, "gap": None,
                        "status": "infeasible", "time_s": round(elapsed, 1)
                    })
                    print(f"    → 无解 ({elapsed:.0f}s)", flush=True)
            except Exception as e:
                elapsed = time.time() - t0
                results[scale_key].append({
                    "seed": seed, "makespan": None, "gap": None,
                    "status": f"error: {str(e)[:50]}", "time_s": round(elapsed, 1)
                })
                print(f"    → ERROR: {e} ({elapsed:.0f}s)", flush=True)

            # 每个实例完成后写盘
            with open("grb_results.json", "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    # 汇总
    print(f"\n{'='*60}")
    print("汇总")
    print(f"{'='*60}")
    for scale_key, rows in results.items():
        mks = [r["makespan"] for r in rows if r["makespan"] is not None]
        if mks:
            print(f"  {scale_key}: {np.mean(mks):.1f} ± {np.std(mks):.1f} "
                  f"({len(mks)}/{len(rows)} solved)")
        else:
            print(f"  {scale_key}: 全部无解")

    with open("grb_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n[done] grb_results.json")


if __name__ == "__main__":
    main()
