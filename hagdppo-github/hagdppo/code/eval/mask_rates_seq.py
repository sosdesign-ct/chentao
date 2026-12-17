# mask_rates_seq.py — 串行版：7 个模型逐个评估 mask 消融比率
import json
import time

import numpy as np
import torch

from benchmark import DEVICE, MODELS, load_ckpt
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

EP = 100
OUT = "mask_rates.json"

TASKS = [
    ("none", "none", "eval_cache/final_ckpts/gcc_none_seed0.pth"),
    ("imm_42", "immediate", "eval_cache/final_ckpts/gcc_immediate_seed42.pth"),
    ("imm_123", "immediate", "eval_cache/final_ckpts/gcc_immediate_seed123.pth"),
    ("imm_43", "immediate", "eval_cache/final_ckpts/gcc_immediate_seed43.pth"),
    ("pred_42", "predictive", "eval_cache/final_ckpts/gcc_predictive_seed42.pth"),
    ("pred_123", "predictive", "eval_cache/final_ckpts/gcc_predictive_seed123.pth"),
    ("pred_43", "predictive", "eval_cache/final_ckpts/gcc_predictive_seed43.pth"),
]


def eval_one(mm, ckpt):
    m = MODELS["gcc"](16, 20, 256, 11).to(DEVICE).eval()
    load_ckpt(m, ckpt)
    env = TestEnv(n_uav=10, n_task=30, max_resource=10,
                  world_size=50, max_steps=2000, mask_mode=mm)
    mk, comp, dead, to, crash = [], [], [], [], []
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
    del env
    return {
        "makespan_mean": round(float(np.mean(mk)), 1),
        "makespan_std": round(float(np.std(mk)), 1),
        "completion_pct": round(float(np.mean(comp)) * 100, 1),
        "deadlock_pct": round(float(np.mean(dead)) * 100, 1),
        "timeout_pct": round(float(np.mean(to)) * 100, 1),
        "crash_pct": round(float(np.mean(crash)) * 100, 1),
    }


results = {}
for tag, mm, ckpt in TASKS:
    t0 = time.time()
    r = eval_one(mm, ckpt)
    r["seconds"] = round(time.time() - t0, 1)
    results[tag] = r
    print(f"{tag:12s}: mk={r['makespan_mean']:.0f}±{r['makespan_std']:.0f} "
          f"comp={r['completion_pct']}% dead={r['deadlock_pct']}% "
          f"to={r['timeout_pct']}% ({r['seconds']}s)", flush=True)
    # 每完成一个就写盘（断点安全）
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

# 聚合 3 种子均值
for group, prefix in [("immediate", "imm"), ("predictive", "pred")]:
    rows = [v for k, v in results.items() if k.startswith(prefix)]
    if rows:
        mks = [r["makespan_mean"] for r in rows]
        results[f"{group}_agg"] = {
            "makespan_mean": round(float(np.mean(mks)), 1),
            "makespan_std": round(float(np.std(mks)), 1),
            "completion_pct": round(float(np.mean([r["completion_pct"] for r in rows])), 1),
            "deadlock_pct": round(float(np.mean([r["deadlock_pct"] for r in rows])), 1),
            "timeout_pct": round(float(np.mean([r["timeout_pct"] for r in rows])), 1),
            "crash_pct": round(float(np.mean([r["crash_pct"] for r in rows])), 1),
        }
        print(f"{group}_agg  : mk={results[f'{group}_agg']['makespan_mean']:.0f} "
              f"comp={results[f'{group}_agg']['completion_pct']}%", flush=True)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("[done]", flush=True)
