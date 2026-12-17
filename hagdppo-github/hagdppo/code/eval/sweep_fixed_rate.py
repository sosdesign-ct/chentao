# -*- coding: utf-8 -*-
"""剂量-反应曲线：Immediate 策略在不同固定随机屏蔽率下的表现。
回答"随便缩小空间行不行"：若任何固定率都达不到 predictive 的 100%/1005，
则说明 predictive 的按状态校准（前瞻）不可替代。

已有锚点: imm@imm 59%/4091; imm@rand87.1 83%/2514; pred 100%/1005。
"""
import json
import os
import time

import numpy as np
import torch

from benchmark import DEVICE, MODELS, load_ckpt
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

EP = 100
OUT = "_mask_rates/sweep_fixed_rate.json"
RATES = [0.87, 0.90, 0.93, 0.96, 0.99]

results = {}
if os.path.exists(OUT):
    results = json.load(open(OUT, encoding="utf-8"))

m = MODELS["gcc"](16, 20, 256, 11).to(DEVICE).eval()
load_ckpt(m, "eval_cache/final_ckpts/gcc_immediate_seed42.pth")

env = TestEnv(n_uav=10, n_task=30, max_resource=10,
              world_size=50, max_steps=2000, mask_mode="random_fixed")

for rate in RATES:
    k = f"imm_rand{int(rate*100)}"
    if k in results:
        print(f"[skip] {k}", flush=True)
        continue
    os.environ["RANDOM_FIXED_TARGET"] = str(rate)
    mk, comp, to, crash = [], [], [], []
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
            to.append(int(info.get("timeout", False)))
            crash.append(int(info.get("crash", False)))
    done_mk = [v for v, c in zip(mk, comp) if c]
    results[k] = {
        "rate": rate,
        "makespan_mean": round(float(np.mean(mk)), 1),
        "completed_only_mean": round(float(np.mean(done_mk)), 1) if done_mk else None,
        "completion_pct": round(float(np.mean(comp)) * 100, 1),
        "timeout_pct": round(float(np.mean(to)) * 100, 1),
        "crash_pct": round(float(np.mean(crash)) * 100, 1),
        "seconds": round(time.time() - t0, 1),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    r = results[k]
    print(f"[done] rate={rate:.2f}: comp={r['completion_pct']}% "
          f"mk={r['makespan_mean']:.0f} (done-only {r['completed_only_mean']}) "
          f"to={r['timeout_pct']}% crash={r['crash_pct']}%", flush=True)

print("\n=== 剂量-反应曲线 (imm 策略 + 固定随机屏蔽) ===")
print(f"{'rate':>6} {'comp%':>6} {'mk':>7} {'done-mk':>8} {'to%':>5} {'crash%':>6}")
for rate in RATES:
    k = f"imm_rand{int(rate*100)}"
    if k in results:
        r = results[k]
        print(f"{rate:>6.2f} {r['completion_pct']:>6.0f} {r['makespan_mean']:>7.0f} "
              f"{str(r['completed_only_mean']):>8} {r['timeout_pct']:>5.0f} {r['crash_pct']:>6.0f}")
