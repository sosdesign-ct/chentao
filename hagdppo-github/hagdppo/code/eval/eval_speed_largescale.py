# -*- coding: utf-8 -*-
"""大规模求解速度评估：imm / rand1350 / pred × 10U-30T, 20U-50T, 30U-75T。
每 episode 记录墙钟时间和步数（步数不受 CPU 争用影响，是干净的复杂度代理）。
等待 multiscale 和 sweep 两个评估进程结束后再启动，保证计时尽量干净。
注意：混合训练仍在跑，绝对时间被同等抬升，模型间比值有效。
"""
import json
import os
import subprocess
import time

WAIT_PATTERNS = ["eval_mask_multiscale", "sweep_fixed_rate"]


def others_alive():
    out = subprocess.check_output(
        ["wmic", "process", "where", "name like 'python%'",
         "get", "CommandLine"], text=True, errors="replace")
    lines = out.splitlines()
    return [p for p in WAIT_PATTERNS
            if any(p in l for l in lines)]


print("waiting for other evals:", flush=True)
while True:
    alive = others_alive()
    if not alive:
        break
    print("  still running:", alive, flush=True)
    time.sleep(120)
print("other evals done, starting speed eval", flush=True)

import numpy as np
import torch

from benchmark import DEVICE, MODELS, load_ckpt
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

EP = 100
OUT = "_mask_rates/speed_largescale.json"
SCALES = [(10, 30), (20, 50), (30, 75)]
RUNS = [
    ("imm", "immediate", "eval_cache/final_ckpts/gcc_immediate_seed42.pth"),
    ("rand1350", "random_extra", r"runs/model_gcc_mask-random_extra_seed42/ckpt_gcc_seed42_iter_1350.pth"),
    ("pred", "predictive", "eval_cache/final_ckpts/gcc_predictive_seed42.pth"),
]

results = {}
if os.path.exists(OUT):
    results = json.load(open(OUT, encoding="utf-8"))


def key(tag, nu, nt):
    return f"{tag}_{nu}U{nt}T"


for nu, nt in SCALES:
    for tag, mm, ckpt in RUNS:
        k = key(tag, nu, nt)
        if k in results:
            print(f"[skip] {k}", flush=True)
            continue
        m = MODELS["gcc"](16, 20, 256, 11).to(DEVICE).eval()
        load_ckpt(m, ckpt)
        env = TestEnv(n_uav=nu, n_task=nt, max_resource=10,
                      world_size=50, max_steps=2000, mask_mode=mm)
        mk, comp, to, crash, secs, steps_all = [], [], [], [], [], []
        with torch.no_grad():
            for ep in range(EP):
                t0 = time.time()
                obs, _ = env.reset(seed=10000 + ep, episode_count=ep)
                done, info, steps = False, {}, 0
                while not done and steps < 3000:
                    mask = env.get_action_mask()
                    po = numpy_dict_to_heterodata_cpu(obs).to(DEVICE)
                    a = m.act(po, mask, deterministic=True)[0]
                    obs, _, done, info = env.step(a, 0)
                    steps += 1
                secs.append(time.time() - t0)
                steps_all.append(steps)
                v = float(info.get("makespan", 8000))
                mk.append(v)
                comp.append(v < 8000)
                to.append(int(info.get("timeout", False)))
                crash.append(int(info.get("crash", False)))
        del env
        done_mk = [v for v, c in zip(mk, comp) if c]
        done_sec = [s for s, c in zip(secs, comp) if c]
        results[k] = {
            "makespan_mean": round(float(np.mean(mk)), 1),
            "completed_only_mean": round(float(np.mean(done_mk)), 1) if done_mk else None,
            "completion_pct": round(float(np.mean(comp)) * 100, 1),
            "timeout_pct": round(float(np.mean(to)) * 100, 1),
            "crash_pct": round(float(np.mean(crash)) * 100, 1),
            "sec_per_ep_mean": round(float(np.mean(secs)), 2),
            "sec_per_ep_done": round(float(np.mean(done_sec)), 2) if done_sec else None,
            "steps_per_ep_mean": round(float(np.mean(steps_all)), 1),
            "steps_per_ep_done": round(float(np.mean([s for s, c in zip(steps_all, comp) if c])), 1) if any(comp) else None,
        }
        del m
        torch.cuda.empty_cache()
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        r = results[k]
        print(f"[done] {k}: comp={r['completion_pct']}% mk={r['makespan_mean']:.0f} "
              f"sec/ep={r['sec_per_ep_mean']}s steps/ep={r['steps_per_ep_mean']}", flush=True)

print("\n=== 大规模速度汇总 ===")
for nu, nt in SCALES:
    print(f"--- {nu}U-{nt}T ---")
    for tag, _, _ in RUNS:
        k = key(tag, nu, nt)
        if k in results:
            r = results[k]
            print(f"  {tag:9s} comp={r['completion_pct']:5.1f}%  mk={r['makespan_mean']:7.0f}  "
                  f"sec/ep={r['sec_per_ep_mean']:6.2f}  steps/ep={r['steps_per_ep_mean']:7.1f}")
