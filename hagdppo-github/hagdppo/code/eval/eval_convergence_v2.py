# eval_convergence_v2.py — 新 TestEnv 均衡协议下的收敛性评估
# 与旧版的区别：使用 env0312 薄封装 TestEnv（episode_count%4 轮换布局、n_recon=max(2,...)）
# checkpoint 已缓存于 _eval_curve_ckpts/（90 个）
import argparse
import json
import os
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark import MODELS, DEVICE, EVAL_SCALES, load_ckpt
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

ITERS = [100, 300, 500, 700, 900, 1100, 1300, 1500, 1750, 2000]
SEEDS = [42, 123, 43]
ALG = [("gcc", "Ours (GCC)"), ("dhagnn", "DAHGNN"), ("am", "ATTENTION")]
CACHE = "eval_cache/curve_ckpts"
OUT_JSON = "eval_convergence_v2.json"
EVAL_SEED_BASE = 20000  # 与主表 seeds 不相交
EP_PER_CKPT = 5  # 每规模每 checkpoint 的回合数（5 规模 × 5 = 25 回合/checkpoint）


def eval_ckpt(model, episodes):
    mk_all, rw_all = [], []
    with torch.no_grad():
        for nu, nt in EVAL_SCALES:
            env = TestEnv(n_uav=nu, n_task=nt, max_resource=10,
                          world_size=50, max_steps=2000, mask_mode="predictive")
            for ep in range(episodes):
                obs, _ = env.reset(seed=EVAL_SEED_BASE + ep, episode_count=ep)
                done, R, info, steps = False, 0.0, {}, 0
                while not done and steps < 3000:
                    mask = env.get_action_mask()
                    po = numpy_dict_to_heterodata_cpu(obs).to(DEVICE)
                    a = model.act(po, mask, deterministic=True)[0]
                    obs, r, done, info = env.step(a, 0)
                    R += r
                    steps += 1
                mk_all.append(float(info.get("makespan", 8000)))
                rw_all.append(float(R))
            del env
    return float(np.mean(mk_all)), float(np.mean(rw_all))


def main():
    results = {enc: {it: [] for it in ITERS} for enc, _ in ALG}

    for enc, label in ALG:
        model = MODELS[enc](16, 20, 256, 11).to(DEVICE).eval()
        for sd in SEEDS:
            for it in ITERS:
                ck = os.path.join(CACHE, f"{enc}_seed{sd}_"
                                  + (f"final_{enc}_mask-predictive_seed{sd}.pth" if it == 2000
                                     else f"ckpt_{enc}_seed{sd}_iter_{it}.pth"))
                if not os.path.exists(ck):
                    print(f"[skip] {ck}", flush=True)
                    continue
                load_ckpt(model, ck)
                mk, rw = eval_ckpt(model, EP_PER_CKPT)
                results[enc][it].append((mk, rw))
                print(f"[{label} seed{sd} iter{it}] mk={mk:.0f} rw={rw:.2f}", flush=True)
                # 每步写盘
                with open(OUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2, default=float)

    # 画图
    out = {"iters": ITERS, "curves": {}}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for enc, label in ALG:
        xs, mk_m, mk_s, rw_m, rw_s = [], [], [], [], []
        for it in ITERS:
            rows = results[enc][it]
            if len(rows) < 2:
                continue
            mks = np.array([r[0] for r in rows])
            rws = np.array([r[1] for r in rows])
            xs.append(it)
            mk_m.append(mks.mean()); mk_s.append(mks.std())
            rw_m.append(rws.mean()); rw_s.append(rws.std())
        xs = np.array(xs)
        axes[0].plot(xs, mk_m, label=label, lw=1.6, marker="o", ms=3)
        axes[0].fill_between(xs, np.array(mk_m) - mk_s, np.array(mk_m) + mk_s, alpha=0.15, lw=0)
        axes[1].plot(xs, rw_m, label=label, lw=1.6, marker="o", ms=3)
        axes[1].fill_between(xs, np.array(rw_m) - rw_s, np.array(rw_m) + rw_s, alpha=0.15, lw=0)
        out["curves"][enc] = {"iters": xs.tolist(),
                              "makespan_mean": mk_m, "makespan_std": mk_s,
                              "reward_mean": rw_m, "reward_std": rw_s}
        final_mk = mk_m[-1]
        conv = next((x for x, m in zip(xs, mk_m) if m <= 1.05 * final_mk), None)
        print(f"[converge] {label}: final={final_mk:.0f}, 5% at iter≈{conv}", flush=True)
        out["curves"][enc]["converged_iter_5pct"] = conv

    axes[0].set_xlabel("Training iteration"); axes[0].set_ylabel("Eval makespan (fixed test set)")
    axes[1].set_xlabel("Training iteration"); axes[1].set_ylabel("Eval reward (fixed test set)")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_eval_convergence.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[fig] fig_eval_convergence.pdf", flush=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
