# -*- coding: utf-8 -*-
"""测量 predictive / immediate 每状态屏蔽率的分布（随机策略 rollout，无需模型）。
用于判断 random_extra 的按状态对齐是否构成实质性的信息泄漏。"""
import numpy as np

from env0312 import UAVTaskEnv

env = UAVTaskEnv(n_uav=10, n_task=30, max_resource=10,
                 world_size=50, max_steps=2000, mask_mode="predictive")

pred_rates, imm_rates, extras = [], [], []
episode_phase = []  # (完成比例, pred_rate)

for ep in range(30):
    env.reset(episode_count=ep, seed=10000 + ep)
    env.mask_mode = "predictive"
    done, steps = False, 0
    rng = np.random.default_rng(ep)
    while not done and steps < 3000:
        pm = env.pair_mask()
        pred_rate = 1.0 - pm.mean()
        env.mask_mode = "immediate"
        im = env.pair_mask()
        imm_rate = 1.0 - im.mean()
        env.mask_mode = "predictive"
        pred_rates.append(pred_rate)
        imm_rates.append(imm_rate)
        extras.append(pred_rate - imm_rate)
        done_frac = np.mean(env.task_stage == env.T_STAGE["done"])
        episode_phase.append((done_frac, pred_rate))
        # 随机走一步
        ua, ta = np.nonzero(im)
        if len(ua) == 0:
            break
        i = rng.integers(len(ua))
        obs, _, done, info = env.step((int(ua[i]), int(ta[i]), 1), 0)
        steps += 1

pr, ir, ex = map(np.array, (pred_rates, imm_rates, extras))
print(f"states sampled: {len(pr)}")
print(f"pred rate : mean={pr.mean():.3f} std={pr.std():.3f} "
      f"p5={np.percentile(pr,5):.3f} p50={np.percentile(pr,50):.3f} p95={np.percentile(pr,95):.3f}")
print(f"imm rate  : mean={ir.mean():.3f} std={ir.std():.3f} "
      f"p5={np.percentile(ir,5):.3f} p50={np.percentile(ir,50):.3f} p95={np.percentile(ir,95):.3f}")
print(f"extra     : mean={ex.mean():.4f} std={ex.std():.4f} "
      f"p5={np.percentile(ex,5):.4f} p95={np.percentile(ex,95):.4f} max={ex.max():.4f}")

ph = np.array(episode_phase)
# 按完成进度分桶看 pred rate
for lo, hi in [(0, .2), (.2, .5), (.5, .8), (.8, 1.01)]:
    sel = (ph[:, 0] >= lo) & (ph[:, 0] < hi)
    if sel.any():
        print(f"progress {lo:.0%}-{hi:.0%}: n={sel.sum():5d}  pred_rate={ph[sel,1].mean():.3f}±{ph[sel,1].std():.3f}")
