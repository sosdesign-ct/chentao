# -*- coding: utf-8 -*-
"""checkpoint 评估：加载训练好的模型，在多档雷达布局 × 多种子下统计成功率。

用法：
    python evaluate.py --ckpt results/run/models/best_model.pth
    python evaluate.py --ckpt xx.pth --seeds 30 --out battery.json
    python evaluate.py --ckpt xx.pth --diffs 4S --seeds 10

网络结构（注意力/GRU/状态维度）从 checkpoint 自动推断，兼容全部消融臂。
"""
import os
import sys
import json
import time
import argparse
from collections import deque

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("SWANLAB_MODE", "disabled")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from environment import StealthEnv
from train import set_seed
from agent_td3 import Actor

# 5 档难度：(L 数, M 数, S 数)
DIFFS = {
    '2S':     (0, 0, 2),
    '3S':     (0, 0, 3),
    '4S':     (0, 0, 4),
    '1L1M4S': (1, 1, 4),
    '2L2M4S': (2, 2, 4),
}
W = 8          # RWR 滑窗帧数（与训练一致）
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def pad_obs(o, D):
    a = np.asarray(o, dtype=np.float32).ravel()
    return a[:D] if a.shape[0] >= D else np.pad(a, (0, D - a.shape[0]))


def run_ep(actor, D, rn, seed, iads_kill=True):
    set_seed(seed)
    e = StealthEnv(seed=seed, iads_kill=iads_kill)
    e.iads_enh = True
    e.max_timesteps = 6000
    e.env_rng = np.random.default_rng(seed)
    obs, _ = e.reset(level=1.0, mode='1', radar_number=rn)
    hist = deque([np.full(D, -1.0, dtype=np.float32)] * W, maxlen=W)
    hist.append(pad_obs(obs, D))
    t, lock_f = 0, 0
    while True:
        with torch.no_grad():
            mu_out, _ = actor([list(hist)])
            a = float(mu_out[:, -1, :].squeeze(0).cpu().numpy()[0])
        obs, r, term, trunc, info = e.step(a * 35.0)
        t += 1
        if any(rr.get('lock_state', False) for rr in e.radars if rr['layer'] == 'S'):
            lock_f += 1
        hist.append(pad_obs(obs, D))
        if term or trunc:
            break
    outcome = ('goal_reached' if e.is_goal_reached else
               'shot_down' if e.is_shot_down else
               'out_of_bounds' if e.is_out_of_bounds else 'timeout')
    return outcome, t, lock_f


def load_actor(ckpt_path):
    """从 checkpoint 推断结构并构建 Actor，返回 (actor, obs_dim)"""
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ck['actor_net_state_dict']
    use_gru = any('memory.gru' in k for k in sd)
    use_att = 'cross_attn.q_proj.weight' in sd
    mu_in = sd['mu.weight'].shape[1]
    mem_dim = 128 if use_gru else 256
    state_dim = mu_in - mem_dim
    obs_dim = state_dim + 128
    actor = Actor(obs_dim, torch.nn.Identity(), hidden_dim=256, state_dim=state_dim,
                  radar_token_dim=4, num_radars=32, max_lenth=W,
                  use_att=use_att, use_gru=use_gru).to(dev)
    actor.load_state_dict(sd)
    actor.eval()
    cs = ck.get('curriculum_state', {})
    print(f'loaded {os.path.basename(ckpt_path)} | att={use_att} gru={use_gru} '
          f'state_dim={state_dim} | stage {cs.get("stage")} @ {cs.get("global_step")} frames')
    del ck
    return actor, obs_dim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, required=True, help='checkpoint 路径')
    ap.add_argument('--seeds', type=int, default=30, help='每档评估种子数')
    ap.add_argument('--seed0', type=int, default=1000, help='起始种子')
    ap.add_argument('--diffs', type=str, default='all', help='难度，逗号分隔或 all')
    ap.add_argument('--no-iads', action='store_true', help='关闭 IADS 引导增强')
    ap.add_argument('--out', type=str, default=None, help='结果 JSON 输出路径')
    args = ap.parse_args()

    diffs = list(DIFFS) if args.diffs == 'all' else \
        [d.strip() for d in args.diffs.split(',') if d.strip()]
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    iads_kill = not args.no_iads

    actor, obs_dim = load_actor(args.ckpt)
    res = {}
    t0 = time.time()
    for name in diffs:
        rn = DIFFS[name]
        rows = [run_ep(actor, obs_dim, rn, s, iads_kill) for s in seeds]
        outs = [r[0] for r in rows]
        res[name] = dict(
            success=outs.count('goal_reached'), shot=outs.count('shot_down'),
            oob=outs.count('out_of_bounds'), timeout=outs.count('timeout'),
            n=len(rows),
            mean_steps=float(np.mean([r[1] for r in rows])),
            lock_frames=int(np.sum([r[2] for r in rows])))
        print(f'  {name:8s} 达{res[name]["success"]:3d}/{len(seeds)} '
              f'落{res[name]["shot"]:3d} 界{res[name]["oob"]:3d} '
              f'时{res[name]["timeout"]:3d} | [{time.time()-t0:.0f}s]', flush=True)

    total_n = sum(r['n'] for r in res.values())
    total_succ = sum(r['success'] for r in res.values())
    print(f'\n总体成功率: {total_succ}/{total_n} = {total_succ/total_n*100:.1f}%')

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
