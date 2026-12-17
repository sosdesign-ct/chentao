# -*- coding: utf-8 -*-
"""消融矩阵收敛判定与终局对比
用法：python compare_runs.py [--results-dir results_20261124]

对每个 run 目录：
  1) TB 曲线：episode_reward → 成功代理（reward>2000=到达），滑窗 100 成功率
  2) 收敛判定：末 20% 窗口均值 ≥0.80 且斜率 |slope|<0.005/ep
  3) [best] 固定种子评估分（best_model.pth 里的 best_eval_reward，0-1）
输出：控制台 markdown 表 + compare_results.md
"""
import os, sys, glob, argparse
import numpy as np

RESULTS_DIR = 'results_20261124'
CONV_TH, SLOPE_TH, WIN = 0.80, 0.005, 100


def read_tb_rewards(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    tb = os.path.join(run_dir, 'logs', 'tb')
    if not os.path.isdir(tb):
        return None
    evs = sorted(glob.glob(os.path.join(tb, 'events.out.tfevents*')), key=os.path.getmtime)
    if not evs:
        return None
    try:
        ea = EventAccumulator(evs[-1], size_guidance={'scalars': 0})
        ea.Reload()
        for tag in ('train/episode_reward', 'episode_reward'):
            if tag in ea.Tags().get('scalars', []):
                return np.array([s.value for s in ea.Scalars(tag)])
    except Exception as e:
        print(f'[warn] {run_dir}: TB 读取失败 {e}')
    return None


def read_best(run_dir):
    import torch
    p = os.path.join(run_dir, 'models', 'best_model.pth')
    if not os.path.exists(p):
        return None
    try:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        v = ck.get('best_eval_reward', None)
        cs = ck.get('curriculum_state', {})
        return (None if v in (None, float('-inf')) else float(v), cs.get('global_step'))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default=RESULTS_DIR)
    args = ap.parse_args()
    root = args.results_dir
    if not os.path.isdir(root):
        print(f'无结果目录 {root}'); return

    rows = []
    for run in sorted(os.listdir(root)):
        rd = os.path.join(root, run)
        if not os.path.isdir(rd):
            continue
        rew = read_tb_rewards(rd)
        best = read_best(rd)
        n_ep = len(rew) if rew is not None else 0
        if n_ep < 50:
            rows.append((run, n_ep, '-', '-', '-', best[0] if best else '-'))
            continue
        succ = (rew > 2000).astype(float)
        # 滑窗 100 成功率
        sr = np.array([succ[max(0, i - WIN):i + 1].mean() for i in range(n_ep)])
        tail = sr[int(n_ep * 0.8):]
        tail_mean = float(tail.mean())
        slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) > 5 else 0.0
        converged = (tail_mean >= CONV_TH) and abs(slope) < SLOPE_TH * len(tail)
        rows.append((run, n_ep, f'{tail_mean:.2f}',
                     f'{slope:+.4f}', '是' if converged else '否',
                     f'{best[0]:.2f}@{best[1]//1000}k' if best and best[0] is not None else '-'))

    lines = [
        f'# 消融矩阵对比（{root}，{len(rows)} runs）',
        '',
        '成功代理 = episode_reward > 2000（到达≈3500-4600 / 失败为负）；'
        '收敛 = 末 20% 滑窗成功率 ≥ 0.80 且斜率平坦；best = [best] 固定种子评估分',
        '（2L2M4S+4S 全距各 6 种子均值，0-1，无教师无噪声——终局对比唯一口径）',
        '',
        '| run | 回合数 | 末20%成功率 | 斜率/ep | 收敛 | best 分@步 |',
        '|---|---|---|---|---|---|',
    ]
    for r in rows:
        lines.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    md = '\n'.join(lines)
    print(md)
    with open('compare_results.md', 'w', encoding='utf-8') as f:
        f.write(md + '\n')
    print('\nsaved compare_results.md')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None
    main()
