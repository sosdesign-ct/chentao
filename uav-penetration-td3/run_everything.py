# -*- coding: utf-8 -*-
"""
一站式调度（训练 -> 评估 -> 图表PDF），支持按种子并行
适配 train.py 参数（--max_steps / --max_episodes 等）

用法:
    python run_everything.py                    # 顺序
    python run_everything.py --parallel 3       # 3 种子并行（4090 推荐）
    python run_everything.py --skip_train       # 已训完，只评估+出图
    python run_everything.py --only noteacher   # 只跑消融矩阵中匹配项

# 消融实验矩阵

| # | 配置（CONFIGS 名） | 关掉了什么 | 回答的问题 | 预期现象 |
|---|---|---|---|---|
| 1 | **TD3-Att-GRU-BC**（主方法，全 5 种子） | 无 | 主结果 | 训练前段=教师克隆高分 → 终档退火后靠 RL 突破 |
| 2 | TD3-FULL-noBC | BC 损失 + kickstart（demo 播种与 teacher_mix 保留） | "actor 直接抄动作"通道的贡献 | 起步慢于主方法但教师仍飞 25% 帧，中段追上 |
| 3 | TD3 ablation: no-teacher | demo 注入 + teacher_mix + BC/kickstart 三通道全关 | 教师辅助整体是否必要（**核心消融**） | 纯探索起步、开局惨淡，看最终差距 |
| 4 | TD3 ablation: no-GRU | GRU 记忆通路（保留 att/BC） | 时序记忆的贡献 | 锁定逃逸时序差、抖动大 |
| 5 | TD3 ablation: no-attention | 交叉注意力（保留 GRU/BC） | 威胁聚焦的贡献 | Top-1 注意力跟踪消失、威胁切换迟钝 |
| 6 | TD3 ablation: no-IADS | 环境 IADS 引导增强 | IADS 耦合的环境难度贡献 | 同一策略两个环境评估的差异 |
| 7 | TD3 ablation: no-curriculum | 课程阶梯（第 1 局起直接终档 mix） | 课程的非平稳性是拖累还是助力 | 开局更难、看是否后发反超 |
| 8 | DDPG / SAC / PPO / MLP | 换算法（同骨干同探索、BC/demos 默认开，PPO 自动禁） | 算法横向对比 | 主方法应显著占优 |

**判定收敛与对比**（跑完或中途执行 `python compare_runs.py`）：
- 收敛判据：`success_rate_100` 末 20% 均值 ≥ 0.80 且斜率平坦（脚本自动算）；
- 终局对比：`[best]` 固定种子评估分（2L2M4S+4S 全距各 6 种子、无教师无噪声）——
  这是唯一公平口径；训练 reward 在辅助栈下早早饱和、无信息量。

**预算**：MAX_EPISODES=4000（≈4.4M 帧，历史收敛区间 2.4-4.5M 的上沿）；
单 run 约 7-8h（4090），全矩阵 13 run × 3 并行 ≈ 1.5-2 天。
"""
import os
import sys
import time
import argparse
import subprocess

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["SWANLAB_MODE"] = os.environ.get("SWANLAB_MODE", "disabled")

PY = sys.executable
SEEDS = [42, 7, 2024, 123, 777]   # 5 种子（主方法全跑；消融/基线受 --rest-seeds-n 限制）
# 4000 回合 ≈ 4.4M 帧（历史收敛区间 2.4-4.5M 的上沿）
MAX_EPISODES = 4000
BATCH_SIZE = 256
# 当前 obs 141 口径的结果目录
RESULTS_DIR = 'results_20261124'
# 更新密度、rollout 长度、update_interval 一律走 train.py 默认值
UPDATES_PER_ROLLOUT = 12
ROLLOUT_LEN = 1000

CONFIGS = [
    # ---- 主实验：TD3-Att-GRU（Att+GRU + BC + IADS on），全 5 种子 ----
    # desc 含 att-gru 即判定为主方法，不受 --rest-seeds-n 限制。
    # BC 默认开；关闭用 --no-bc
    (['--algo', 'TD3'], 'TD3-Att-GRU-BC'),
    # ---- 消融（各 1 种子，受 --rest-seeds-n 限制）----
    (['--algo', 'TD3', '--no-bc'], 'TD3-FULL-noBC'),                 # BC 损失+kickstart off
    (['--algo', 'TD3', '--no-teacher'], 'TD3 ablation: no-teacher'),  # 教师三通道全关
    (['--algo', 'TD3', '--no-gru'], 'TD3 ablation: no-GRU'),
    (['--algo', 'TD3', '--no-att'], 'TD3 ablation: no-attention'),
    (['--algo', 'TD3', '--no-iads-kill'], 'TD3 ablation: no-IADS'),
    (['--algo', 'TD3', '--no-curriculum'], 'TD3 ablation: no-curriculum'),
    # ---- 算法基线（同辅助同探索公平对比；PPO 的演示/BC 自动禁用）----
    (['--algo', 'DDPG'], 'DDPG'),
    (['--algo', 'SAC'], 'SAC'),
    (['--algo', 'PPO'], 'PPO'),
    (['--algo', 'MLP', '--no-att', '--no-gru'], 'MLP baseline (reactive-only)'),
]


def is_done(cfg, seed, max_episodes, extra_flags=None, results_dir=RESULTS_DIR):
    """实验是否已训满 max_episodes 回合。extra_flags 支持 --bc / --no-iads-kill
    变体的目录后缀判定。"""
    import glob
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    suffix = ''
    if '--no-att' in cfg: suffix += '-noatt'
    if '--no-gru' in cfg: suffix += '-nogru'
    flags = list(cfg[2:]) + (extra_flags or [])
    if '--bc' in flags: suffix += '-bc'
    if '--no-iads-kill' in flags: suffix += '-noiads'
    algo = cfg[cfg.index('--algo') + 1]
    exp = f'{algo}{suffix}_seed{seed}'
    tb = os.path.join(results_dir, exp, 'logs', 'tb')
    if not os.path.isdir(tb):
        return False
    evs = sorted(glob.glob(os.path.join(tb, 'events.out.tfevents*')),
                 key=os.path.getmtime)
    if not evs:
        return False
    try:
        ea = EventAccumulator(evs[-1], size_guidance={'scalars': 0})
        ea.Reload()
        for tag in ('train/episode_reward', 'episode_reward', 'train/avg_reward_100'):
            if tag in ea.Tags().get('scalars', []):
                return len(ea.Scalars(tag)) >= int(max_episodes)
    except Exception as e:
        print(f'[skip-check] {exp} 读取失败({e})，按未完成处理')
    return False


def train_one(cfg, seed, args, extra_flags=None):
    if is_done(cfg, seed, args.max_episodes, extra_flags, args.results_dir):
        print(f'[{time.strftime("%H:%M:%S")}] SKIP seed {seed}（已训满）', flush=True)
        return True
    # 命令只传 seed/max_episodes/batch_size/results_dir，更新密度等走 train.py 默认
    cmd = [PY, '-X', 'utf8', '-u', 'train.py', '--no-autoeval'] + cfg + [
           '--seed', str(seed),
           '--max_episodes', str(int(args.max_episodes)),
           '--batch_size', str(int(args.batch_size)),
           '--results-dir', str(args.results_dir)]
    desc = f'{cfg[-1] if len(cfg) > 2 else cfg[1]} seed {seed}'
    print(f'[{time.strftime("%H:%M:%S")}] $ {" ".join(cmd)}', flush=True)
    t0 = time.time()
    ret = subprocess.call(cmd)
    print(f'[{time.strftime("%H:%M:%S")}] {desc}: {"OK" if ret == 0 else f"FAILED(exit={ret})"} '
          f'({(time.time()-t0)/60:.1f} min)', flush=True)
    return ret == 0


def build_tasks(seeds, args):
    """构建 (seed, CONFIGS 下标) 任务列表——应用 --only 与 rest 种子过滤。
    rest 语义：--rest-seeds 显式列表优先；否则 --rest-seeds-n 取全局种子的
    前 N 粒。主方法（att-gru）始终全种子。"""
    keys = [k.strip().lower() for k in (getattr(args, 'only', '') or '').split(',') if k.strip()]
    cfg_ids = [(i, cfg, desc) for i, (cfg, desc) in enumerate(CONFIGS)
               if not keys or any(k in (' '.join(cfg) + ' ' + desc).lower() for k in keys)]
    if keys:
        print(f'[only] 关键字 {keys}：命中 {len(cfg_ids)}/{len(CONFIGS)} 个配置', flush=True)
        for _, cfg, desc in cfg_ids:
            print(f'[only]   - {" ".join(cfg)}  ({desc})', flush=True)
    g_seeds = getattr(args, 'global_seeds', None) or list(seeds)
    rs = getattr(args, 'rest_seeds', None)
    if rs:
        rest_set = set(rs)
        src = f'--rest-seeds {sorted(rest_set)}'
    else:
        n = getattr(args, 'rest_seeds_n', 0) or 0
        rest_set = set(g_seeds[:n]) if n > 0 else None
        src = f'前 {n} 粒 {sorted(rest_set)}' if rest_set else ''
    if rest_set is not None:
        print(f'[rest] 主方法全种子 {list(seeds)}；其余配置仅 {src}', flush=True)
    tasks = []
    # 1. 基线任务（无额外 flag）
    for seed in seeds:
        for i, cfg, desc in cfg_ids:
            if rest_set is not None and 'att-gru' not in desc.lower() and seed not in rest_set:
                continue
            tasks.append((seed, i, []))
    # 2. BC 变体（主方法 only，加 --bc）
    bc_list = getattr(args, 'bc_seeds', None) or []
    for seed in bc_list:
        for i, cfg, desc in cfg_ids:
            if 'att-gru' in desc.lower():
                tasks.append((seed, i, ['--bc']))
    noiads_list = getattr(args, 'noiads_seeds', None) or []
    for seed in noiads_list:
        for i, cfg, desc in cfg_ids:
            if 'att-gru' in desc.lower():
                tasks.append((seed, i, ['--no-iads-kill']))
    if bc_list or noiads_list:
        print(f'[variant] +BC×{len(bc_list)}种子 +noIADS×{len(noiads_list)}种子', flush=True)
    return tasks


def run_task_list(task_specs, args):
    """worker 执行 "seed:cfg下标:flagid" 任务列表（flagid=0 无/1 bc/2 noiads）"""
    FLAG_MAP = {0: [], 1: ['--bc'], 2: ['--no-iads-kill']}
    for spec in task_specs:
        parts = spec.split(':')
        seed_s, idx_s = parts[0], parts[1]
        fid = int(parts[2]) if len(parts) > 2 else 0
        cfg, desc = CONFIGS[int(idx_s)]
        extra = FLAG_MAP.get(fid, [])
        tag = ' (+BC)' if fid == 1 else ' (+noIADS)' if fid == 2 else ''
        print(f'\n########## {desc}{tag} seed {seed_s} ##########', flush=True)
        train_one(cfg, int(seed_s), args, extra_flags=extra)


def train_seed_loop(seeds, args):
    # 兼容 --worker --seeds 直调
    args.worker_tasks = None
    for seed, idx, extra in build_tasks(seeds, args):
        cfg, desc = CONFIGS[idx]
        tag = ' (+BC)' if '--bc' in extra else ' (+noIADS)' if '--no-iads-kill' in extra else ''
        print(f'\n########## {desc}{tag} seed {seed} ##########', flush=True)
        train_one(cfg, seed, args, extra_flags=extra)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--only', type=str, default='',
                        help='只跑匹配的配置：逗号分隔关键字子串匹配，如 "td3"（TD3 全家）/"att-gru"（仅 full）/"algo td3,ddpg"')
    parser.add_argument('--rest-seeds', type=int, nargs='+', default=None,
                        help='非主方法（非 TD3-Att-GRU）只跑这几粒种子（显式，与顺序无关）。例：--rest-seeds 123 777')
    parser.add_argument('--rest-seeds-n', type=int, default=0,
                        help='(旧)非主方法只跑 --seeds 的前 N 粒；0=全部。--rest-seeds 优先')
    parser.add_argument('--global-seeds', type=int, nargs='+', default=None,
                        help='(内部)worker 传全局种子表，保证 rest-seeds-n 判定一致')
    parser.add_argument('--max_episodes', type=float, default=MAX_EPISODES)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--results-dir', dest='results_dir', type=str, default=RESULTS_DIR,
                        help='结果根目录（默认 results_20261124）')
    parser.add_argument('--bc-seeds', dest='bc_seeds', type=int, nargs='+', default=None,
                        help='主方法这些种子加 --bc（额外任务，不影响基线）')
    parser.add_argument('--noiads-seeds', dest='noiads_seeds', type=int, nargs='+', default=None,
                        help='主方法这些种子加 --no-iads-kill（额外任务）')
    parser.add_argument('--parallel', type=int, default=1)
    parser.add_argument('--skip_train', action='store_true')
    parser.add_argument('--worker', action='store_true', help='(内部)子进程 worker 模式')
    parser.add_argument('--worker-tasks', type=str, nargs='+', default=None,
                        help='(内部)worker 任务表："seed:cfg下标" 列表')
    args = parser.parse_args()

    # worker 模式：优先任务表，否则种子表
    if args.worker:
        if args.worker_tasks:
            run_task_list(args.worker_tasks, args)
        else:
            train_seed_loop(args.seeds, args)
        return

    if not args.skip_train:
        tasks = build_tasks(args.seeds, args)
        # 任务编码 "seed:cfg下标:flagid"（flagid: 0=无, 1=bc, 2=noiads）
        def fid(extra):
            if '--bc' in extra: return 1
            if '--no-iads-kill' in extra: return 2
            return 0
        specs = [f'{s}:{i}:{fid(e)}' for s, i, e in tasks]
        print(f'[tasks] 共 {len(tasks)} 个运行：{specs}', flush=True)
        n = min(args.parallel, len(tasks)) if tasks else 0
        if n > 1:
            # 任务级 round-robin（跨步长切分），保证各 worker 负载均衡
            groups = [specs[i::n] for i in range(n)]
            for gi, g in enumerate(groups):
                print(f'[tasks] worker{gi+1}: {len(g)} 个 {g}', flush=True)
            procs = []
            for gi, group in enumerate(groups):
                log = open(f'run_worker{gi+1}_task{gi+1}.log', 'w', encoding='utf-8')
                cmd = [PY, '-X', 'utf8', os.path.abspath(__file__),
                       '--worker', '--worker-tasks', *group,
                       '--max_episodes', str(int(args.max_episodes)),
                       '--batch_size', str(int(args.batch_size)),
                       '--results-dir', str(args.results_dir)]
                procs.append((group, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
            for group, p in procs:
                p.wait()
                print(f'[worker {group}] 退出码 {p.returncode}', flush=True)
        elif tasks:
            run_task_list(specs, args)
    else:
        print('[skip] 训练')

    print(f'\n训练完成。')


if __name__ == '__main__':
    main()
