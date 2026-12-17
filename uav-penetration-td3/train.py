import numpy as np
import torch
import os
import json
import argparse
import time
import subprocess
from collections import deque, namedtuple
import random
from logger import Logger
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from environment import StealthEnv as DroneEnv
from datetime import datetime
from tqdm.auto import tqdm
from normalization import StateNormalizer
from torch.serialization import add_safe_globals
t = datetime.now().strftime("%Y%m%d_%H%M")
add_safe_globals([np.core.multiarray.scalar, np.ndarray])
import os
os.makedirs('frames', exist_ok=True)
# --- 经验元组定义 ---
# 为支持 GRU 序列输入，观测按帧堆叠后存储
Experience = namedtuple('Experience', [
    'state',      # 堆叠后的观测 (radar_stack, state_stack)
    'action',           # 执行的动作
    'reward',           # 获得的奖励
    'next_state', # 下一个堆叠后的观测
    'done',             # 是否结束
    'h_in',          # 预热标志 (仅在GRU时使用)
    'h_out'          # 预热结束标志 (仅在GRU时使用)
])

# 火控先行课程：S 部数 0→2→3→4 递增（前段纯几何绕行），后两档加 L/M 组成
# 完整 IADS；横向锯齿布局，齿带中心固定 y=150；density 全 1.0（radar_number 即实际数量）。
radar_number = [(0,0,0),    # stage 0：零雷达——纯导航（学会朝目标飞，拿进度/方向奖）
                (0,0,2),    # stage 1：2 部 S（无 IADS）——学穿缝基础
                (0,0,3),    # stage 2：3 部 S（无 IADS）——zigzag 门间调姿
                (0,0,4),    # stage 3：4 部 S 横向锯齿全量——纯几何 weaving
                (1,1,4),    # stage 4：+1L+1M——预警/搜索加入（IADS 引导链起步）
                (2,2,4),    # stage 5：+2L+2M——完整 IADS 形态
                'mix']      # stage 6（终档）：每局随机抽 stage 0-5 的
                            # 配置（雷达数+出生带+步上限）——技能保鲜+泛化
# 起点带（目标相对距离 km）：无 L/M 档贴 S 墙前出生，提高入口决策密度；
# 带 L/M 档保持论文全距（L 引导链需完整航程建立置信度）。
start_bands = [(90, 130),     # stage 0：零雷达——纯导航速通（470-760 步/局）
               (230, 270),    # stage 1：2 部——D=70 墙前 25-65km 进场
               (230, 270),    # stage 2：3 部——同近距
               (230, 270),    # stage 3：4 部锯齿全量（墙 x≈256-424）
               (363, 380),    # stage 4：+1L1M——全距（L 引导需完整航程建 conf）
               (365, 385),    # stage 5：+2L2M——完整形态（论文评估口径）
               (365, 385)]    # stage 6：mix 占位（实际用抽中档的带）
# 1. 参数
N = int(360 /5)           # 雷达点数
WINDOW_LEN = 8           # 时间滑窗长度：压缩序列计算量，聚焦近期时间线
OBS_DIM    = 13 + 32 * 4   # [state 13][radar 32×4=128] = 141（state 末尾 2 维=边界余量，分段归一）

# ---- 特权演示规划（仅用于生成演示数据） ----
# 合法性：特权信息只出现在造数据侧（demonstration-seeded RL 标准做法），
# 演示帧观测仍是同一 POMDP 流；保证缓冲区从首轮更新起就含成功回报。
def _bfs_safe_path(env, pad=40.0, G=2.5):
    """存在性检查式 BFS：找全程 pd<P_LOCK 的安全路径点列（世界坐标）。
    网格每格判"是否存在航向使 6 部 S 的 pd 全部 < P_lock"（安全格），
    BFS 8-连通找 起点→目标 的安全通道。返回 [(x,y)...] 或 None（无安全通道）。"""
    s_rad = [r for r in env.radars if r['layer'] == 'S']
    if not s_rad:
        return None
    # 击杀判据：持续 pd≥起锁门限才建立跟踪并累计 lock_timer，pd<门限永不击杀；
    # 安全线直接取 P_lock——规划出的路径必然不起锁，偏保守只会绕远不致命
    P_SURV = 0.74
    P_LOCK = P_SURV
    start = np.asarray(env.plane_state[:2], dtype=float)
    goal = np.asarray(env.goal_pos, dtype=float)
    xs = [start[0], goal[0]] + [r['pos'][0] for r in s_rad]
    ys = [start[1], goal[1]] + [r['pos'][1] for r in s_rad]
    x0, x1 = min(xs) - pad, max(xs) + pad
    y0, y1 = min(ys) - pad, max(ys) + pad
    nx = int((x1 - x0) / G) + 1
    ny = int((y1 - y0) / G) + 1
    heads = np.arange(0.0, 2 * np.pi, np.deg2rad(10.0))
    rcs = env._get_rcs
    snr = getattr(env, '_StealthEnv__get_snr')
    pd1 = env.pd_swerling1
    h = float(env.plane_height)
    dt = float(env.dt)
    # IADS 引导上界：存在 L/M 且 iads_kill=True 时，S 的有效 pd 最多
    # +（1−pd)·0.09（与环境 _layer_pd_vectorized 同式）；不建模会误判
    # 裸 pd 合法的缝隙
    has_iads = (bool(getattr(env, 'iads_kill', True))
                and any(r['layer'] in ('L', 'M') for r in env.radars))

    def _pd(radar, pos, head):
        vec = radar['pos'] - pos
        dist = max(np.hypot(np.linalg.norm(vec), h), 1e-3)
        az = np.arctan2(vec[1], vec[0])
        asp = np.arctan2(np.sin(az - head), np.cos(az - head))
        elev = np.arcsin(h / dist)
        sigma = rcs(asp, elev, 0.0)
        s_db = snr(radar, pos, sigma)
        # 与环境同式：S 层 20ms 驻留（prf×0.02）、M/L 长驻留（prf×dt 截顶 60），
        # 非相干积累 √N（5·log10 N）
        if radar['layer'] == 'S':
            n = min(radar['radar_param'].get('prf', 100.0) * 0.02, 100.0)
        else:
            n = min(radar['radar_param'].get('prf', 100.0) * dt, 60.0)
        s_db += 5.0 * np.log10(n)
        p = pd1(s_db, 1e-6)
        if has_iads and radar['layer'] == 'S':
            p += (1.0 - p) * 0.09
        return p

    safe = np.zeros((nx, ny), dtype=bool)
    for ix in range(nx):
        px = x0 + ix * G
        for iy in range(ny):
            pos = np.array([px, y0 + iy * G])
            m = 2.0
            for hd in heads:
                mm = max(_pd(r, pos, hd) for r in s_rad)
                if mm < m:
                    m = mm
                if m < P_LOCK:
                    break
            safe[ix, iy] = m < P_LOCK

    si = int(round((start[0] - x0) / G)); sj = int(round((start[1] - y0) / G))
    gi = int(round((goal[0] - x0) / G));  gj = int(round((goal[1] - y0) / G))
    if not (safe[si, sj] and safe[gi, gj]):
        return None

    # 沿路径航向判安全：扩展 A→B 边时用边方向航向在边中点判 pd（贴鼻锥
    # 斜切在实际飞行中呈侧舷角，侧向 RCS 小但近距离致命）；近 100km 快速
    # 跳过远处雷达。sweep 覆盖 hd±90°、30° 步长——控制器过弯时鼻锥扫过
    # 舷角区间，需防转弯瞬态侧对起锁。
    def edge_ok(ix0, iy0, ix1, iy1):
        pm_x = x0 + 0.5 * (ix0 + ix1) * G
        pm_y = y0 + 0.5 * (iy0 + iy1) * G
        hd = np.arctan2(iy1 - iy0, ix1 - ix0)
        pm = np.array([pm_x, pm_y])
        for r in s_rad:
            rp = r['pos']
            if abs(pm_x - rp[0]) > 100.0 or abs(pm_y - rp[1]) > 100.0:
                continue
            for d_hd in (-np.pi/2, -np.pi/3, -np.pi/6, 0.0,
                         np.pi/6, np.pi/3, np.pi/2):
                if _pd(r, pm, hd + d_hd) >= P_LOCK:
                    return False
        return True

    from collections import deque
    q = deque([(si, sj)])
    came = np.full((nx, ny, 2), -1, dtype=int)
    came[si, sj] = (si, sj)
    found = False
    while q:
        cx, cy = q.popleft()
        if (cx, cy) == (gi, gj):
            found = True
            break
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                n2x, n2y = cx + dx, cy + dy
                if 0 <= n2x < nx and 0 <= n2y < ny and safe[n2x, n2y] and came[n2x, n2y, 0] < 0:
                    if not edge_ok(cx, cy, n2x, n2y):
                        continue
                    came[n2x, n2y] = (cx, cy)
                    q.append((n2x, n2y))
    if not found:
        return None
    path = []
    cur = (gi, gj)
    while cur != (si, sj):
        path.append(cur)
        cur = tuple(came[cur[0], cur[1]])
    path.append((si, sj))
    path = path[::-1]
    pts = [np.array([x0 + ix * G, y0 + iy * G], dtype=float) for ix, iy in path]
    return pts

def _plan_demo_waypoints_legacy(env, min_gap_km=52.0, clear_margin_km=26.0):
    """S 环相邻雷达对的缺口中点 → 绕行代价最小的作中间航点，再指向目标。
    min_gap_km：两 S 雷达至少相距该值，包络间才可能有真缺口；找不到分离
    对时退化为全部相邻对。clear_margin_km：start→航点 与 航点→目标 两段
    到所有 S 雷达的最小距离要求（包络 22km + 余量），不足者重罚。"""
    goal = np.asarray(env.goal_pos, dtype=float)
    start = np.asarray(env.plane_state[:2], dtype=float)
    s_pos = [np.asarray(r['pos'], dtype=float) for r in env.radars if r['layer'] == 'S']
    if len(s_pos) < 2:
        return [goal]
    obs_arr = np.stack(s_pos)

    def _seg_clear(p0, p1):
        d = p1 - p0
        L2 = float(d @ d) or 1e-9
        ts = np.clip(((obs_arr - p0) @ d) / L2, 0.0, 1.0)
        proj = p0[None, :] + ts[:, None] * d[None, :]
        return float(np.min(np.linalg.norm(obs_arr - proj, axis=1)))

    ang = sorted(s_pos, key=lambda p: np.arctan2(p[1] - goal[1], p[0] - goal[0]))
    pairs = list(zip(ang[:-1], ang[1:])) + [(ang[-1], ang[0])]   # 含环回对
    sep = [(a, b) for a, b in pairs if np.linalg.norm(a - b) >= min_gap_km] or pairs
    direct = np.linalg.norm(goal - start)
    best, best_cost = goal, np.inf
    for a, b in sep:
        mid = (a + b) / 2.0
        detour = np.linalg.norm(mid - start) + np.linalg.norm(goal - mid) - direct
        clear = min(_seg_clear(start, mid), _seg_clear(mid, goal))
        cost = detour + max(0.0, clear_margin_km - clear) * 5.0   # 净空不足重罚
        if cost < best_cost:
            best, best_cost = mid, cost
    return [best, goal]

def plan_demo_waypoints(env, min_gap_km=52.0, clear_margin_km=26.0, wp_spacing_km=12.0):
    """BFS 安全路径优先：找到全程 pd<P_lock 的安全通道 → 抽稀为航点序列；
    找不到时回退缺口逻辑。"""
    pts = _bfs_safe_path(env)
    if pts is None:
        return _plan_demo_waypoints_legacy(env, min_gap_km, clear_margin_km)
    wps = []
    last = None
    for p in pts:
        # 4km 抽稀：粗折线在犬牙门会把绕行弯切掉
        if last is None or np.linalg.norm(p - last) >= 4.0:
            wps.append(p)
            last = p
    if len(wps) < 2 or np.linalg.norm(np.asarray(wps[-1]) - env.goal_pos) > 5.0:
        wps.append(np.asarray(env.goal_pos, dtype=float))
    return wps

def demo_action(env, wps, switch_km=8.0, gain=2.5):
    """航点跟随控制器：航向误差 → 归一化横向加速度 ∈ [-1,1]（与动作空间同口径）。
    进入切换半径后弹出已过航点；列表空时直指目标。"""
    p = np.asarray(env.plane_state[:2], dtype=float)
    psi = float(env.plane_state[2])
    wp = np.asarray(wps[0], dtype=float)
    if np.linalg.norm(wp - p) < switch_km and len(wps) > 1:
        wps.pop(0)
        wp = np.asarray(wps[0], dtype=float)
    des = np.arctan2(wp[1] - p[1], wp[0] - p[0])
    err = (des - psi + np.pi) % (2 * np.pi) - np.pi
    return float(np.clip(gain * err / np.pi, -1.0, 1.0))

def tailon_demo_action(env):
    """尾对教师（demo 动作源）：朝目标直飞；被任一 S 锁定时满舵把
    锁定源转到尾后（尾向 σ 崩塌 + 拉开距离，且尾对牙≈面向目标，不牺牲进度）。
    返回归一化动作 ∈ [-1,1]，与 demo_action 同口径。"""
    own = np.asarray(env.plane_state[:2], dtype=float)
    goal = np.asarray(env.goal_pos[:2], dtype=float)
    locked = [r for r in env.radars if r['layer'] == 'S' and r.get('lock_state', False)]
    if locked:
        rp = np.asarray(locked[0]['pos'], dtype=float)
        des = np.arctan2(rp[1] - own[1], rp[0] - own[0]) + np.pi   # 背对锁定源
        gain = 2.5
    else:
        des = np.arctan2(goal[1] - own[1], goal[0] - own[0])
        gain = 1.5
    psi = float(env.plane_state[2])
    err = (des - psi + np.pi) % (2 * np.pi) - np.pi
    omega = np.clip(gain * err, -0.206, 0.206)
    return float(np.clip(omega * 170.0, -35.0, 35.0) / 35.0)

def _pad_obs_v7(o):
    """观测补零/截断到 OBS_DIM（与 _train_episode 内 _pad_obs 同口径，模块级
    供 generate_demos 使用）"""
    a = np.asarray(o, dtype=np.float32).ravel()
    if a.shape[0] >= OBS_DIM:
        return a[:OBS_DIM]
    return np.pad(a, (0, OBS_DIM - a.shape[0]), 'constant', constant_values=0)

# ---- 训练闸门 ----

def set_seed(seed):
    """设置全局随机种子"""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 关闭确定性 cuDNN、开 benchmark 提速；代价是跨 run 不再位级可复现（种子仍固定）
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

class Config:
    def __init__(self, mode='train'):
        self.mode = mode
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42
        self.N = 360 / 5
        self.num_actions = 7
        self.latest_lenth = 2e4
        # --- 核心实验控制参数 ---
        self.network_arch = 'FiLM'            # 雷达信号调制方式: 'film'|'hpe'|'mlp'|'none'
        self.replay_strategy = 'AER_PER'     # 经验回放策略: 'Uniform', 'PER', 'AER_PER'
        self.use_att = False                 # 是否在网络中使用注意力机制 (推荐为True)
        self.use_gru = False                  # 是否在网络中使用GRU记忆模块 (推荐为True)
        # 动态生成实验名称和路径
        self.experiment_name = f"{'DDPG'}_seed{self.seed}"
        self.current_script_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_dir = os.path.join(self.current_script_dir, "results", self.experiment_name)
        self.clip_mode = 'inf'

        # --- 4. 动作参数 (Action Parameters) ---
        self.actions = np.linspace(-35, 35, self.num_actions)
        self.env=DroneEnv()
        self.train_seeds = [
    6814, 3292, 8741,  917, 5620, 4306, 2953, 7888,  271, 6356,
    5109, 1537, 2468, 9901, 4043, 7215,  589, 8374, 3629,  148,
    4732, 8195,  334, 6507, 2894, 9058, 5371, 1236, 7489, 2150,
    6827, 3945,  863, 5062, 9417, 2780, 6134,  455, 7593, 3201,
    1976, 8842, 4298, 7365,  512, 6549, 3810,  247, 9186, 5703,
    8024, 1357, 4936, 7661,  289, 6089, 3502, 9745,  631, 5188,
    2834, 7496,  105, 8607, 4221, 6378, 3095,  754, 5412, 8950,
    2186, 7039, 4647,  938, 6725, 5861, 3142,  479, 9273, 1580,
    8396, 2605, 7154,  396, 6028, 3789, 9451, 5340,  182, 8673,
    4529, 7916, 2387,  643, 9802, 5164, 3620, 7095,  814, 4257
]
        self.course_dict=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]   # 密度全 1.0——radar_number 即实际数量（七档课程）

        # --- 7. SAC算法超参数 (SAC Hyperparameters) ---
        self.sac_params = {
            'gamma': 0.999,              # 长航程信用分配：0.999^2300≈0.10，终端奖惩在绕行路径上仍可见
            'tau': 0.005,                # 目标网络软更新系数 (更稳定)
            'a_learning_rate': 2e-4,       # actor学习率 (折中剂量：1e-4 过度减速导致跟踪技能迟迟不
                                           #  成型；2e-4 兼顾速度与 noise0.3/delay3 的保护)
            'c_learning_rate': 1e-3,       # critic学习率 (标准SAC值)
            'learning_rate': 3e-4,         # 通用学习率（SAC/DDPG 的 actor+critic 共用；CLI --lr 覆盖）
            'min_a_lr': 1e-5,              # 最小actor学习率
            'min_c_lr': 1e-4,              # 最小critic学习率
            'hidden_dim': 256,           # 隐藏层维度
            'gru_hidden_dim': 256,       # GRU的隐藏维度
            'buffer_size': 3500000,      # 经验回放缓冲区大小
            'batch_size': 256,           # 批次大小
            'per_alpha': 0.6,            # PER的alpha参数
            'per_beta_initial': 0.4,     # PER的beta初始值（退火起点）
            'per_beta_steps': 60000,     # β 退火步数（更新口径），≈3M 环境步处打满
            'per_beta_max': 0.6,        # β 封顶 0.6：保留高优先级样本 25% 有效梯度，PER 优势仍在
            'soft_update_freq': 5,        # 软更新频率 (每多少步更新一次目标网络)
            'actor_delay_steps':0,       # critic 预热步数（0=不延迟）；演示帧预热期入池，critic 开局即见成功回报
            'policy_noise': 0.3,            # 目标平滑噪声（压制 critic 过估计循环）
            'noise_clip': 0.5,              # 噪声裁剪
            'policy_delay':1,          # 不延后 actor 更新：双 critic+目标平滑+双线性Q头+梯度裁剪已够稳定
            'start_steps': 8000,            # 噪声退火长度（按更新次数）：8000 更新 ≈ 40 万帧归零
            'target_entropy':1         #交叉熵系数
        }

        # --- 8. 训练流程参数 (Training Process Parameters) ---
        self.train_params = {
            'max_episodes': 1500,       # 最大训练回合数（主停止条件；1500=1000未平台+50%预算）
            'max_steps': 10000000,        # 总步数上限（10M，防初期Timeout回合耗尽预算）
            'max_steps_per_episode': 6000, # 单局步数上限（与 env.max_timesteps 对齐，留失败余量）
            'save_interval': 100000,        # 定期存档间隔（环境步；同时触发 [best] 择优评估）
            'soft_update_freq': 1,        # 软更新频率 (每多少步更新一次目标网络)
            'start_steps': 10000,         # 初始随机探索步数
            'num_stacked_frames': 1,     # GRU模式下，用于帧堆叠的帧数
            'sequence_length': 32,       # GRU模式下，序列回放的序列长度
            'burn_in_length': 4,         # GRU模式下，序列回放的预热长度
            'early_stop_patience': 100,    # 早停耐心
            'WINDOW_LEN': WINDOW_LEN,               # 滑窗长度
            # 课程学习相关参数
            'use_curriculum_learning': True,
            'rollout_len': 1000,          # 每段长度
            'updates_per_rollout': 12,  # 每段更新次数：12×256/1000 ≈ 3 样本/帧
            'min_memory_for_train': 50, # 最少经验条数（同段长即可）
            'update_interval': 1       # 段写完后立即更新（可加大）
        }
        self.success_threshold = 0.8

        self.algo = 'DDPG'

    def update_from_args(self, args):
        """用命令行参数更新配置"""
        if args.arch: self.network_arch = args.arch
        if args.replay: self.replay_strategy = args.replay
        if args.gru: self.use_gru = args.gru
        if args.seed: self.seed = args.seed
        if args.att:self.use_att = args.att
        # 结构消融开关（--no-att / --no-gru）
        if getattr(args, 'no_att', False): self.use_att = False
        if getattr(args, 'no_gru', False): self.use_gru = False
        if args.batch_size: self.sac_params['batch_size'] = args.batch_size
        if args.algo: self.algo = args.algo  
        if args.learning_rate: self.sac_params['learning_rate'] = args.learning_rate
        if args.max_episodes:self.train_params['max_episodes'] = args.max_episodes
        if args.max_episodes:self.train_params['max_steps'] = args.max_steps
        if self.use_gru:
            self.train_params['num_stacked_frames'] = 1  # GRU模式下不使用帧堆叠 
        if args.update_interval:self.train_params['update_interval']=args.update_interval
        if args.num_actions:self.num_actions = args.num_actions
        if args.clip_mode:self.clip_mode = args.clip_mode
        if args.start_steps:self.train_params['start_steps'] = args.start_steps
        if args.rollout_len:self.train_params['rollout_len'] = args.rollout_len
        if args.updates_per_rollout:self.train_params['updates_per_rollout'] = args.updates_per_rollout
        if getattr(args, 'eval_only', False): self.train_params['eval_only'] = True
        if getattr(args, 'ckpt', None): self.train_params['ckpt'] = args.ckpt
        if getattr(args, 'no_autoeval', False): self.train_params['no_autoeval'] = True


        # 实验名：算法 + 种子 + 消融标记（多种子/消融并行时目录必须隔离，防覆盖与误续训）
        suffix = ''
        if getattr(args, 'no_att', False): suffix += '-noatt'
        if getattr(args, 'no_gru', False): suffix += '-nogru'
        if getattr(args, 'no_iads_kill', False): suffix += '-noiads'   # IADS 消融隔离
        if getattr(args, 'no_teacher', False): suffix += '-noteacher'  # 教师消融隔离
        if getattr(args, 'no_curriculum', False): suffix += '-nocurr'  # 课程消融隔离
        # -bc 后缀：no_teacher 已隐含 BC 关（bc_lambda=0），再加 -bc 会自相矛盾
        if getattr(args, 'bc', False) and not getattr(args, 'no_teacher', False):
            suffix += '-bc'                                           # BC 开关隔离
        self.experiment_name = f"{self.algo}{suffix}_seed{self.seed}"
        # 结果目录命令行可配（按观测维度新起目录，避免误 resume 旧口径 checkpoint）
        _rdir = getattr(args, 'results_dir', None) or 'results_20261124'
        self.base_dir = os.path.join(self.current_script_dir, _rdir, self.experiment_name)
        self.train_params['model_dir'] = os.path.join(self.base_dir, 'models')
        self.train_params['log_dir'] = os.path.join(self.base_dir, 'logs')


    def update(self, params_dict):
        """
        更新配置参数
        Args:
            params_dict: 包含需要更新的参数的字典
        """
        for key, value in params_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"Warning: Parameter {key} not found in config")

    @property
    def is_training(self):
        """判断是否为训练模式"""
        return self.mode == 'train'


class CurriculumScheduler:
    """
    课程升档：每档最低集数或步数兜底任一过线即升档；
    success_window 仅统计最近 50 回合成功率（日志用）。
    """
    def __init__(self):
        # 时间兜底边界（升档的最晚时刻），仅防极端卡死；正常升档由每档最低集数触发。
        self.fallback_boundaries = [
            0,
            200_000,     # stage 0 → 1 最晚 20 万步（stage0 ~650 步/集，50 集 ≈3.3 万步）
            500_000,     # stage 1 → 2 最晚 50 万步
            1_000_000,   # stage 2 → 3 最晚 100 万步
            1_600_000,   # stage 3 → 4 最晚 160 万步
            2_300_000,   # stage 4 → 5 最晚 230 万步
            2_800_000,   # stage 5 → 6 最晚 280 万步
            3_200_000,   # 末位占位（stage 6 为最终档不升）
        ]
        # boundaries 8 项支持 0→6 共 7 次升档判定（boundaries[stage+1]）
        self.max_stage = len(self.fallback_boundaries) - 2  # = 6（最终档=混合）
        self.global_step = 0
        self.success_window = deque(maxlen=50)   # 最近 50 回合是否到达
        self.success_threshold = 0.45            # 防随机命中虚高成功率
        # 每档最低集数：stage 0 五十集、1-5 各 150；总预算 800 集升完 6 档，终档留 200 集。
        self.min_episodes_per_stage = {0: 50, 1: 150, 2: 150, 3: 150, 4: 150, 5: 150}
        self._stage = 0
        self._episodes_at_stage = 0

    def step(self, n=1):
        """训练循环里每步调用一次（或每 n 步调用一次）"""
        self.global_step += n

    def report_episode(self, success):
        """每回合结束上报是否到达，驱动升档判定"""
        self.success_window.append(bool(success))
        self._episodes_at_stage += 1
        if self._stage >= self.max_stage:
            return
        # 升档 = 集数≥档预算 或 步数≥兜底边界，任一过线即升（OR 兜底）；
        # success_window 仅作日志统计。
        _min_eps = self.min_episodes_per_stage.get(self._stage, 150)
        time_up = (self._episodes_at_stage >= _min_eps
                   or self.global_step >= self.fallback_boundaries[self._stage + 1])
        if time_up:
            self._stage += 1
            self._episodes_at_stage = 0

    @property
    def stage(self) -> int:
        """返回当前 stage (0/1/2/3)"""
        return self._stage

    def state_dict(self):
        return {"global_step": self.global_step,
                "stage": self._stage,
                "episodes_at_stage": self._episodes_at_stage,
                "success_window": list(self.success_window)}

    def load_state_dict(self, state):
        self.global_step = state.get("global_step", 0)
        self._stage = state.get("stage", 0)
        self._episodes_at_stage = state.get("episodes_at_stage", 0)
        self.success_window.clear()
        self.success_window.extend(state.get("success_window", []))


class Trainer:
    """训练管理器"""
    def __init__(self, config):
        self.config = config
        self.device = config.device
        self.use_gru = config.use_gru
        self.use_att = config.use_att
        self.env = DroneEnv(seed=config.seed,
                            iads_kill=getattr(config, 'iads_kill', None))
        self.N = self.env.N
        self.algo = config.algo
        self.curriculum_scheduler = CurriculumScheduler()
        # self.eval_env = EvalEnv(config)
        # self.eval_scenarios = self.eval_env.eval_scenarios
        set_seed(config.seed)
        # --- 动态导入Agent ---
        try:
            # 构建agent模块名，例如 "agents.agent_film"
            agent_module_name = f"agent"
            # agent_module_name = f"agent_{config.network_arch.lower()}"

            agent_module_name += "_gru"

            # 动态导入模块
            import importlib
            # agent_module = importlib.import_module(agent_module_name)
            # 从模块中获取SAC类
            if self.algo == 'DDPG':
                from agent_ddpg import DDPG
                self.agent = DDPG(config, self.env)
            elif self.algo == 'SAC':
                from agent_sac import SAC
                self.agent = SAC(config, self.env)
            elif self.algo == 'PPO':
                from agent_ppo import PPO
                self.agent = PPO(config, self.env)
            elif self.algo == 'TD3':
                from agent_td3 import TD3
                self.agent = TD3(config, self.env)
            elif self.algo == 'MLP':
                from td3 import TD3
                self.agent = TD3(config, self.env)
            # elif self.algo == 'DQN':
            #     from dqn import DQN
            #     self.agent = DQN(config,self.env)
            print(f"[*] Dynamically loaded Agent from: {self.algo}")

        except (ImportError, AttributeError, FileNotFoundError) as e:
            print(f"FATAL: Could not load the agent. Error: {e}")
            print("Please ensure your agent files (e.g., 'agent_film.py') and their D3QN classes are correctly defined.")
            exit(1)

        self.logger = Logger(config)

        self.total_steps = 0
        self.current_episode = 1
        self.best_eval_reward = float('-inf')

        self.level = 1.0  # 初始难度
        # max_steps      = self.config.train_params['max_steps']
        max_episode = self.config.train_params['max_episodes']
        self.model_dir = config.train_params['model_dir']
        self.log_dir = config.train_params['log_dir']
        self.eval_dir = os.path.join(self.log_dir, 'eval')
        self.plot_dir = os.path.join(self.log_dir, 'plots')
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.eval_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)
        self.pbar = tqdm(total=max_episode, desc="Training", unit="episodes", initial=self.current_episode)
        print(f"[*] Experiment: {config.algo}")
        # print(f"[*] Results will be saved in: {config.base_dir}")
        self.update_steps = 0
        self.latest_model_path = os.path.join(self.model_dir, 'latest_model.pth')
        self.best_model_path = os.path.join(self.model_dir, 'best_model.pth')

        if os.path.exists(self.latest_model_path):
            self.load_checkpoint(self.latest_model_path)
            print(f"[*] Loaded existing model from {self.latest_model_path}")
        self.early_stop_min_mean   = 800.0      # 绝对下限
        self.early_stop_delta      = 100       # 波动容忍带
        # self.EVAL_INTERVAL = max_steps // 20   # 每 5 % 步采样        


    def train(self):
        start_time = time.time()
        print(f"\n[*] Starting {self.algo} training (total-steps mode)...")

        # --ckpt 指定加载的 checkpoint（配合 --eval-only 做 checkpoint 选择评估）
        ckpt_override = self.config.train_params.get('ckpt', None)
        if ckpt_override:
            print(f"Loading specified checkpoint: {ckpt_override}")
            self.load_checkpoint(ckpt_override)
        elif os.path.exists(self.latest_model_path):
            print(f"Loading existing model from {self.latest_model_path}")
            self.load_checkpoint(self.latest_model_path)

        # --eval-only：只加载 checkpoint 跑四密度评估（不训练）
        if self.config.train_params.get('eval_only'):
            for diff in self.config.course_dict:
                success, steps, out, lock, timeout = self.evaluate_fixed_seeds(
                    self.config.train_seeds, diff)
                self._save_test_results_to_txt(diff, success, steps, out, lock, timeout)
            return

        # max_steps      = self.config.train_params['max_steps']
        val_successes = []
        recent_rewards = deque(maxlen=100)
        early_stop_patience = 100
        max_episode = self.config.train_params['max_episodes']
        max_steps = self.config.train_params['max_steps']
        # 课程消融：无课程期——BC/teacher_mix 立即解冻、退火锚点=当前步
        if getattr(self.config, 'no_curriculum', False):
            if hasattr(self.agent, 'set_bc_curriculum'):
                self.agent.set_bc_curriculum(True)
            print('[no-curriculum] 课程跳过：全程 stage 6 mix；BC/teacher_mix 从当前步退火',
                  flush=True)
        # 创建进度条，按照总步数显示训练进度
        try:
            while self.current_episode <= max_episode and self.total_steps<= max_steps:
                curr_stage = self.curriculum_scheduler.stage
                # 课程消融：跳过阶梯，第 1 局起直接终档 mix（含 30% 全距强制）；
                # demo 生成走 mix 分支，调度器照常步进但被无视
                if getattr(self.config, 'no_curriculum', False) and curr_stage < 6:
                    curr_stage = 6
                # 演示注入（全程）：进新档或距上次注入 ≥ demo_every 环境步时刷新；
                # generate_demos 内部全隔离——不进指标/不进门控/不占步数预算。
                # 仅限 off-policy（有 memory）——PPO 无经验池，注入路径会崩溃。
                if (getattr(self.config, 'demo_frac', 0) or 0) > 0 and \
                        hasattr(self.agent, 'memory'):
                    if not hasattr(self, '_demo_last_stage'):
                        self._demo_last_stage, self._demo_last_step = -1, 0
                    if (curr_stage != self._demo_last_stage or
                            self.total_steps - self._demo_last_step >= self.config.demo_every):
                        # 覆盖率按档扩展：全距档状态空间大，demo 加到 24 条（近距档 8 条）
                        _n_demo = 24 if curr_stage >= 4 else 8
                        self.generate_demos(_n_demo, curr_stage)
                        self._demo_last_stage = curr_stage
                        self._demo_last_step = self.total_steps
                        # demo kickstart：每轮注入后先在 demo 帧上做纯监督预热
                        # （actor 对齐教师动作），再交还 RL 精修
                        if float(self.config.sac_params.get('bc_lambda', 0) or 0) > 0 and \
                           hasattr(self.agent, 'actor_optimizer'):
                            self._demo_kickstart(
                                int(getattr(self.config, 'demo_kickstart', 300)))
                # 课程穿插：stage 5 时 10% 概率降档到 stage 2-3（近距高决策密度）
                # 只入 PER（数据多样性），不计入 stage 5 成绩统计
                interleave_p = float(getattr(self.config, 'interleave_p', 0) or 0)
                if curr_stage == 5 and interleave_p > 0 and \
                   np.random.random() < interleave_p:
                    inter_stage = int(np.random.randint(2, 4))  # stage 2 或 3
                    ep_r, ep_s, ep_i, _ = self._train_episode(
                        radar_number[inter_stage],
                        self.config.course_dict[inter_stage],
                        start_bands[inter_stage],
                        inter_stage)
                    print(f"[interleave] stage5→{inter_stage}穿插: "
                          f"{ep_i.get('outcome', '?')} r={ep_r:.0f} "
                          f"({ep_s}步，不计入成绩)", flush=True)
                    self.pbar.update(1)
                    continue  # 跳过正常 stage 5 的成绩上报

                # 终档混合课程：stage 6 每局随机抽 stage 0-5 的配置（成绩照常上报）；
                # 档位-出生带解耦：mix 下 30% 的局强制全距带，补齐"全距×纯S"分布
                _rn_c = radar_number[curr_stage]
                if _rn_c == 'mix':
                    _st_c = int(np.random.randint(0, 6))          # 0..5 均匀抽
                    _rn_c = radar_number[_st_c]
                    _lv_c = self.config.course_dict[_st_c]
                    _sb_c = start_bands[_st_c]
                    if np.random.random() < 0.30:
                        _sb_c = (355, 385)      # 强制全距（纯S全距进训练分布）
                        _st_c = max(_st_c, 4)   # 全距局用全距步上限 4500（近距档
                                                # 2500-3000 对 ~2200 步直线太紧）
                else:
                    _st_c = curr_stage
                    _lv_c = self.config.course_dict[curr_stage]
                    _sb_c = start_bands[curr_stage]
                episode_reward, episode_steps, episode_info,done = self._train_episode(_rn_c, _lv_c, _sb_c, _st_c)
                if done:
                    recent_rewards.append(episode_reward)
                    self.current_episode += 1
                    # 课程成绩门：上报本回合是否到达
                    self.curriculum_scheduler.report_episode(
                        episode_info.get('outcome') == 'goal_reached')
                    if self.curriculum_scheduler.stage != curr_stage:
                        print(f"[curriculum] 密度 {self.config.course_dict[curr_stage]} "
                              f"已达标(或到时) → 升档至 {self.config.course_dict[self.curriculum_scheduler.stage]} "
                              f"@ episode {self.current_episode}")
                        # 课程感知 BC 退火：课程期冻结 λ（每档入场都是新难度），
                        # 进终档解冻并重置锚点，退火期与难度曲线对齐
                        if hasattr(self.agent, 'set_bc_curriculum'):
                            _final = (self.curriculum_scheduler.stage
                                      >= self.curriculum_scheduler.max_stage)
                            self.agent.set_bc_curriculum(_final)
                            print(f"[bc] λ {'解冻，终档退火开始' if _final else '冻结在初始值（课程期）'}",
                                  flush=True)
                    self.logger.log_train(self.current_episode, recent_rewards,episode_steps,self.total_steps, episode_info)
                self.pbar.update(1)
                # 诊断：回合结束时距目标还剩多远（分辨"没学会寻的"vs"在防区外徘徊"）
                _d = float(np.hypot(self.env.plane_state[0] - self.env.goal_pos[0],
                                    self.env.plane_state[1] - self.env.goal_pos[1]))
                print(f"Episode {self.current_episode}  Reward: {episode_reward:.2f}  Steps: {episode_steps}  "
                      f"results:{episode_info.get('outcome', 'step_limit')}  dist_to_goal:{_d:.0f}km")
            # --no-autoeval：训练完跳过自动评估（后续用 --eval-only + select_best 统一评估，
            # 省 ~30-45min/run 的 worker 时间，让队列专注训练）
            if not self.config.train_params.get('no_autoeval'):
                for diff in self.config.course_dict:
                    success,steps,out,lock,timeout=self.evaluate_fixed_seeds(self.config.train_seeds,diff)
                    self._save_test_results_to_txt(diff,success,steps,out,lock,timeout)

        except KeyboardInterrupt:
            print("\nInterrupted by user. Saving...")
            self.save_checkpoint(self.latest_model_path)
        finally:
            self.pbar.close()
            self.save_checkpoint(self.latest_model_path)
            self.logger.close()
            print("Training finished!")


    def _demo_kickstart(self, n_updates):
        """demo 帧纯监督预热——actor 输出对齐教师动作（MSE），只步 actor
        优化器，不碰 critic/target/total_steps；样本强制全演示批。"""
        import torch as _t
        losses = []
        for _ in range(n_updates):
            batch = self.agent.memory.sample_mixed(
                self.config.sac_params['batch_size'], 1.0)
            if batch is None or not batch.get('demo_mask', _t.tensor([], dtype=_t.bool)).any():
                break
            obs = batch['seq_obs']
            a_ref = batch['seq_act'].to(self.config.device).view(-1, 1)
            # 接口兼容：序列 Actor 与 MLP 基线旧接口并存——try/except 分流，
            # MLP 路径取窗口末帧
            try:
                mu, _, _ = self.agent.actor(obs, h=None, return_h=True)
                mu = mu[:, -1, :]
            except TypeError:
                _obs_flat = obs[:, -1, :] if hasattr(obs, 'dim') and obs.dim() == 3 else obs
                mu, _ = self.agent.actor(_obs_flat)
            loss = _t.nn.functional.mse_loss(mu, a_ref)
            self.agent.actor_optimizer.zero_grad()
            loss.backward()
            _t.nn.utils.clip_grad_norm_(self.agent.actor.parameters(), 10.0)
            self.agent.actor_optimizer.step()
            losses.append(float(loss.detach()))
        if losses:
            print(f"[kickstart] {len(losses)} 次监督更新 | 对齐 MSE "
                  f"首 {losses[0]:.4f} → 末 {losses[-1]:.4f}", flush=True)

    def generate_demos(self, n_episodes, stage):
        """特权演示生成（采样层混合的种子数据）。四重隔离：
        ① 不进回合指标 ② 不进课程门控 ③ 不占 total_steps / episode 预算
        ④ 演示帧以高初始优先级写入 PER，之后随 TD 误差正常竞争。
        数据口径与 _train_episode 一致（同滑窗、同 -1 前缀、同动作缩放）。"""
        lvl = self.config.course_dict[stage]
        max_frames = self.config.train_params['max_steps_per_episode']
        # mix 档：档位抽样移进循环，与训练 mix 同分布（含 30% 强制全距带）
        mix_dm = not isinstance(radar_number[stage], tuple)
        if not mix_dm:
            _rn_dm, _sb_dm = radar_number[stage], start_bands[stage]
        self.env.max_timesteps = int(max_frames)
        seq_agent = hasattr(self.agent, 'reset_hidden')
        outcomes = []
        for _ in range(n_episodes):
            if mix_dm:
                _st = int(np.random.randint(0, len(radar_number) - 1))
                _rn_dm, _sb_dm = radar_number[_st], start_bands[_st]
                if np.random.random() < 0.30:
                    _sb_dm = (355, 385)      # 与训练 mix 的 30% 全距强制同步
            obs, _ = self.env.reset(level=lvl, mode=self.config.clip_mode,
                                    radar_number=_rn_dm,
                                    start_band=_sb_dm)
            s_pos_all = [np.asarray(r['pos'], dtype=float)
                         for r in self.env.radars if r['layer'] == 'S']
            hist = deque([np.full(OBS_DIM, -1.0, dtype=np.float32)] * WINDOW_LEN,
                         maxlen=WINDOW_LEN)
            hist.append(_pad_obs_v7(obs))
            if seq_agent:
                self.agent.reset_hidden()
            done, t = False, 0
            pending = []      # 先攒后审：只有成功轨迹才入 PER（失败演示会教坏策略）
            while not done and t < max_frames:
                my_input = [list(hist)] if seq_agent else np.asarray(hist[-1], dtype=np.float32)
                act = tailon_demo_action(self.env)   # 尾对教师动作
                next_obs, r, term, trunc, info = self.env.step(act * 35.0)
                done = term or trunc
                hist.append(_pad_obs_v7(next_obs))
                nxt_input = [list(hist)] if seq_agent else np.asarray(hist[-1], dtype=np.float32)
                # 环段热标记：距最近 S ≤ 30km 的演示帧过采样（穿环帧占比小但关键）
                if s_pos_all:
                    p_now = np.asarray(self.env.plane_state[:2], dtype=float)
                    hot = min(float(np.hypot(*(q - p_now))) for q in s_pos_all) <= 30.0
                else:
                    hot = False
                pending.append((Experience(my_input, act, r, nxt_input, done, None, None), hot))
                t += 1
            # 结局从环境标志位读（env.step 不填 outcome 字段——那是
            # _train_episode 手动设置的；别用 info.get('outcome') 默认值误报）
            if getattr(self.env, 'is_goal_reached', False):
                o = 'goal_reached'
            elif getattr(self.env, 'is_shot_down', False):
                o = 'shot_down'
            elif getattr(self.env, 'is_out_of_bounds', False):
                o = 'out_of_bounds'
            else:
                o = 'Timeout'
            outcomes.append(o)
            if o == 'goal_reached':            # 只收成功轨迹
                for exp_item, hot in pending:
                    self.agent.memory.push(exp_item, demo=True, hot=hot)
                self.agent.memory.new_episode()
        n_ok = sum(1 for o in outcomes if o == 'goal_reached')
        print(f"[demo] stage {stage}: {n_episodes} 条演示，采集 {n_ok}（丢弃失败 {n_episodes - n_ok}），"
              f"结局={ {o: outcomes.count(o) for o in set(outcomes)} }", flush=True)

    def _train_episode(self, radar_number, level=None, start_band=None, curr_stage=2):
        """
        逐段 roll-out 采样 + 序列训练
        返回 (episode_reward, episode_steps, info)
        """
        # ---------- 超参 ----------
        rollout_len        = self.config.train_params.get('rollout_len', 50)
        updates_per_rollout= self.config.train_params.get('updates_per_rollout', 2)
        min_memory         = self.config.train_params.get('min_memory_for_train', rollout_len)
        update_interval    = self.config.train_params.get('update_interval', 1)
        # per-stage 单局步数上限（近距档按直线步数 ×2~2.5 余量，全距档 +IADS）：
        # 卡死/转圈的局按上限截断，超时罚并行管住
        _stage_caps = {0: 1500, 1: 2500, 2: 2800, 3: 3000, 4: 4500, 5: 4500, 6: 4500}
        # stage 6 传入的是抽中档的 stage 号，用对应档上限；6:4500 仅兜底
        stage_max_steps = _stage_caps.get(curr_stage,
                                         self.config.train_params['max_steps_per_episode'])
        # env 超时阈值对齐本档上限：距离绑定的超时罚（−2000−10×d）原生生效，
        # 截断=真超时
        self.env.max_timesteps = int(stage_max_steps)
        # 教师混合率（课程感知）：课程期满额，终档与 BC 共用 bc_freeze/锚点同步退火到 0
        _teach_mix = float(getattr(self.config, 'teacher_mix', 0.0) or 0.0)
        if _teach_mix > 0 and hasattr(self.agent, 'bc_freeze'):
            if getattr(self.agent, 'bc_freeze', True):
                _teach_scale = 1.0
            else:
                _teach_scale = max(
                    0.0, 1.0 - (self.agent.total_steps - self.agent.bc_anneal_anchor)
                    / max(self.agent.bc_anneal_steps, 1.0))
            _teach_mix *= _teach_scale

        # ---------- 环境初始化 ----------
        map_index = (self.current_episode - 1) % len(self.config.train_seeds)
        # seed      = self.config.train_seeds[map_index]
        obs, _    = self.env.reset(level=level, mode=self.config.clip_mode,radar_number=radar_number, start_band=start_band)
        episode_reward, done = 0, False
        start_noise = 0.2   # 仅作"训练期探索开"标志（>0）；实际 σ 由 agent 内固定探索噪声决定

        # ---------- 滑窗 + 段缓存 ----------
        if not hasattr(self, '_history_buf'):
            self._history_buf = deque(maxlen=WINDOW_LEN)
            # 首回合也用 -1 前缀填充对齐（与后续回合/评估一致）
            self._history_buf.extend([np.full(OBS_DIM, -1.0, dtype=np.float32)] * WINDOW_LEN)
        if not hasattr(self, '_rollout_cache'):
            self._rollout_cache = deque(maxlen=rollout_len)

        def _pad_obs(o):
            """补零/截断到 OBS_DIM，保证所有观测等长"""
            a = np.asarray(o, dtype=np.float32).ravel()
            if a.shape[0] >= OBS_DIM:
                return a[:OBS_DIM]
            return np.pad(a, (0, OBS_DIM - a.shape[0]), 'constant', constant_values=0)

        self._history_buf.append(_pad_obs(obs))
        # ---------- episode 主循环 ----------
        for step in range(stage_max_steps):

            # 1. 滑窗 → 网络输入
            # GRU agent 需要序列输入；MLP/DDPG/SAC 只需最新一帧
            if hasattr(self.agent, 'reset_hidden'):
                # 序列 agent（tde_gru）：传滑窗序列
                my_input = [list(self._history_buf)]
            else:
                # 单帧 agent（MLP/DDPG/SAC）：只传最新观测
                my_input = np.asarray(self._history_buf[-1], dtype=np.float32)

            # 2. 选动作（连续）—— DAgger 式教师混合：每帧以 teacher_mix 概率直接
            #    执行尾对教师动作（off-policy Q 正常消化），策略自身状态分布上
            #    处处有专家标注（Ross et al. 2011）；仅限 off-policy（PPO 需行为 log_prob）
            _t_act = None
            _logp = None          # PPO 行为 log_prob（teacher 帧恒 None）
            if (_teach_mix > 0 and hasattr(self.agent, 'memory')
                    and np.random.random() < _teach_mix):
                _t_act = tailon_demo_action(self.env)
                action = _t_act
                action_np = float(_t_act) * 35.0
            else:
                # 保留第二返回值（PPO=行为 log_prob，存 Experience.h_in；
                # 其余算法为 None/unused，存入无害——它们不读 h_in）
                action, _logp = self.agent.select_action(my_input, noise_scale=start_noise, use_cache=True)
                action_np = float(action.item()) * 35.0

            # 3. 环境步
            next_obs, reward, terminated, truncated, info = self.env.step(action_np)
            done = terminated or truncated      # 流程控制：结束回合/清窗
            if done:
                info['outcome'] = (
                    'out_of_bounds' if getattr(self.env, 'is_out_of_bounds', False) else
                    'shot_down'     if getattr(self.env, 'is_shot_down', False) else
                    'goal_reached'  if getattr(self.env, 'is_goal_reached', False) else
                    'Timeout'
                )
            self._history_buf.append(_pad_obs(next_obs))
            if hasattr(self.agent, 'reset_hidden'):
                nxt_input = [list(self._history_buf)]
            else:
                nxt_input = np.asarray(self._history_buf[-1], dtype=np.float32)
            # 4. 整段缓存：入池旗 = terminated（MDP 真终止），不是 done——
            #    死亡/出界/成功 → terminated=True（不回传），超时 → truncated=True
            #    （target 穿过截断点回传，超时罚在 reward 里照付）。
            #    h_in 槽存 PPO 的行为 log_prob（其余算法 None，不读）
            self._rollout_cache.append(
                Experience(my_input, float(action), reward, nxt_input,
                           bool(terminated), _logp, None)
            )

            # 5. 状态更新
            episode_reward += reward
            self.total_steps += 1
            self.curriculum_scheduler.step()
            # 6. 段写满 或 episode 结束 → 更新（off/on-policy 双路径）
            if len(self._rollout_cache) == rollout_len or done:
                if hasattr(self.agent, 'memory'):
                    # 6.1a off-policy（TD3/SAC/DDPG/MLP）：整段写入经验池
                    for exp in self._rollout_cache:
                        self.agent.memory.push(exp)
                    self._rollout_cache.clear()
                    self.agent.memory.new_episode()
                else:
                    # 6.1b on-policy（PPO）：无经验池，整段 rollout 直接 GAE+clip
                    #     更新（段太小如回合尾 <32 帧则并入下一段，避免 GAE 退化）
                    if len(self._rollout_cache) >= 32:
                        _ppo_roll = list(self._rollout_cache)
                        self._rollout_cache.clear()
                        update_info = self.agent.update(_ppo_roll)
                        self.update_steps += 1
                        if update_info:
                            self.logger.log_update(update_info, self.update_steps)
                    if done:
                        self._rollout_cache.clear()
                    if hasattr(self.agent, 'memory'):
                        self.agent.memory.new_episode()
                # 6.2 闸门：预热样本量（8k ≈ 4 回合；首轮演示注入含成功轨迹帧，
                #     critic 预热质量不降）
                if hasattr(self.agent, 'memory') and \
                len(self.agent.memory) >= 8000 and \
                self.total_steps >= update_interval:
                    for _ in range(updates_per_rollout):
                        if hasattr(self.agent, 'update_parameters_sequence'):
                            # 采样层演示混合（demo_frac=0 或无演示时退化为 sample()）
                            _mem = self.agent.memory
                            _frac = float(getattr(self.config, 'demo_frac', 0) or 0)
                            if _frac > 0 and hasattr(_mem, 'sample_mixed'):
                                _batch = _mem.sample_mixed(
                                    self.config.sac_params['batch_size'], _frac)
                            else:
                                _batch = _mem.sample(
                                    self.config.sac_params['batch_size'])

                            update_info = self.agent.update_parameters_sequence(_batch)
                        else:
                            # MLP 基线：单帧更新（reactive-only，无序列骨干——DDPG/SAC
                            # 均已实现 update_parameters_sequence，走上面的序列路径，
                            # 与 TD3 同批同骨干，仅更新规则不同）
                            update_info = self.agent.update_parameters()
                        self.update_steps += 1
                        if update_info:
                            self.logger.log_update(update_info, self.update_steps)

                # 6.3 真机 done → 滑窗 & 隐状态清零
                if done:
                    self._history_buf.clear()
                    pad = np.full(OBS_DIM, -1.0, dtype=np.float32)
                    self._history_buf.extend([pad] * WINDOW_LEN)
                    if hasattr(self.agent, 'reset_hidden'):
                        self.agent.reset_hidden()
                    break

            # 7. 定期存档
            if self.total_steps % self.config.train_params['save_interval'] == 0:
                self.save_checkpoint(
                    os.path.join(self.model_dir, f'model_step{self.total_steps}.pth')
                )
                # best-checkpoint 选择：每次定期存档跑固定种子评估（2L2M4S 全距 +
                # 纯S4 全距），综合成功率超过历史最优时另存 best_model.pth
                try:
                    _s1, _, _, _, _ = self.evaluate_fixed_seeds(
                        self.config.train_seeds[:6], self.config.course_dict[-1],
                        rn_override=(2, 2, 4))
                    _s2, _, _, _, _ = self.evaluate_fixed_seeds(
                        self.config.train_seeds[:6], self.config.course_dict[-1],
                        rn_override=(0, 0, 4))
                    _score = 0.5 * (_s1 + _s2)
                    if _score > self.best_eval_reward:
                        self.best_eval_reward = _score
                        self.save_checkpoint(self.best_model_path)
                        print(f"[best] step {self.total_steps}: 2L2M4S {_s1:.0%} + "
                              f"4S {_s2:.0%} → score {_score:.2f}（新最优，已存 best_model.pth）",
                              flush=True)
                    else:
                        print(f"[best] step {self.total_steps}: score {_score:.2f} "
                              f"≤ 最优 {self.best_eval_reward:.2f}，不覆盖", flush=True)
                except Exception as _ev_err:
                    print(f"[best] 评估失败（不影响训练）: {_ev_err}", flush=True)

        # 步数上限退出：视为 truncated，设置 outcome 并标记 done
        if not done:
            done = True
            if info is None:
                info = {}
            info.setdefault('outcome', 'step_limit')
            # 步数上限也是一种截断 → 清空滑窗
            self._history_buf.clear()
            pad = np.full(OBS_DIM, -1.0, dtype=np.float32)
            self._history_buf.extend([pad] * WINDOW_LEN)
            if hasattr(self.agent, 'reset_hidden'):
                self.agent.reset_hidden()

        return episode_reward, step + 1, info, done

    def evaluate_fixed_seeds(self, seeds, level, max_steps=None, rn_override=None):
        """在固定种子地图集上贪心评估（noise=0），返回
        (成功率, 平均步数, 出界率, 被锁率, 超时率)
        rn_override: 显式雷达配置（course_dict 全 1.0 时 index(level) 恒 0，需显式指定）"""
        if max_steps is None:
            max_steps = self.config.train_params['max_steps_per_episode']
        # 评估用全步数上限——_train_episode 会压低 env.max_timesteps，不还原 eval 会被提前截断
        self.env.max_timesteps = int(max_steps)
        try:
            stage = self.config.course_dict.index(level)
        except ValueError:
            stage = len(radar_number) - 1
        # 终档是 'mix' 标记——评估用 stage 5（2L2M 完整形态）的配置
        if not isinstance(radar_number[stage], tuple):
            stage = len(radar_number) - 2
        _rn_eval = rn_override if rn_override is not None else radar_number[stage]

        was_training = getattr(self.agent, 'training', True)
        if hasattr(self.agent, 'eval'):
            self.agent.eval()

        def _pad_obs(o):
            a = np.asarray(o, dtype=np.float32).ravel()
            if a.shape[0] >= OBS_DIM:
                return a[:OBS_DIM]
            return np.pad(a, (0, OBS_DIM - a.shape[0]), 'constant', constant_values=0)

        outcomes, ep_steps = [], []
        for s in seeds:
            # 固定地图：把环境 RNG 指到固定种子，reset 内部由此派生确定性地图
            self.env.env_rng = np.random.default_rng(s)
            obs, _ = self.env.reset(level=level, mode=self.config.clip_mode,
                                    radar_number=_rn_eval)
            # 与训练一致的 -1 前缀填充窗口（评估/训练同分布）
            hist = deque([np.full(OBS_DIM, -1.0, dtype=np.float32)] * WINDOW_LEN,
                         maxlen=WINDOW_LEN)
            hist.append(_pad_obs(obs))
            if hasattr(self.agent, 'reset_hidden'):
                self.agent.reset_hidden()
            t = 0
            for t in range(1, max_steps + 1):
                if hasattr(self.agent, 'reset_hidden'):
                    my_input = [list(hist)]
                else:
                    my_input = np.asarray(hist[-1], dtype=np.float32)
                action, _ = self.agent.select_action(my_input, noise_scale=0.0,
                                                     use_cache=True)
                next_obs, _, terminated, truncated, info = self.env.step(
                    float(action.item()) * 35.0)
                hist.append(_pad_obs(next_obs))
                if terminated or truncated:
                    break
            # 分类用环境标志位（env 的 info 不含 'outcome'——那是训练循环写的键）
            outcome = ('goal_reached' if self.env.is_goal_reached else
                       'shot_down' if self.env.is_shot_down else
                       'out_of_bounds' if self.env.is_out_of_bounds else
                       'step_limit')
            outcomes.append(outcome)
            ep_steps.append(t)

        if was_training and hasattr(self.agent, 'train'):
            self.agent.train()

        n = len(outcomes)
        success = outcomes.count('goal_reached') / n
        out = outcomes.count('out_of_bounds') / n
        lock = outcomes.count('shot_down') / n
        timeout = outcomes.count('step_limit') / n
        avg_steps = float(np.mean(ep_steps))
        print(f"[eval] level={level} seeds={n}: success={success:.1%} "
              f"shot_down={lock:.1%} oob={out:.1%} timeout={timeout:.1%} "
              f"avg_steps={avg_steps:.0f}")
        return success, avg_steps, out, lock, timeout

    def save_checkpoint(self, path):
        # 保存与 agent 实际属性对齐的检查点（支持 q1/q2 和对应的优化器）
        payload = {
            'best_eval_reward': self.best_eval_reward,
            'actor_net_state_dict': self.agent.actor.state_dict() if hasattr(self.agent, 'actor') else None,
            'curriculum_state': self.curriculum_scheduler.state_dict(),
            # 存探索噪声退火状态——resume 不重启满额噪声
            'agent_total_steps': int(getattr(self.agent, 'total_steps', 0)),
        }

        # 支持双 Q (q1, q2) 与单 Q (DDPG 的 q)
        if hasattr(self.agent, 'q1'):
            payload['q1_net_state_dict'] = self.agent.q1.state_dict()
        if hasattr(self.agent, 'q2'):
            payload['q2_net_state_dict'] = self.agent.q2.state_dict()
        if hasattr(self.agent, 'q'):
            payload['q_net_state_dict'] = self.agent.q.state_dict()

        torch.save(payload, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path):

        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.best_eval_reward = ckpt.get('best_eval_reward', self.best_eval_reward)

        # 课程调度器状态（断点续训不回退到 stage 0）
        if 'curriculum_state' in ckpt:
            try:
                self.curriculum_scheduler.load_state_dict(ckpt['curriculum_state'])
            except Exception as e:
                print(f"Warning: failed to load curriculum state: {e}")

        # 恢复噪声退火状态（含 actor 延迟门控的 total_steps 进度）
        if 'agent_total_steps' in ckpt and hasattr(self.agent, 'total_steps'):
            self.agent.total_steps = int(ckpt['agent_total_steps'])
            print(f"Resume: agent.total_steps = {self.agent.total_steps} "
                  f"(噪声退火不重启)")

        # actor / q1 / q2 / q（形状不匹配 = checkpoint 与当前代码口径不一致，
        # 必须报错而非静默降级到随机权重）
        def _load_or_die(module, sd, name):
            try:
                module.load_state_dict(sd)
            except Exception as e:
                raise RuntimeError(
                    f"[load_checkpoint] {name} 权重形状不匹配：{e}\n"
                    f"  checkpoint={path} 与当前代码（obs 141 / state 13）口径不一致。\n"
                    f"  出路① 用零列移植版 checkpoint（*_e141.pth，见 _surgery_e141.py）；\n"
                    f"  出路② 基线换新 run 目录从头训练。不要带随机权重静默续跑。"
                ) from e

        if 'actor_net_state_dict' in ckpt and hasattr(self.agent, 'actor') and ckpt['actor_net_state_dict'] is not None:
            _load_or_die(self.agent.actor, ckpt['actor_net_state_dict'], 'actor')

        # q1 / q2
        if 'q1_net_state_dict' in ckpt and hasattr(self.agent, 'q1') and ckpt['q1_net_state_dict'] is not None:
            _load_or_die(self.agent.q1, ckpt['q1_net_state_dict'], 'q1')
        if 'q2_net_state_dict' in ckpt and hasattr(self.agent, 'q2') and ckpt['q2_net_state_dict'] is not None:
            _load_or_die(self.agent.q2, ckpt['q2_net_state_dict'], 'q2')
        # 单 Q（DDPG）
        if 'q_net_state_dict' in ckpt and hasattr(self.agent, 'q') and ckpt['q_net_state_dict'] is not None:
            _load_or_die(self.agent.q, ckpt['q_net_state_dict'], 'q')


    def _save_test_results_to_txt(self, diff, success_rate, avg_steps,out,lock,timeout):
        """将测试结果保存到txt文件（按密度分文件，写入本实验的 log_dir，
        多种子/多密度互不覆盖）"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        log_dir = self.config.train_params.get('log_dir', 'logs')
        os.makedirs(log_dir, exist_ok=True)
        filename = os.path.join(log_dir, f"test_results_density{diff}.txt")

        with open(filename, 'w', encoding='utf-8') as f:
            # 写入文件头
            f.write("="*60 + "\n")
            f.write("训练地图测试结果\n")
            f.write("="*60 + "\n")
            f.write(f"测试时间: {timestamp}\n")
            f.write(f"实验: {self.config.experiment_name}\n")
            f.write(f"总测试地图数: {len(self.config.train_seeds)}\n")
            f.write("\n")

            # 写入总体统计
            f.write("总体统计:\n")
            f.write("-" * 40 + "\n")
            f.write(f"难度：{diff}\n")
            f.write(f"成功率: {success_rate:.2%}\n")
            f.write(f"平均步数: {avg_steps:.2f}\n")
            f.write(f"出界率: {out:.2%}\n")
            f.write(f"锁定率: {lock:.2%}\n")
            f.write(f"超时率: {timeout:.2%}\n")
            f.write("\n")


def build_cmd(seed, args):
    """构造训练命令"""
    return [
        "python", "train.py",          # 主训练脚本
        "--seed",      str(seed),              # 关键：传入种子
    ]

def main():
    """主程序"""
    parser = argparse.ArgumentParser(description='UAV Tactical Evasion DRL Framework')

    # 实验控制参数
    parser.add_argument('--arch', type=str, default='MLP', choices=['MLP', 'FiLM', 'HPE'],
                       help='Network architecture to use.')
    parser.add_argument('--algo',type=str, default='TD3', choices=['TD3', 'SAC', 'MLP','DQN','DDPG','PPO'],
                        help='algo')
    parser.add_argument('--results-dir', dest='results_dir', type=str, default='results_20261124',
                        help='结果根目录')
    parser.add_argument('--replay', type=str, default='per', choices=['uniform', 'per'],
                       help='Replay strategy to use.')
    parser.add_argument('--gru', action='store_true', default=True,
                        help='Enable GRU memory module in the network.')
    parser.add_argument('--att', action='store_true', default=True,
                        help='Enable Attention mechanism in the network.')
    parser.add_argument('--no-att', dest='no_att', action='store_true', default=False,
                        help='结构消融：关闭交叉注意力（均值池化替代）')
    parser.add_argument('--no-gru', dest='no_gru', action='store_true', default=False,
                        help='结构消融：关闭 GRU（逐帧无记忆）')
    parser.add_argument('--batch_size', type=int, default=128, help='Override config: Batch size.')
    parser.add_argument('--lr', type=float, default=3e-4, dest='learning_rate', help='Override config: Learning rate.')
    # 种子 & 日志
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--update_interval',type=int,default=2048)
    parser.add_argument('--updates_per_step',type=int,default=10)
    parser.add_argument('--max_episodes', type=float, default=1500, help='Override config: Max training episodes.')
    parser.add_argument('--max_steps', type=float, default=10000000, help='Total step limit.')
    parser.add_argument('--num_actions',type=int,default=7)
    parser.add_argument('--clip_mode',type=str,default='1')
    parser.add_argument('--rollout_len',type=int,default='100',help='每段长度（步数）')
    parser.add_argument('--start_steps',type=int,default='5000',help='使用噪声的步数')
    parser.add_argument('--updates_per_rollout',type=int,default='3',help='段写完后连续更新次数')
    parser.add_argument('--eval-only', dest='eval_only', action='store_true', default=False,
                        help='只加载 checkpoint 跑四密度贪心评估（不训练）')
    parser.add_argument('--ckpt', type=str, default=None,
                        help='指定 checkpoint 路径（配合 --eval-only；默认 latest_model.pth）')
    parser.add_argument('--no-autoeval', dest='no_autoeval', action='store_true', default=False,
                        help='训练结束后跳过自动评估（后续统一 --eval-only）')
    # ---- 特权演示播种（采样层混合） ----
    # 池内演示不经 BC 传不进策略（critic 知道答案值多少，actor 的 ∂Q/∂a 斜率指向别处）；
    # 关闭：--demo-frac 0
    parser.add_argument('--demo-frac', dest='demo_frac', type=float, default=0.15,
                        help='每次更新批次中强制来自演示帧的比例（默认 0.15；0=关闭）')
    parser.add_argument('--demo-episodes', dest='demo_episodes', type=int, default=8,
                        help='每次注入生成的演示回合数（按当前课程档难度）')
    parser.add_argument('--demo-every', dest='demo_every', type=int, default=60000,
                        help='同一档内每隔多少环境步刷新一批演示（默认 60k：'
                             '全距档 ~1800 步/集，间隔过大会覆盖不足）')
    parser.add_argument('--teacher-mix', dest='teacher_mix', type=float, default=0.25,                        help='DAgger 式教师混合：每帧以此概率直接执行尾对教师'
                             '动作（课程期满额，终档与 BC 同步退火到 0）。demo 只覆盖'
                             '采样布局；教师进 rollout 后策略自身状态分布上处处有专家'
                             '标注。0=关闭')
    parser.add_argument('--no-bc', dest='bc', action='store_false', default=True,
                        help='关闭 BC 模仿项（BC 默认开；--no-bc 显式关闭）')
    # ---- 教师总开关（一键消融）----
    parser.add_argument('--no-teacher', dest='no_teacher', action='store_true', default=False,
                        help='一键关闭全部教师辅助：demo 注入(0) + teacher_mix(0) + '
                             'BC/kickstart(关)——三条通道单独的 --no-bc 关不干净（demo '
                             '播种与教师混合仍在）。教师消融用；目录加 -noteacher 后缀。'
                             '等价 --demo-frac 0 --teacher-mix 0 --no-bc')
    # ---- 课程消融 ----
    parser.add_argument('--no-curriculum', dest='no_curriculum', action='store_true', default=False,
                        help='跳过课程阶梯：从第 1 局起直接跑终档 mix（含 30% '
                             '全距强制）；BC/teacher_mix 立即解冻按全局时钟退火（无课程期）。'
                             '课程消融用；目录加 -nocurr 后缀')
    # ---- IADS 耦合击杀链（默认 ON）——关闭用 --no-iads-kill ----
    parser.add_argument('--no-iads-kill', dest='no_iads_kill', action='store_true', default=False,
                        help='关闭 IADS 引导进击杀链（环境消融用）。默认开：L/M 最强'
                             '置信度增强 S 的 pd 并喂给击杀链。关闭时目录加 -noiads 后缀')
    # ---- 课程穿插（stage 5 复习，10% 默认）----
    parser.add_argument('--interleave-p', dest='interleave_p', type=float, default=0.10,
                        help='stage 5 时降档穿插概率（stage 2-3 近距高密度回合，'
                             '只入 PER 不计入成绩。0=关闭，默认 0.10）')
    # BC 显式开关（与 --no-bc 同一 dest，后出现的覆盖 default）
    parser.add_argument('--bc', dest='bc', action='store_true', default=False,
                        help='开启 BC 辅助损失（actor 在演示帧上直接模仿演示动作）。'
                             '默认关——v7 演示播种照常（PER 演示份额不受影响），'
                             '只是不让 actor 直接抄动作。目录自动加 -bc 后缀')
    args = parser.parse_args()

    set_seed(args.seed)
    config = Config(mode='train')
    config.update_from_args(args)
    # 演示播种参数（直接挂 config，训练循环/采样点读取）
    config.demo_frac     = float(args.demo_frac)
    config.demo_episodes = int(args.demo_episodes)
    config.demo_every    = int(args.demo_every)
    config.teacher_mix   = float(args.teacher_mix)   # DAgger 教师混合
    config.iads_kill     = not bool(args.no_iads_kill)   # IADS 击杀链默认 ON
    config.interleave_p  = float(args.interleave_p)      # 课程穿插比例
    # BC 开关：默认 0（关）——演示播种不受影响；
    # --bc 时用起始权重 0.5（agent 内含退火 0.5→0.1）
    config.sac_params['bc_lambda'] = 0.5 if args.bc else 0.0
    # 教师总开关：三通道一起关（--no-bc 单关不干净——demo 播种与
    # teacher_mix 仍会把教师行为喂进训练）
    if getattr(args, 'no_teacher', False):
        config.demo_frac = 0.0
        config.teacher_mix = 0.0
        config.sac_params['bc_lambda'] = 0.0
        print('[no-teacher] 教师辅助全关：demo 注入=0 | teacher_mix=0 | BC/kickstart=关')
    config.no_curriculum = bool(getattr(args, 'no_curriculum', False))
    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
