# -*- coding: utf-8 -*-
"""隐身无人机突防环境：三层雷达网（S/M/L）、RCS/探测/跟踪链、奖励与观测。"""

# 连续动作空间
# 奖励：稠密危险/暴露/进度/方向项 + 稀疏终端

# 解决 OpenMP 多重初始化冲突
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import os,math
import matplotlib.pyplot as plt
from scipy.special import gammaincc
from normalization import StateNormalizer2 as StateNormalizer

DIFFICULTY_SPEED = {
    'Easy':    60.0,   # m/s  ～0.35 g
    'Medium':  100.0,  # m/s  ～0.6 g
    'RealBattle': 170.0, # m/s ～1 g
}

from scipy.stats import truncnorm

def truncated_normal(mean, std, low, high, size=None, rng=None):
    a = (low - mean) / std
    b = (high - mean) / std
    if rng is not None:
        # scipy 接受 random_state
        return truncnorm.rvs(a, b, loc=mean, scale=std, size=size, random_state=rng.bit_generator)
    else:
        return truncnorm.rvs(a, b, loc=mean, scale=std, size=size)

def uniform_sector(center_ang, width, count, rng):
    """返回 count 个均匀分布在 [center_ang - width/2, center_ang + width/2] 的角度"""
    return [center_ang + width * (i + 0.5) / count - width / 2
            for i in range(count)]

def generate_battlefield_3layer(map_size, seed, radar_number=None,
                                density=1.0, hvt_pos=None, axis_len=None,
                                start_band=None):
    """
    改进的三层雷达网 - 确保目标不会从无雷达方向飞入
    start_band: (min_km, max_km) 目标相对距离。None=默认全距(355,385)（论文布局）；
                训练课程可传更近的带实现"距离课程"，评估必须用 None
    """
    main_rng = np.random.default_rng(seed)
    hvt_rng = np.random.default_rng(main_rng.integers(0, 2**32))
    start_rng = np.random.default_rng(main_rng.integers(0, 2**32))
    l_rng = np.random.default_rng(main_rng.integers(0, 2**32))
    m_rng = np.random.default_rng(main_rng.integers(0, 2**32))
    s_rng = np.random.default_rng(main_rng.integers(0, 2**32))
    if hvt_pos is None:
        hvt_pos = np.array([430, 150])   # 目标偏东：西侧纵深 380km，L 带 [130,170] 距目标 260-300km 且不贴边
    else:
        hvt_pos = hvt_pos + start_rng.uniform(-8, 8, size=2)
        hvt_pos = np.clip(hvt_pos, 40, map_size[0]-40)
    # 在威胁方向（~180°）±40° 扇区内随机放起点
    if start_band is None:
        start_band = (355, 385)   # 起点在 L 层外侧：L 带距目标 260-300km，起点距目标 355-385km，留 ~50km 安全间距

    # 先生成雷达网络，然后基于雷达布局生成起始位置
    radars = []
    # 主要威胁方向：从右上方指向左下方（225°±90°）
    threat_azimuth = 180.0
    L_width = 90      # 任意角度
    M_width = 120
    S_width = 90      # 正西 ±45°（135-225°）：火控全在目标前方，威胁方向 180°
    base_L, base_M, base_S = (3, 4, 4) if radar_number is None else radar_number
    l_count = int(math.ceil(base_L * density))
    m_count = int(math.ceil(base_M * density))
    s_count = int(math.ceil(base_S * density))
    # 火控部署间距约束（防探测气泡封死走廊）：
    # S 环最小半径 80km × 150° 扇区 = 最小弧长 209km
    s_min_ring = 80.0
    s_ring_arc = s_min_ring * math.radians(S_width)
    s_cap = 5
    s_count = min(s_count, s_cap)
    L_dist = 1.15*60  # L 层雷达距离目标的典型距离
    M_dist = 1.05*45  # M 层雷达距离目标的典型距离
    S_dist = 1.25*25 # S 层雷达距离目标的典型距离

    # L 层
    l_x_lo, l_x_hi = 130.0, 170.0
    l_y_lo, l_y_hi = 80.0, 200.0
    l_min_d = 76.0
    l_positions = []
    for _ in range(l_count):
        cand = None
        for _retry in range(8000):
            c = np.array([l_rng.uniform(l_x_lo, l_x_hi), l_rng.uniform(l_y_lo, l_y_hi)])
            if all(np.linalg.norm(c - p) >= l_min_d for p in l_positions):
                cand = c
                break
        if cand is None:
            best_p, best_m = None, -1.0
            for gx in np.arange(l_x_lo, l_x_hi, 1.0):
                for gy in np.arange(l_y_lo, l_y_hi, 1.0):
                    m = min(np.linalg.norm(np.array([gx, gy]) - p) for p in l_positions)
                    if m > best_m:
                        best_m, best_p = m, (gx, gy)
            cand = np.array(best_p)
        l_positions.append(cand)
    for i, pos in enumerate(l_positions):
        pos = np.clip(pos, 5, map_size[0]-5)
        radars.append({
            'pos': pos, 'id': len(radars)+1, 'layer': 'L',
            'power_base': 24.75e3,
            'power':      2e6,
            'power_target': 2e6,
            'lock_state': False, 'lock_timer': 0.0, 't_last': -1,
            'P_lock': 0.10,
            'P_unlock': 0.05,
            'T_eng': 12.0,
            'detection': 0,
            'max_range': 350,
            'pd_frame': 0,
            'ptrack': 0.0,
            'coast_timer': 0,
            'lock_fail_cnt': 0,
            'lock_memory': 5,
            'enh_by_outer': True,
            'radar_param': {
                'Pt': 24.75e3, 'f': 2e9, 'G': 10**(41/10),
                'Fn': 10**(4/10), 'pw': 5e-6, 'SNRmin_dB': 12,
                'prf': 300.0, 'scan_phase': int(l_rng.integers(0, 12)),
                'C_km4': 1.8e-4
            }
        })

    # M 层
    m_x_lo, m_x_hi = 200.0, 240.0
    m_y_lo, m_y_hi = 80.0, 215.0
    m_min_d = 45.0
    m_positions = []
    for _ in range(m_count):
        cand = None
        for _retry in range(8000):
            c = np.array([m_rng.uniform(m_x_lo, m_x_hi), m_rng.uniform(m_y_lo, m_y_hi)])
            if all(np.linalg.norm(c - p) >= m_min_d for p in m_positions):
                cand = c
                break
        if cand is None:
            best_p, best_m = None, -1.0
            for gx in np.arange(m_x_lo, m_x_hi, 1.0):
                for gy in np.arange(m_y_lo, m_y_hi, 1.0):
                    m = min(np.linalg.norm(np.array([gx, gy]) - p) for p in m_positions)
                    if m > best_m:
                        best_m, best_p = m, (gx, gy)
            cand = np.array(best_p)
        m_positions.append(cand)
    for i, pos in enumerate(m_positions):
        pos = np.clip(pos, 5, map_size[0]-5)
        radars.append({
            'pos': pos, 'id': len(radars)+1, 'layer': 'M',
            'power_base': 1e6,
            'power':      1e6,
            'power_target': 8e5,
            'lock_state': False, 'lock_timer': 0.0, 't_last': -1,
            'P_lock': 0.50,
            'P_unlock': 0.20,
            'T_eng': 8.0,
            'detection': 0,
            'max_range': 200,
            'pd_frame': 0,
            'ptrack': 0.0,
            'coast_timer': 0,
            'lock_fail_cnt': 0,
            'lock_memory': 5,
            'enh_by_outer': True,
            'radar_param': {
                'Pt': 100e3, 'f': 3e9, 'G': 10**(33/10),
                'Fn': 10**(3.5/10), 'pw': 10e-6, 'SNRmin_dB': 13,
                'prf': 600.0, 'scan_phase': int(m_rng.integers(0, 12)),
                'C_km4': 1.1e-4
            }
        })

    # S 层位置（1/0/5/2-4 部）
    s_x_lo, s_x_hi = 285.0, 385.0
    n_north = (s_count + 1) // 2
    n_south = s_count // 2
    s_positions = []
    if s_count == 1:
        s_positions.append(np.array([340.0, 150.0]))
    elif s_count == 0:
        pass
    elif s_count == 5:
        from scipy import ndimage as _ndi5
        gxs5 = np.arange(250.0, 445.0, 5.0)
        gys5 = np.arange(5.0, 295.0, 5.0)
        ok5 = False
        for _mt in range(30):
            if s_rng.random() < 0.5:
                base = [np.array([330.0 + (6.0 if k % 2 else -6.0), 50.0 + 50.0 * k])
                        for k in range(5)]
            else:
                base = [np.array([340.0, 150.0]),
                        np.array([300.0, 62.0]), np.array([332.0, 238.0]),
                        np.array([364.0, 62.0]), np.array([396.0, 238.0])]
            cands = [p + np.array([s_rng.uniform(-8.0, 8.0), s_rng.uniform(-8.0, 8.0)])
                     for p in base]
            _cp = np.asarray(cands, dtype=float)
            dfield = np.min(np.hypot(gxs5[:, None, None] - _cp[None, None, :, 0],
                                     gys5[None, :, None] - _cp[None, None, :, 1]), axis=2)
            free = dfield > 27.0
            lab5, _ = _ndi5.label(free)
            dg5 = np.hypot(gxs5[:, None] - hvt_pos[0], gys5[None, :] - hvt_pos[1])
            near_goal = free & (dg5 < 40.0)
            west5 = set(np.unique(lab5[0, :]).tolist()) - {0}
            near5 = set(np.unique(lab5[near_goal]).tolist()) - {0}
            if near5 & west5:
                s_positions = cands
                ok5 = True
                break
        if not ok5:
            s_positions = [np.array([340.0, 150.0]),
                           np.array([300.0, 62.0]), np.array([332.0, 238.0]),
                           np.array([364.0, 62.0]), np.array([396.0, 238.0])]
    else:
        for _ in range(300):
            rh = s_rng.uniform(14, 18)
            dx = s_rng.uniform(27, 35)
            x0 = s_rng.uniform(256.0, 280.0)
            side = 1.0 if s_rng.random() < 0.5 else -1.0
            chain = [np.array([x0 + k * dx + s_rng.uniform(-2.0, 2.0),
                               150.0 + side * (-1.0) ** k * rh
                               + s_rng.uniform(-2.0, 2.0)])
                     for k in range(4)]
            if any(np.linalg.norm(c - hvt_pos) < 45.0 for c in chain):
                continue
            D = [float(np.linalg.norm(chain[k + 1] - chain[k])) for k in range(3)]
            if not all(42.0 <= d <= 48.0 for d in D):
                continue
            if s_count == 4:
                s_positions = chain
            elif s_count == 3:
                s_positions = chain[1:] if s_rng.random() < 0.5 else chain[:-1]
            else:
                s_positions = [p + np.array([s_rng.uniform(-8.0, 8.0),
                                             s_rng.uniform(-8.0, 8.0)])
                               for p in chain[1:3]]
            break
        else:
            if s_count == 4:
                s_positions = [np.array([250.0, 122.0]), np.array([292.0, 178.0]),
                               np.array([334.0, 122.0]), np.array([376.0, 178.0])]
            elif s_count == 3:
                s_positions = [np.array([250.0, 122.0]), np.array([292.0, 178.0]),
                               np.array([334.0, 122.0])]
            else:
                s_positions = [np.array([292.0, 178.0]), np.array([334.0, 122.0])]

    # 运行时三保证（目标净空 / 直飞封锁 / 走廊存在）
    R_LETHAL = 20.0 if s_count == 5 else 26.0

    # 临时起点（供 ② 直飞封锁 用；最终起点在雷达生成后重采样）
    _d0 = start_rng.uniform(start_band[0], start_band[1])
    _ang0 = np.deg2rad(180.0 + start_rng.uniform(-10, 10))
    start_pos = hvt_pos + _d0 * np.array([np.cos(_ang0), np.sin(_ang0)])
    start_pos = np.clip(start_pos, 5, np.array([map_size[0], map_size[1]]) - 5)

    if len(s_positions) >= 1:
        # ① 目标净空
        for k, p in enumerate(s_positions):
            dg = float(np.linalg.norm(p - hvt_pos))
            if dg < 57.0 and dg > 1e-6:
                cand = hvt_pos + (p - hvt_pos) / dg * 58.0
                if all(np.linalg.norm(cand - q) >= 52.0
                       for j, q in enumerate(s_positions) if j != k):
                    s_positions[k] = cand
        # ② 直飞封锁
        sg = start_pos - hvt_pos
        L2sg = float(sg @ sg) or 1e-9
        def _seg_proj(p):
            t = float(np.clip((p - hvt_pos) @ sg / L2sg, 0.0, 1.0))
            proj = hvt_pos + t * sg
            return float(np.linalg.norm(p - proj)), proj
        if min(_seg_proj(p)[0] for p in s_positions) >= R_LETHAL:
            for k in sorted(range(len(s_positions)),
                            key=lambda k_: _seg_proj(s_positions[k_])[0]):
                proj = np.clip(_seg_proj(s_positions[k])[1],
                               [270.0, 100.0], [400.0, 200.0])
                if (float(np.linalg.norm(proj - hvt_pos)) >= 58.0 and
                        all(np.linalg.norm(proj - q) >= 45.0
                            for j, q in enumerate(s_positions) if j != k)):
                    s_positions[k] = proj
                    break
        # ③ 走廊存在性断言
        from scipy import ndimage as _ndi
        for _guard in range(3):
            gy_ = np.arange(5.0, 295.0, 5.0)
            gx_ = np.arange(250.0, 440.0, 5.0)
            _sp3 = np.asarray(s_positions, dtype=float)
            dfield = np.min(np.hypot(gx_[:, None, None] - _sp3[None, None, :, 0],
                                     gy_[None, :, None] - _sp3[None, None, :, 1]), axis=2)
            free = dfield > R_LETHAL
            lab_, _ = _ndi.label(free)
            dg_ = np.hypot(gx_[:, None] - hvt_pos[0], gy_[None, :] - hvt_pos[1])
            near_goal = free & (dg_ < 60.0)
            west_ = set(np.unique(lab_[0, :]).tolist()) - {0}
            near_ = set(np.unique(lab_[near_goal]).tolist()) - {0}
            found = bool(near_ & west_)
            if found or s_count == 5:
                break
            for kk, p in enumerate(s_positions):
                s_positions[kk] = p + np.array([0.0, 5.0 if p[1] > 150.0 else -5.0])

    # S 层雷达生成
    for i, pos in enumerate(s_positions):
        pos = np.clip(pos, 5, map_size[0]-5)
        radars.append({
            'pos': pos, 'id': len(radars)+1, 'layer': 'S',
            'power_base': 280e3,
            'power':      5e3,
            'power_target': 5e3,
            'lock_state': False, 'lock_timer': 0.0, 't_last': -1,
            'P_lock': 0.85,
            'P_unlock': 0.60,
            'PTRACK_UNLOCK': 0.6,
            'Ptrack_lock': 0.85,
            'P_kill': 0.90,
            'T_eng': 6.0,
            'detection': 0,
            'max_range': 22,
            'pd_frame': 0,
            'ptrack': 0.0,
            'coast_timer': 0,
            'lock_fail_cnt': 0,
            'lock_memory': 1,
            'enh_by_outer': True,
            'just_unlocked': False,
            **({
                'radar_param': {
                    'Pt': 280e3, 'f': 10e9, 'G': 10**(30/10),
                    'Fn': 10**(0.4/10), 'pw': 2e-6, 'SNRmin_dB': 10,
                    'L_dB': 5.0,
                    'prf': 2000.0, 'scan_phase': int(s_rng.integers(0, 12)),
                    'C_km4': 4.4e-5
                }
            } if (i // 2) % 2 == 0 else {
                'radar_param': {
                    'Pt': 280e3, 'f': 8e9, 'G': 10**(30/10),
                    'Fn': 10**(0.4/10), 'pw': 2e-6, 'SNRmin_dB': 13,
                    'L_dB': 5.0,
                    'prf': 2000.0, 'scan_phase': int(s_rng.integers(0, 12)),
                    'C_km4': 4.4e-5
                }
            })})

    # 最终起点在雷达生成之后重采样：先按 S 层齿带算走廊 y 界，
    # 再在 ±10° 扇区内重采样（y 界内均匀），不满足则重试，100 次后硬夹兜底
    _Sp = [r['pos'] for r in radars if r['layer'] == 'S']
    if _Sp:
        _ymin = min(p[1] for p in _Sp); _ymax = max(p[1] for p in _Sp)
        _y_lo = max(5.0, _ymin - 15.5)
        _y_hi = min(float(map_size[1]) - 5.0, _ymax + 15.5)
    else:
        _y_lo, _y_hi = 5.0, float(map_size[1]) - 5.0

    start_pos = None
    for _retry in range(100):
        _d = start_rng.uniform(start_band[0], start_band[1])
        _ang = np.deg2rad(180.0 + start_rng.uniform(-10, 10))
        _cand = hvt_pos + _d * np.array([np.cos(_ang), np.sin(_ang)])
        _cand[1] = np.clip(_cand[1], 5.0, float(map_size[1]) - 5.0)
        _cand[0] = np.clip(_cand[0], 5.0, float(map_size[0]) - 5.0)
        if _y_lo + 5.0 <= _cand[1] <= _y_hi - 5.0:
            start_pos = _cand
            break
    if start_pos is None:
        _d = start_rng.uniform(start_band[0], start_band[1])
        _ang = np.deg2rad(180.0 + start_rng.uniform(-10, 10))
        start_pos = hvt_pos + _d * np.array([np.cos(_ang), np.sin(_ang)])
        start_pos[0] = np.clip(start_pos[0], 5.0, float(map_size[0]) - 5.0)
        start_pos[1] = np.clip(start_pos[1], _y_lo + 5.0, _y_hi - 5.0)

    return radars, start_pos, hvt_pos

def analyze_radar_coverage(hvt_pos, radars, start_pos):
    """
    分析雷达覆盖情况（用于调试）
    """
    print("=== 雷达覆盖分析 ===")
    print(f"目标位置: {hvt_pos}")
    print(f"起始位置: {start_pos}")
    
    # 计算起始方向
    start_vec = start_pos - hvt_pos
    start_angle = np.arctan2(start_vec[1], start_vec[0])
    print(f"起始方向: {np.rad2deg(start_angle):.1f}°")
    
    # 统计各层雷达数量
    layer_count = {'L': 0, 'M': 0, 'S': 0}
    for radar in radars:
        layer_count[radar['layer']] += 1
    
    print(f"雷达分布: L层{layer_count['L']}个, M层{layer_count['M']}个, S层{layer_count['S']}个")
    
    # 分析起始方向的雷达覆盖
    start_sector_radars = []
    for radar in radars:
        radar_vec = radar['pos'] - hvt_pos
        radar_angle = np.arctan2(radar_vec[1], radar_vec[0])
        angle_diff = abs((radar_angle - start_angle + np.pi) % (2*np.pi) - np.pi)
        
        if angle_diff < np.deg2rad(60):  # 60°扇区内
            start_sector_radars.append(radar)
    
    print(f"起始方向60°扇区内雷达: {len(start_sector_radars)}个")
    for radar in start_sector_radars:
        dist = np.linalg.norm(radar['pos'] - hvt_pos)
        print(f"  {radar['layer']}层雷达, 距离: {dist:.1f}km")

class ActionMapper:
    def __init__(self, num_actions=7, max_acc=10.0, edge_flat=0.05, alpha=2.0):
        """
        中心密集侧向加速度映射
        数学：sign(sinh(α x)/sinh(α)) * |sinh(α x)/sinh(α)|^5
        中心分辨率↑，边界平台，可导可逆
        """
        self.num_actions = num_actions
        self.max_acc = max_acc

        linear = np.linspace(-1.0, 1.0, num_actions)
        safe   = np.clip(linear, -1.0 + edge_flat, 1.0 - edge_flat)
        inner  = safe / (1.0 - edge_flat)
        dense  = np.sinh(alpha * inner) / np.sinh(alpha)
        final  = np.sign(dense) * (np.abs(dense) ** 5)

        self._action_to_roll_rate = {
            i: rate * max_acc for i, rate in enumerate(final)
        }
        self.density_formula = r"a = a_max · sign(sinh(α x)/sinh(α)) · |sinh(α x)/sinh(α)|^5, α=2.0"

        



# 以公开的f22为例
class StealthEnv(gym.Env):
    metadata = {'render_modes': ['human'], 'render_fps': 10}
    def __init__(self,seed=None, scenario='mixed', render_mode=None, iads_kill=None):
        super().__init__()
        self.render_mode = render_mode
        self.map_size = np.array([480,300])  # km；目标 (430,150)，L 带 [130,170] 距目标 260-300km
                                            # 不贴边，起点在 L 层外 50km+
        # 动态 y 边界默认值（reset 里按 S 层齿带重算封边）
        self.y_lo, self.y_hi = 0.0, 300.0
        self.dt = 1 #秒
        # 扫描周期（秒）：L 旋转警戒 10s / M 3D 搜索 6s / S 火控扇扫 1s（R3.3 scan period）
        self.scan_period = {'L': 10, 'M': 6, 'S': 1}

        self.plane_speed = 170 #m/s
        self.plane_height= 9.0 #单位都是km
        self.max_roll = np.deg2rad(75); self.max_roll_rate = np.deg2rad(30)
        self.rwr_max_threats = 10; self.rwr_sensitivity = 1e-5
        self.radar_power_base = 1e4  # W*km^4
        self.P_LOCK_THRESHOLD = 0.5; self.P_UNLOCK_THRESHOLD = 0.3; self.T_ENGAGE_DURATION = 40  # Alpdemir(2022) kill chain：t_resp≈22s + t_hit@25km/1200m/s≈21s ≈ 43s，取 40
        self.W_PROGRESS =5.0; self.W_DETECT = 2.0; self.W_MANEUVER = 0.02
        self.W_TIME_STEP = 0.1; self.R_EVENT_LOCKED = -5; self.R_EVENT_UNLOCKED = 5
        self.R_LOCKED_SUSTAIN = -5.0
        self.scenario = scenario; self.goal_radius = 4.0; self.max_timesteps = 6000  # weaving 路径长于纯绕行，留足机动余量；超时为纯截断，超长局由滞留税约束
        # 动作经 ActionMapper 非线性映射为侧向加速度

        self.a = 0.3174
        self.b = 0.1784
        self.c = 1.003

        self.N = int(360 /5)  # 雷达方向分辨率（每5度一个方向，共72个方向）

        self.action_space = spaces.Box(
            low=-35.0, high=35.0, shape=(1,), dtype=np.float32
        )
        self.S_lock_timer     = 0.0   # 累计锁定秒数
        self.S_lock_first     = False # 是否首次进入 S 层锁定
        self._acc_exec        = 0.0   # 执行器一阶滞后：上帧执行加速度
        self.gamma = 0.99
        # obs = [state 13][radar 32×4=128] = 141
        # StateNormalizer2 输出 13 维（rel2 + delta2 + phys7 + edge2），
        # edge2 为走廊边界余量（动态 y 界对策略可观测）
        observation_dim = 13 + 32 * 4  # 141
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(observation_dim,), dtype=np.float32)
        self.plane_state = np.zeros(4, dtype=np.float32); self.start_pos = np.zeros(2)
        self.goal_pos = np.zeros(2); self.radars = []
        self.fig, self.ax = None, None; self.trajectory = []
        self.threat_tracker = {}
        self.CURR_MAX = 200000
        self.state_norm = StateNormalizer(map_size_km=self.map_size)
        self.env_rng = np.random.default_rng(seed)  # 全局环境 RNG

        # IADS 耦合击杀链开关（环境消融用）：
        #   ON  = L/M 最强置信度增强 S 的 pd，增强值直接进击杀链（引导参与交战）
        #   OFF = 引导只加速锁定门槛，击杀链吃 raw pd
        # 环境变量 IADS_KILL=0 可关闭
        self.iads_kill = (iads_kill if iads_kill is not None
                          else os.environ.get('IADS_KILL', '1') != '0')
        self.m_conf_prev = 0.0    # M 层置信度上一帧（ON 模式下参与引导源）
        # 外层引导总开关：IADS_ENH=0 时 L 置信度不再增强 S/M 任何环节
        # （量化 IADS 耦合本身的影响：同一策略在有/无耦合两个环境里各评一遍）
        self.iads_enh = (os.environ.get('IADS_ENH', '1') == '1')

    def __get_power(self, radar, plane_pos):
        """
        估算雷达功率（简化版）
        """
        # 提取雷达参数
        Pt = radar['radar_param']['Pt']          # 发射功率 (W)
        f = radar['radar_param']['f']            # 频率 (Hz)
        G = radar['radar_param']['G']            # 天线增益 (线性)
        Fn = radar['radar_param']['Fn']          # 噪声系数 (线性)
        pw = radar['radar_param']['pw']          # 脉冲宽度 (s)
        SNRmin_dB = radar['radar_param']['SNRmin_dB']  # 最小可检测SNR (dB)

        # 计算波长
        c = 3e8  # 光速 (m/s)
        wavelength = c / f   # 波长 (m)

        # 计算距离
        R_km = np.linalg.norm(radar['pos'] - plane_pos)*1000  # 距离 (m)

        # 计算SNR
        k = 1.38e-23  # 玻尔兹曼常数 (J/K)
        T0 = 290      # 标准温度 (K)
        B = 1.2 / pw    # 带宽 (Hz)

        # 功率系数（分母含系统损耗 L，文献 Table 3：L=15dB 仅 S 层）
        L_lin = 10 ** (radar['radar_param'].get('L_dB', 0.0) / 10.0)
        power_coeff = (Pt * G**2 * wavelength**2) / ((4*np.pi)**3 * k * T0 * B * Fn * L_lin)

        SNR_linear = power_coeff / R_km**4

        # 转换为dB
        SNR_dB = 10 * np.log10(SNR_linear) if SNR_linear > 0 else -np.inf

        return SNR_dB

    def _3d_dist(self, p, radar_pos, alt= 9.):
        """
        p: 飞机水平坐标 (2,) 或 (3,)
        radar_pos: 雷达水平坐标 (2,)
        alt: 飞机恒定高度（米）
        返回真实 3D 欧氏距离
        """
        p = np.array([p[0], p[1], alt])
        r = np.array([radar_pos[0], radar_pos[1], 0.])
        return np.linalg.norm(p - r)


    def __get_snr(self, radar, plane_pos, plane_rcs, freq_ghz=10.0):
        """
        精确的SNR计算
        """
        # 提取雷达参数
        Pt = radar['radar_param']['Pt']          # 发射功率 (W)
        f = radar['radar_param']['f']            # 频率 (Hz)
        G = radar['radar_param']['G']            # 天线增益 (线性)
        Fn = radar['radar_param']['Fn']          # 噪声系数 (线性)
        pw = radar['radar_param']['pw']          # 脉冲宽度 (s)
        SNRmin_dB = radar['radar_param']['SNRmin_dB']  # 最小可检测SNR (dB)
        C_km4 = radar['radar_param']['C_km4']    # Swerling-0 系数

        # 计算波长
        c = 3e8  # 光速 (m/s)
        wavelength = c / f   # 波长 (m)

        # 计算距离
        R_km = self._3d_dist(plane_pos, radar['pos']) * 1000  # 距离 (m)

        # 计算SNR
        k = 1.38e-23  # 玻尔兹曼常数 (J/K)
        T0 = 290      # 标准温度 (K)
        B = 1 / pw    # 带宽 (Hz)

        # 功率系数（分母含系统损耗 L，文献 Table 3：L=15dB 仅 S 层）
        L_lin = 10 ** (radar['radar_param'].get('L_dB', 0.0) / 10.0)
        power_coeff = (Pt * G**2 * wavelength**2) / ((4*np.pi)**3 * k * T0 * B * Fn * L_lin)

        SNR_linear = power_coeff / R_km**4 * plane_rcs

        # 转换为dB
        SNR_dB = 10 * np.log10(SNR_linear) if SNR_linear > 0 else -np.inf

        return SNR_dB

    def _get_reward(self, acc, roll, conf, dist_to_goal):
        """奖励：3 项稠密 + 终端，全部锚 S 层火控

        dense（每帧，系数按绝对量校准）：
          ① 危险惩罚 −2.8 × Σ_S max(ptrack−0.45, 0)：15-3 链前向"仍被跟踪"
              概率，兼具瞬时性与积累性；仅锚 S 层，L/M 经 IADS 引导抬高
              S 的 pd_enh 间接计价
          ② 锁定惩罚 −2.0 × (lock_timer/T_ENGAGE)²：死亡时钟租金，爬坡补上
              "离死越近越重"的紧迫梯度
          ③ 距离塑形 ±1.0 × Δd/Δd_max：势能塑形，不改变最优策略且免疫震荡
              刷分（绝对距离每帧罚会产生"活着持续亏钱"的自杀漏洞，故用差分）
        terminal（step() 里）：成功 +3000 | 死亡 −3000 | 出界 −3000 |
                              超时 0（纯截断，terminated=False 回传）

        压力分布：安全进场 +1.0/帧 | 门颈（ptrack~0.7）≈ −0.4 | 维持带
        ≈ −1.6 | 深锁 ≈ −3.9/帧 → 脱锁动机强，成功局 ≈ +4300 ≫ 撞墙死
        −2200 > 出界 −3000 > 游荡超时 −6400。
        """
        reward_dense = 0.0

        # ① 危险惩罚（逐雷达求和 + 死区 0.45）：每颗 S 牙独立贡献梯度，
        #    策略能同时感知所有威胁；单威胁远离时 sum≈max（其余在死区下），
        #    门颈处双倍压力促快速通过
        _danger_sum = 0.0
        for r in self.radars:
            if r['layer'] == 'S':
                _danger_sum += max(r.get('ptrack', 0.0) - 0.45, 0.0)
        reward_dense -= 2.8 * _danger_sum

        # ② 锁定惩罚（t² 后陡爬坡，仅 S）：死亡时钟租金，"离死越近越重"。
        #    短暂借锁（专家穿门动作，≤8 帧）几乎免费，长锁急速顶格：
        #    1帧 −0.001 | 8帧 −0.08 | 20帧 −0.5 | 36帧 −1.62 | 40帧 −2
        lock_ttl = 0.0
        for r in self.radars:
            if r['layer'] == 'S' and r.get('lock_state', False):
                lock_ttl = max(lock_ttl,
                               r.get('lock_timer', 0.0) / self.T_ENGAGE_DURATION)
        reward_dense -= 2.0 * lock_ttl ** 2

        # ③ 脱锁事件奖：锁 ≥5 帧后成功脱锁 +5。逃逸是环境核心技能，事件级
        #    显式定价比回报差隐式传导更快（没逃过就学不会逃）；防刷账：
        #    锁 ≥5 帧的租金 ≈ −13~−15 > +5，锁定-脱锁循环净亏
        unlock_bonus = 0.0
        for r in self.radars:
            if r['layer'] == 'S' and r.get('just_unlocked', False):
                if r.get('unlocked_after', 0.0) >= 5.0:
                    unlock_bonus = max(unlock_bonus, 5.0)
                r['just_unlocked'] = False          # 消费即清，防跨帧重复支付
        reward_dense += unlock_bonus

        # ③ 距离塑形（对称差分）：接近付 +1×rate、退开罚 −1×rate
        max_step = self.plane_speed * self.dt / 1000.0   # km/帧
        if max_step > 0:
            gain = (self.dist_to_goal_prev - dist_to_goal) / max_step
            reward_dense += 1.0 * float(np.clip(gain, -1.0, 1.0))

        # ④ 边界接近税：入 12km 圈后每帧 −1.0×(1−m/12)，给贴边行为即时稠密
        #    梯度（边界维零初始化 + 出界罚稀疏，TD 传导慢）：6km 处 −0.5/帧、
        #    贴边 −1.0/帧。防刷账：税只在贴边存在，避开它=留在界内
        _m_edge = min(self.y_hi - self.plane_state[1],
                      self.plane_state[1] - self.y_lo)
        if _m_edge < 12.0:
            reward_dense -= 1.0 * (1.0 - _m_edge / 12.0)

        # 跨帧状态维护（历史最佳仅记录，供日志/评估读）
        self.d_best = min(self.d_best, dist_to_goal)
        self.dist_to_goal_prev = dist_to_goal

        if np.isnan(reward_dense):
            raise ValueError("Reward is NaN! Check plane_state or radar states.")
        return reward_dense


    def _get_rcs(self, aspect_rad, elevation_rad, roll_rad, freq_ghz=10.0):
        """
        椭球 RCS 模型
        方位舷角，俯仰角，偏转角均为弧度制
        """
        wavelength = 0.3 / freq_ghz  # 波长 (米)

        # --- 1. 计算等效角度 ---
        # clip 确保 arccos 的输入在 [-1, 1] 范围内
        ux = np.cos(elevation_rad) * np.cos(aspect_rad)
        uy = np.cos(elevation_rad) * np.sin(aspect_rad)
        uz = np.sin(elevation_rad)

        # 与机头（x轴）的夹角
        aspect_e = np.arccos(np.clip(ux, -1, 1))
        
        # 1.2 计算 roll_e
        # 处理 sin(aspect_rad) 接近 0 的情况 (防止除以0或结果震荡)
        sin_aspect = np.sin(aspect_rad)
        # 如果 sin_aspect 太小，给一个极小值
        if np.abs(sin_aspect) < 1e-6:
            sin_aspect = np.sign(sin_aspect) * 1e-6
            
        tan_aspect = np.tan(elevation_rad)
        
        # 计算修正项
        correction_term = np.arctan2(tan_aspect, sin_aspect)
        roll_e = roll_rad - correction_term

        # --- 2. 构建方向向量 ---
        # 按论文几何定义
        dir_x = np.sin(aspect_e) * np.cos(roll_e)
        dir_y = np.sin(aspect_e) * np.sin(roll_e)
        dir_z = np.cos(aspect_e)

        # --- 3. 椭球 RCS 计算 (标准公式) ---
        a, b, c = self.a, self.b, self.c
        
        # 防止分母为0
        denom = (a**2 * dir_x**2 + b**2 * dir_y**2 + c**2 * dir_z**2)**2
        if denom < 1e-8:
            denom = 1e-8
            
        rcs = np.pi * (a * b * c)**2 / denom

        # --- 5. 频率修正 ---
        L = max(a, b, c)
        ka = 2 * np.pi * L / wavelength
        if ka < 1.0:
            freq_factor = (ka ** 4)
        else:
            freq_factor = 1.0
        
        rcs_freq = rcs

        # theta ∈ [0, π], 0=前, π/2=侧, π=后
        theta = aspect_e

        # --- 4. 隐身效果（基于 theta 分区） ---
        # 前向（0–60°）：极低
        base_front = 0.01
        base_side  = 0.05
        base_back  = 0.03

        # 定义角度边界（弧度）
        front_end   = np.deg2rad(60)    # 前向区结束
        side_start  = front_end
        side_end    = np.deg2rad(120)   # 侧向区结束
        back_start  = side_end

        # 前向：0° ～ 60°，从 base_front 平滑过渡到 base_side
        if theta <= front_end:
            # 使用 smoothstep 或 tanh 过渡
            t = (theta - 0) / (front_end - 0)  # 归一化到 [0,1]
            # 或用 tanh 中心在 30°
            w_front = (1 + np.tanh((np.deg2rad(30) - theta) / np.deg2rad(10))) / 2
            stealth_factor = w_front * base_front + (1 - w_front) * base_side

        # 侧向：60° ～ 120°，恒定
        elif theta <= side_end:
            stealth_factor = base_side

        # 后向：120° ～ 180°，从 base_side 平滑过渡到 base_back
        else:
            w_back = (1 + np.tanh((theta - np.deg2rad(150)) / np.deg2rad(10))) / 2
            stealth_factor = (1 - w_back) * base_side + w_back * base_back

        rcs_final = rcs_freq * stealth_factor

        return rcs_final



    def reset(self, level=None,mode=None,radar_number=None, start_band=None):
        """(核心函数) 重置环境到初始状态，在每回合开始时调用。
        start_band: (min_km, max_km) 起点距离带（训练课程用）；None=默认全距（评估必须用 None）"""
        episode_seed = self.env_rng.integers(0, 2**32)
        rng = np.random.default_rng(episode_seed)  # 本 episode 专用 RNG
        # 初始化
        self.S_lock_timer = 0
        self._acc_exec = 0.0   # 执行器滞后：回合开始舵机归中
        if level is None:
            level = 1.0
        self.radars, self.start_pos, self.goal_pos = generate_battlefield_3layer(
                                                 self.map_size,
                                                                                episode_seed,
                                                                                density=level,
                                                                                hvt_pos=None,
                                                                                radar_number=radar_number,
                                                                                start_band=start_band)
        # 动态 y 边界（封边——静态裁剪会在维持圈外留自由带）：
        # margin 15.5 = S 侧向起锁圈 15km + 0.4，贴界平飞即入维持带并擦起锁圈，
        # 不留无探测缓冲（margin 过大时 2 牙档贴界绕行会漏网）
        _Sp = [r['pos'] for r in self.radars if r['layer'] == 'S']
        if _Sp:
            _ymin = min(p[1] for p in _Sp); _ymax = max(p[1] for p in _Sp)
            self.y_lo = max(5.0, _ymin - 15.5)
            self.y_hi = min(float(self.map_size[1]) - 5.0, _ymax + 15.5)
        else:
            self.y_lo, self.y_hi = 0.0, float(self.map_size[1])
        self.plane_state[0:2]=self.start_pos
        self.plane_state[2] = np.arctan2(self.goal_pos[1] - self.start_pos[1], self.goal_pos[0] - self.start_pos[0])  # 计算航向角
        # --- 3. 初始化所有回合相关的状态变量 ---
        self.timestep = 0  # 重置步数计数器
        self.is_shot_down = False  # 重置被击落状态
        self.is_goal_reached = False
        self.is_out_of_bounds = False
        self.is_time_out = False
        self.dist_to_goal_prev = np.linalg.norm(self.plane_state[:2] - self.goal_pos)  # 计算初始时到目标的距离
        self.d_best = float(self.dist_to_goal_prev)   # 棘轮进度：历史最近距离（单向闩锁）
        self._stall_frames = 0                        # 滞留税：距上次刷新 d_best 的帧数
        self._d_best_latch = self.d_best              # 滞留税：上帧 d_best（改进>0.02km 判推进）
        self.ptrack_prev = 0.0                        # 上一帧 max_S(ptrack)
        self.m_conf_prev = 0.0                        # M 层置信度上一帧（IADS 引导源）
        self.trajectory = [self.plane_state[:2].copy()]  # 重置轨迹记录，并存入起点
        self.last_total_pd = 0.0  # 重置上一步的总探测概率
        self.last_rwr_signals = []  # 重置上一步的RWR信号列表
        self.threat_tracker = {}
        self.max_pd=0
        self.dwell_L=0   # 预警在该扇区连续可见秒数
        self.state_norm = StateNormalizer(map_size_km=self.map_size,mode=mode)
        self.prev_s_locked = False   # 上一帧有没有任何一部 S 雷达锁定
        for r in self.radars:
            r['s_miss'] = 0          # 连续漏检计数
            r['l_max']  = 3          # 允许最大连续漏检（链/状态机同源，l=3）
            # ptrack 随 episode 清零（向量化热路径只在进包络帧写回）
            r['ptrack'] = 0.0
            r['lock_state'] = False
            r['lock_timer'] = 0.0
            r['lock_fail_cnt'] = 0
            # 事件旗标随 episode 清零，避免终局帧脱锁的旗标泄漏到下一回合白拿 +5
            r['just_unlocked'] = False
            r['unlocked_after'] = 0.0
        # step 热路径静态数组缓存：整回合不变的量在 reset 一次建好，step 里 fancy-index 切片
        for _ci, r in enumerate(self.radars):
            r['_idx'] = _ci
        self._c_pos = np.array([r['pos'] for r in self.radars], dtype=float)
        self._c_PB = np.array([self._radar_pblock(r) for r in self.radars])
        self._c_T = np.array([float(self.scan_period[r['layer']]) for r in self.radars])
        self._c_phase = np.array([float(r.get('scan_phase', 0)) for r in self.radars])
        self._c_punlock = np.array([float(r['P_unlock']) for r in self.radars])
        self._c_isS = np.array([r['layer'] == 'S' for r in self.radars])
        self._c_isM = np.array([r['layer'] == 'M' for r in self.radars])
        self._c_enh = np.array([bool(r.get('enh_by_outer')) for r in self.radars])
        self._c_typew = np.array([{'L': 0.2, 'M': 0.3, 'S': 1.0}.get(r['layer'], 0.1)
                                  for r in self.radars])
        self.L_prev = None
        # --- 4. 返回初始观测和信息 ---
        return self._get_observation(self.plane_state[:2], self.plane_state[2], self.plane_state[3],self.goal_pos), self._get_info()


    @staticmethod
    def plot_episode_result(ax, full_trajectory, radars, start_pos, goal_pos,
                            goal_radius, map_size):
        """轨迹 + 三层雷达 + 起点/目标 的回合绘图"""
        import matplotlib.pyplot as plt
        traj = np.asarray(full_trajectory, dtype=float)
        ax.set_xlim(0, map_size[0]); ax.set_ylim(0, map_size[1])
        ax.set_aspect('equal'); ax.grid(alpha=0.3)
        style = {'L': ('#4C72B0', 120), 'M': ('#DD8452', 60), 'S': ('#C44E52', 25)}
        for r in radars:
            c, ms = style.get(r.get('layer', 'L'), ('gray', 40))
            ax.scatter(*r['pos'], c=c, s=ms, marker='^' if r['layer'] != 'S' else 'o',
                       zorder=3, edgecolors='k', linewidths=0.4)
        ax.scatter(*start_pos, c='green', s=90, marker='s', zorder=4, label='start')
        ax.scatter(*goal_pos, c='gold', s=140, marker='*', zorder=4,
                   edgecolors='k', label='goal')
        ax.add_patch(plt.Circle((goal_pos[0], goal_pos[1]), goal_radius,
                                fill=False, color='gold', ls='--', lw=1.2))
        ax.plot(traj[:, 0], traj[:, 1], '-', c='black', lw=1.0, zorder=2)
        ax.scatter(*traj[-1], c='red' if np.hypot(*(traj[-1] - np.asarray(goal_pos, float))[:2]) > goal_radius
                   else 'limegreen', s=50, zorder=5)
        ax.legend(loc='upper left', fontsize=8)

    def pd_swerling1(self, snr_db, pfa=None):
        """
        Swerling I型目标探测概率
        - 慢起伏目标（如复杂形状的飞机）
        - 瑞利分布幅度
        """
        if pfa is None:
            pfa = self.default_pfa
        snr_lin = 10**(snr_db / 10)
        vt = -np.log(pfa)
        # Swerling I（慢起伏）单脉冲: P_d = P_fa^(1/(1+SNR)) = Γ̄(1, vt/(1+snr))
        pd = gammaincc(1.0, vt / (1.0 + snr_lin))
        return np.clip(pd, 0.0, 1.0)


# 考虑rwr系统每个方位能给出合成能量，以及能够判定锁定还是扫描模式,[方位，距离，类型，状态]，给出威胁最大的
# 火控大于预警，预警大于搜索,所以dirs包括四个维度，sin,cos,scan_bool,lock_bool
    def synthetic_rwr_minimal(self, own_pos, own_head, radar_list, layer_gate, lock_gate=None):
        """
        向量化 RWR 威胁表：逐雷达 [dir_norm, snr_norm, type_w, lock] 展平。
        与 _rwr_scalar_reference 逐位一致（行序=radar_list 序，仅保留 power≥门限 的雷达）。
        """
        SCAN_TH = -50.0                      # dBm   扫描检测门限（SNR≈13 dB）
        TYPE_W = {'L': 0.2, 'M': 0.3, 'S': 1.0}
        n = len(radar_list)
        if n == 0:
            return torch.from_numpy(np.array([], dtype=np.float64)).float()
        idx = np.array([r['_idx'] for r in radar_list])   # 回合级缓存切片
        pos = self._c_pos[idx]
        PB = self._c_PB[idx]
        Pt, f_arr, G_arr, Fn, pw, _, _, L_dB = (PB[:, i] for i in range(8))
        type_w = self._c_typew[idx]

        # 功率（同 __get_power：B=1.2/pw，2D 距离，无 RCS，分母含 L）
        wavelength = 3e8 / f_arr
        B = 1.2 / pw
        coef = (Pt * G_arr**2 * wavelength**2) / ((4 * np.pi)**3 * 1.38e-23 * 290.0 * B * Fn * 10**(L_dB / 10.0))
        R_m = np.linalg.norm(pos - own_pos[None, :], axis=1) * 1000.0
        snr_lin = coef / R_m**4
        power_dbm = 10.0 * np.log10(np.maximum(snr_lin, 1e-300))
        power_dbm = np.where(snr_lin > 0, power_dbm, -np.inf)

        # SNR 归一化 (power+30)/90 覆盖 [0,1] 全量程：
        #   300km→0.00 | 100km→0.33 | 22km(包络边)→0.62 | 15km→0.70 | 3km→1.00
        snr_norm = np.clip((power_dbm + 30.0) / 90.0, 0.0, 1.0)

        # 方位（同标量：(brg - head) mod 2π → 度 → [-1,1]）
        brg = np.arctan2(pos[:, 1] - own_pos[1], pos[:, 0] - own_pos[0])
        rel_ang = (brg - own_head) % (2 * np.pi)
        dir_norm = np.degrees(rel_ang) / 180.0 - 1.0

        lock = np.array([1.0 if (r['layer'] == 'S' and r.get('lock_state', False)) else 0.0
                         for r in radar_list])

        ok = power_dbm >= SCAN_TH
        records = np.stack([dir_norm, snr_norm, type_w, lock], axis=1)[ok]
        return torch.from_numpy(records.flatten()).float()

    def _rwr_scalar_reference(self, own_pos, own_head, radar_list, layer_gate, lock_gate=None):
        """标量参考实现（验证向量化用，勿在 step 里调用）"""
        SCAN_TH  = -50      # dBm   扫描检测门限（SNR≈13 dB）
        records=[]
        TYPE_W  = {'L': 0.2, 'M': 0.3, 'S': 1.0}
        for r in radar_list:
            power_dbm = self.__get_power(r, own_pos)  # dBm
            type_w = TYPE_W.get(r.get('layer', 'L'), 0.1)
            brg = np.arctan2(r['pos'][1] - own_pos[1], r['pos'][0] - own_pos[0])
            rel_ang = (brg - own_head) % (2 * np.pi)
            dir = np.degrees(rel_ang)                        # °
            dir_norm = (dir / 180.0) - 1.0          # → [-1, 1]
            lock = 0.0
            if power_dbm >=SCAN_TH:
                snr_norm = power_dbm/ abs(SCAN_TH) + 1  # 归一化 SNR
                if r['layer'] == 'S':
                    if r.get('lock_state', False):
                        lock = 1.0
                else:
                        lock = 0
                records.append([dir_norm, snr_norm, type_w, lock])
        records = np.array(records)
        return torch.from_numpy(records.flatten()).float()

    def dist_km(self,a, b):
        return np.hypot(a[0] - b[0], a[1] - b[1])

    def _ptrack_30_4(self, pa: float, s_cur: int, l: int, k: int = 15) -> float:
        """从当前连续漏检数 s_cur 出发，再走 k 步的未失锁概率
        (l,k)=(3,15)：k=15 前瞻 ≈ 170m/s×15s ≈ 2.5km；l=3 与锁状态机漏检
        容限同源。pd→ptrack 在 pd∈[0.45,0.9] 全区间有梯度；环境难度由 l
        控制（可做 l∈{2,3,4} 消融）。"""
        pa = np.clip(pa, 0., 1.)
        q = 1.0 - pa
        P = np.zeros((l+1, l+1))
        for i in range(l):
            P[i, 0]   = pa
            P[i, i+1] = q
        P[l, l] = 1.0
        v = np.zeros(l+1)
        v[s_cur] = 1.0
        for _ in range(k):
            v = v @ P
            v = v / v.sum()          # 保证还是概率向量
        return 1.0 - v[l]



    def compute_single_pd(self, radar, target_pos, roll, outer_conf, pfa=1e-6):
        """
        单雷达单帧 Pd + 锁定/脱锁（保留作参考/验证实现；热路径走 _layer_pd_vectorized）
        锁定/脱锁概率从雷达字典读取 P_lock / P_unlock
        返回：pd_frame, locked
        """
        layer = radar['layer']          # 'L'/'M'/'S'

        # 扫描周期门控：非扫描帧无探测机会
        T_scan = self.scan_period[layer]
        if T_scan > 1 and (self.timestep + int(radar.get('scan_phase', 0))) % T_scan != 0:
            radar['pd_frame'] = 0.0
            return 0.0

        vec_to_radar = radar['pos'] - self.plane_state[:2]   # km
        dist_2d = np.linalg.norm(vec_to_radar)               # km
        dist = np.hypot(dist_2d, self.plane_height)          # km
        dist = np.maximum(dist, 1e-3)
        # S 层无距离门控（与向量化一致）：物理 SNR+RCS 决定探测
        # 1. 视线角（雷达看无人机）
        # 计算方位舷角（推荐）
        azimuth_rad = np.arctan2(vec_to_radar[1], vec_to_radar[0])
        aspect_azimuth_rad = azimuth_rad - self.plane_state[2]  # 相对机头的角度
        aspect_azimuth_rad = np.arctan2(np.sin(aspect_azimuth_rad), np.cos(aspect_azimuth_rad))

        # 计算俯仰角（dist 已是斜距，勿再叠加高度）
        delta_z = self.plane_height  # km
        dist_3d = dist
        elevation_rad = np.arcsin(delta_z / dist_3d)


        # 4. RCS （接口要度就转）
        sigma_ = self._get_rcs(aspect_azimuth_rad,
                            elevation_rad,
                            roll)              # m² （RCS 与长度平方成正比，仍用 m² 即可）
        snr = self.__get_snr(radar, self.plane_state[:2], sigma_)  # dB
        # 脉冲积累：S 层（火控/STT）驻留 20ms → npul=prf×0.02，增益取非相干积累
        # 上限 √N；L/M 层（预警/引导站）保留 prf·dt 长积累（反隐身长驻留）
        if radar['layer'] == 'S':
            n_pulse = radar['radar_param'].get('prf', 100.0) * 0.02   # 20ms 驻留
            n_pulse = min(n_pulse, 100.0)
        else:
            n_pulse = radar['radar_param'].get('prf', 100.0) * self.dt
            n_pulse = min(n_pulse, 60.0)   # M/L 截顶 60 脉冲（≈100ms 驻留）
        # 统一非相干积累 √N（5·log10 N），S/M/L 同一公式
        snr = snr + 5.0 * np.log10(n_pulse)
        pd_frame_o = self.pd_swerling1(snr, pfa)

            # 外层增强（仅 S/M 接受更高层）
        if radar['enh_by_outer']:
            if radar['layer']=='S':    # S 层无距离门控
                trigger = min(outer_conf.get('L_conf',0), 0.3)
                if self.iads_kill:   # 难度档：L/M 最强作引导源
                    trigger = min(max(trigger, getattr(self, 'm_conf_prev', 0.0)), 0.3)
            elif radar['layer']=='M':
                trigger = min(outer_conf.get('L_conf',0),0.3)
            else:           # L 层没人能喂它
                trigger = 0
        else:
            trigger = 0.0   # 无外层增强时置 0

        pd_frame =pd_frame_o+ (1-pd_frame_o) * trigger*0.3
        # 链输入：默认原始 pd_frame_o（引导只影响锁定门槛）；iads_kill=True
        # 时吃增强 pd_frame（与向量化路径同步的难度档语义）
        pd_chain = pd_frame if self.iads_kill else pd_frame_o
        ptrack = self._ptrack_30_4(pd_chain, radar['s_miss'], radar['l_max'])
        radar['ptrack'] = ptrack

        radar['pd_frame'] = pd_frame
        return np.clip(pd_frame, 0, 1)

    @staticmethod
    def _radar_pblock(r):
        """静态参数块缓存 [Pt, f, G, Fn, pw, prf, max_range, L_dB]。
        episode 内 radar_param/max_range 不变；reset 时 generate_battlefield_3layer
        重建雷达 dict，缓存随之自动失效，无需手动清理。"""
        pb = r.get('_pblock')
        if pb is None:
            rp = r['radar_param']
            pb = np.array([rp['Pt'], rp['f'], rp['G'], rp['Fn'], rp['pw'],
                           rp.get('prf', 100.0), float(r['max_range']),
                           rp.get('L_dB', 0.0)], dtype=float)
            r['_pblock'] = pb
        return pb

    def _layer_pd_vectorized(self, radar_list, own_pos, roll, outer_conf, pfa=1e-6):
        """compute_single_pd 的跨雷达向量化版本（热路径）。
        逐元素公式与标量版完全一致；含扫描/距离门控、引导增强、
        批量 15-3 寿命马尔可夫链；写回 pd_frame/ptrack。
        返回与 radar_list 对齐的 pd 列表（门控雷达为 0.0，不更新其跟踪）。"""
        n = len(radar_list)
        pds = [0.0] * n
        if n == 0:
            return pds
        # --- 门控掩码 + 参数数组（回合级缓存 fancy-index 切片；
        #     门控帧的 pd_frame=0 写回是 dict 副作用，保留小循环）---
        idx = np.array([r['_idx'] for r in radar_list])
        T_arr = self._c_T[idx]
        scan_ok = ~((T_arr > 1) & ((self.timestep + self._c_phase[idx]) % T_arr != 0))
        for i in np.nonzero(~scan_ok)[0]:
            radar_list[i]['pd_frame'] = 0.0
        act_idx = np.nonzero(scan_ok)[0]
        if len(act_idx) == 0:
            return pds
        act = [radar_list[i] for i in act_idx]
        na = len(act)
        sel = idx[act_idx]

        # --- 参数数组（静态参数走缓存块）---
        pos = self._c_pos[sel]
        PB = self._c_PB[sel]
        Pt, f_arr, G_arr, Fn, pw, prf, max_range, L_dB = (PB[:, i] for i in range(8))
        is_S = self._c_isS[sel]
        is_M = self._c_isM[sel]
        enh = self._c_enh[sel]

        # --- 几何（与标量版逐元素一致）---
        vec = pos - own_pos[None, :]
        dist_2d = np.linalg.norm(vec, axis=1)
        dist = np.hypot(dist_2d, self.plane_height)
        dist = np.maximum(dist, 1e-3)
        azimuth = np.arctan2(vec[:, 1], vec[:, 0])
        aspect = azimuth - self.plane_state[2]
        aspect = np.arctan2(np.sin(aspect), np.cos(aspect))
        elevation = np.arcsin(self.plane_height / dist)

        # --- RCS（向量化椭球 + 隐身因子，公式同 _get_rcs；freq_ghz=10 固定）---
        ux = np.cos(elevation) * np.cos(aspect)
        uy = np.cos(elevation) * np.sin(aspect)
        uz = np.sin(elevation)
        aspect_e = np.arccos(np.clip(ux, -1.0, 1.0))
        sin_asp = np.sin(aspect)
        sin_asp = np.where(np.abs(sin_asp) < 1e-6, np.sign(sin_asp) * 1e-6, sin_asp)
        corr = np.arctan2(np.tan(elevation), sin_asp)
        roll_e = roll - corr
        dir_x = np.sin(aspect_e) * np.cos(roll_e)
        dir_y = np.sin(aspect_e) * np.sin(roll_e)
        dir_z = np.cos(aspect_e)
        a, b, c = self.a, self.b, self.c
        denom = (a**2 * dir_x**2 + b**2 * dir_y**2 + c**2 * dir_z**2) ** 2
        denom = np.maximum(denom, 1e-8)
        rcs = np.pi * (a * b * c) ** 2 / denom
        theta = aspect_e
        front_end = np.deg2rad(60.0)
        side_end = np.deg2rad(120.0)
        w_front = (1.0 + np.tanh((np.deg2rad(30.0) - theta) / np.deg2rad(10.0))) / 2.0
        sf_front = w_front * 0.01 + (1.0 - w_front) * 0.05
        w_back = (1.0 + np.tanh((theta - np.deg2rad(150.0)) / np.deg2rad(10.0))) / 2.0
        sf_back = (1.0 - w_back) * 0.05 + w_back * 0.03
        stealth = np.where(theta <= front_end, sf_front,
                           np.where(theta <= side_end, 0.05, sf_back))
        sigma = rcs * stealth

        # --- SNR + 驻留积累（同 __get_snr：B=1/pw，R 用米；v8.13 分母含系统损耗 L）---
        wavelength = 3e8 / f_arr
        B = 1.0 / pw
        coef = (Pt * G_arr**2 * wavelength**2) / ((4 * np.pi)**3 * 1.38e-23 * 290.0 * B * Fn * 10**(L_dB / 10.0))
        R_m = dist * 1000.0
        snr = 10.0 * np.log10(coef * sigma / R_m**4)
        # S 层脉冲积累（同标量版）：S 火控 20ms 驻留 + √N 增益；
        # L/M 预警站保留 prf·dt 长积累（反隐身长驻留）
        n_pulse = prf * self.dt
        n_pulse = np.where(is_S, np.minimum(prf * 0.02, 100.0), np.minimum(n_pulse, 60.0))
        snr = snr + 5.0 * np.log10(n_pulse)  # 非相干 √N

        # --- Swerling I ---
        vt = -np.log(pfa)
        snr_lin = 10.0 ** (snr / 10.0)
        pd_o = gammaincc(1.0, vt / (1.0 + snr_lin))

        # --- 距离门控 ---
        # S 层无距离门控（探测完全由物理 SNR+RCS 决定）；L/M 保留物理作用距离门控
        rng_ok = np.where(is_S, True, dist <= max_range)

        # --- 引导增强（S 需在包络内；M 无条件；L 恒 0）---
        trig = np.zeros(na)
        Lc = min(outer_conf.get('L_conf', 0), 0.3)
        if self.iads_kill:
            # 引导源 = L/M 最强（M 用上一帧：M_conf 在 M+S 合批后才产生，
            # 一帧迟滞对应 IADS 耦合链路的固有延迟）
            Lc = min(max(Lc, getattr(self, 'm_conf_prev', 0.0)), 0.3)
        m_s = enh & is_S & rng_ok
        m_m = enh & is_M
        trig[m_s] = Lc
        trig[m_m] = Lc
        pd_enh = np.clip(pd_o + (1.0 - pd_o) * trig * 0.3, 0.0, 1.0)  # 增强后（未门控）
        pd_frame = np.where(rng_ok, pd_enh, 0.0)
        pd_frame = np.clip(pd_frame, 0.0, 1.0)

        # --- 批量 15-3 寿命马尔可夫链（仅对 rng_ok 雷达，同标量版；l_max=3）---
        # 滞回门限：s_miss 只累计"真失跟"漏检（pd < P_unlock）——起锁=pd≥P_lock、
        # 维持=pd≥P_unlock、失跟=pd<P_unlock 连续 3 帧（与锁状态机同源）。
        # 链输入默认原始 pd_o（引导只作用于锁定门槛）；iads_kill=True 时链吃
        # 增强 pd_enh（引导参与交战，环境消融的难度档）。
        ok = rng_ok
        l = 3
        # 检测判定：确定性阈值（避免回合内随机性加大训练方差）
        detect = pd_frame >= self._c_punlock[sel]
        for j, r in enumerate(act):
            if bool(detect[j]):
                r['s_miss'] = 0
            else:
                r['s_miss'] = min(int(r.get('s_miss', 0)) + 1, l)
        ko = int(ok.sum())
        if ko > 0:
            pd_ok = (pd_enh if self.iads_kill else pd_o)[ok]
            s_ok = np.array([int(r.get('s_miss', 0))
                             for r, k in zip(act, ok) if k])
            P = np.zeros((ko, l + 1, l + 1))
            ii = np.arange(l)
            P[:, ii, 0] = pd_ok[:, None]
            P[:, ii, ii + 1] = (1.0 - pd_ok)[:, None]
            P[:, l, l] = 1.0
            V = np.zeros((ko, l + 1))
            V[np.arange(ko), np.clip(s_ok, 0, l)] = 1.0
            for _ in range(15):
                V = (V[:, None, :] @ P)[:, 0, :]   # 每雷达行向量 v@P（同标量版）
                V = V / np.maximum(V.sum(axis=1, keepdims=True), 1e-300)
            ptrack = 1.0 - V[:, l]
        else:
            ptrack = np.zeros(0)

        # --- 写回（与标量版逐位一致的状态语义）---
        # 出包络 ptrack 保留上帧值（跟踪 coast 惯性，航迹平滑衰减而非瞬间丢失）；
        # 扫描门控帧不写回（未进 act，跟踪 coast 保留）
        ko_i = 0
        for j, r in enumerate(act):
            if ok[j]:
                r['ptrack'] = ptrack[ko_i]
                ko_i += 1
            # else: 包络外保持 r['ptrack']（coast），不置 0
            r['pd_frame'] = pd_frame[j]
            pds[act_idx[j]] = pd_frame[j]
        return pds


    def update_outer_confidence(self, radar_list, layer_pd_frame, layer, ALPHA={'L':0.6,'M':0.6,'S':0.7}):
        """外层置信度 = 扫描级航迹文件语义（IADS 引导）：
        有探测 → EMA 上行；无探测 → 帧间保持 + 缓慢漏电（置信度跨扫描周期存活）。
        注意不能按逐帧 EMA：1/10 占空比的扫描脉冲会把稳态压到 ≈pd/10，
        L_conf 到不了引导饱和线 0.3。"""
        key = f'{layer}_conf'
        old = radar_list[0].get(key, 0.0)
        if layer_pd_frame > 0:
            new = ALPHA[layer] * old + (1 - ALPHA[layer]) * layer_pd_frame
        else:
            new = old * 0.98          # 漏电：10 帧 ×0.82，未被确认的航迹缓慢老化
        new = np.clip(new, 0, 1)
        for r in radar_list:
            r[key] = new

    # 火控雷达锁定逻辑
    def lock_state_machine(self, r, pd_frame, dt):
        """每部雷达每帧调用一次。
        起锁：pd ≥ P_lock=0.85（确定性阈值——火控锁定是雷达决策行为）
        维持：pd ≥ P_unlock=0.60（可疑区不累计漏检——滞回，防锁圈边缘抖动）
        失跟：s_miss ≥ l_miss_max=3（pd < P_unlock 连续 3 帧 = 真失跟脱锁）
        l_miss_max=3 与 ptrack 链 l=3 同源（论文可做 l∈{{2,3,4}} 消融）。
        审稿人 l-out-of-k 意见的回应：跟踪维护是确定性阈值模型（此处），
        ptrack 是 l-out-of-k Markov 链生存概率（奖励信号，见 _layer_pd_vectorized）。
        两个机制在论文中分开命名，不在代码中混合。"""
        l_miss_max = 3          # k-l 模型参数 l（连续漏检即失跟），与链同源
        r.setdefault('lock_state', False)
        r.setdefault('lock_timer', 0.0)
        r.setdefault('just_unlocked', False)

        if not r['lock_state']:
            # 起锁：本帧达到设计检测线 P_lock（可疑区不起新锁，避免锁圈边缘抖动）
            if pd_frame >= r['P_lock']:
                r['lock_state'] = True
                r['just_unlocked'] = False
        else:
            if r['s_miss'] >= l_miss_max:   # pd<P_unlock（S 0.60）连续 3 帧 → 真失跟脱锁
                r['lock_state'] = False
                r['unlocked_after'] = r['lock_timer']   # 脱锁奖门控用（复位前留存）
                r['lock_timer'] = 0.0
                r['just_unlocked'] = True
            else:
                r['lock_timer'] = min(r['lock_timer'] + dt, self.T_ENGAGE_DURATION)

    def step(self, action):
        g = 9.81   # m/s²

        acc = action  # 动作给出的**侧向加速度**，m/s²
        if action is None:
            return None
        # 一阶执行器滞后（舵机响应）：执行加速度 = 0.4·指令 + 0.6·上帧执行值，
        # 抑制 bang-bang 满舵翻转。经验元组仍存指令动作，(s,a_cmd)→s' 转移合法
        _cmd = float(np.asarray(action, dtype=float).ravel()[0])
        acc = 0.4 * _cmd + 0.6 * self._acc_exec
        self._acc_exec = float(acc)
        # 2. 由侧向加速度求**转弯坡度角**（bank angle），单位 rad
        roll = np.arctan(acc / g)
        self.plane_state[3] = roll
        # 3. 由坡度求**转弯角速度**（航向变化率），单位 rad/s
        omega = g * np.tan(roll) / (self.plane_speed + 1e-6)   # 防止除 0
        new_heading = self.plane_state[2] + omega * self.dt
        self.plane_state[2] = np.arctan2(np.sin(new_heading), np.cos(new_heading))
        # 4. 更新航向角
        heading = self.plane_state[2]

        # 5. 更新位置（单位已统一为 m）
        del_x = self.plane_speed * np.cos(heading) * self.dt
        del_y = self.plane_speed * np.sin(heading) * self.dt
        self.plane_state[0] += del_x/1000
        self.plane_state[1] += del_y/1000
        self.trajectory.append(self.plane_state[:2].copy()); total_pd = 0.0; rwr_signals = []; reward_event = 0

        wavelength_weight = {
                                'L': 1.0,   # L 波段
                                'M': 0.8,   # Ku 波段
                                'S': 0.6,   # Ka 波段
                            }

        outer_radars = [radar for radar in self.radars if radar['layer'] == 'L']
        middle_radars = [radar for radar in self.radars if radar['layer'] == 'M']
        inner_radars = [radar for radar in self.radars if radar['layer'] == 'S']
        own_pos = self.plane_state[:2]
        dist_to_goal = np.linalg.norm(self.plane_state[:2] - self.goal_pos)  # km
        # 1) 先算外层 L（M/S 的引导增强依赖 L 当帧 conf，必须先行）
        pd_L_list = self._layer_pd_vectorized(outer_radars, own_pos, roll, {})
        layer_pd_L = 1 - np.prod([1-p for p in pd_L_list])
        conf={'L_conf':0.0,'M_conf':0.0}
        if outer_radars:
            self.update_outer_confidence(outer_radars, layer_pd_L, 'L')
            # IADS_ENH=0 时传空 conf，S/M 拿不到外层引导
            conf = {'L_conf': outer_radars[0]['L_conf']} if self.iads_enh else {}
        # 2) M + S 合批（都用 L_conf；批量更大，摊薄数组构建开销）
        ms_radars = middle_radars + inner_radars
        n_m = len(middle_radars)
        pd_MS_list = self._layer_pd_vectorized(ms_radars, own_pos, roll, conf)
        pd_M_list = pd_MS_list[:n_m]
        pd_S_list = pd_MS_list[n_m:]
        layer_pd_M = 1 - np.prod([1-p for p in pd_M_list])
        if middle_radars:
            self.update_outer_confidence(middle_radars, layer_pd_M, 'M')
            conf['M_conf'] = middle_radars[0]['M_conf']
            self.m_conf_prev = conf['M_conf']     # 记录给 IADS 难度档用
        # 3) 内层 S：pd 已在 M+S 合批中算好，这里只跑锁定状态机
        for r, pd_frame in zip(inner_radars, pd_S_list):
            self.lock_state_machine(r, pd_frame, self.dt)


        all_pd_list = pd_L_list+pd_M_list+pd_S_list
        total_pd = 1 - np.prod([1-p for p in all_pd_list])
        max_pd = np.max(pd_S_list) if len(pd_S_list) > 0 else 0


        self.last_total_pd = total_pd
        self.max_pd = max_pd


        if any(r.get('lock_state') for r in self.radars):
            self.S_lock_timer+=1

        # 击杀判定由 lock_timer 承担（lock_state_machine 逐帧累计：锁定 +dt、脱锁清零）
        reward_dense = self._get_reward(acc,roll,conf,dist_to_goal)

        # ==================== 事件奖励（稀疏，单独处理）====================
        reward_event = 0.0
        event_occurred = False

        self.L_prev = reward_dense   # 仅留轨迹记录
        if np.isnan(reward_dense).any():
            raise ValueError("plane_state contains NaN!")
        # 6. 总奖励（适当缩放）
        self.timestep += 1
        terminated, truncated = False, False

        self.is_shot_down = any(r.get('lock_timer', 0.0) >= self.T_ENGAGE_DURATION
                                for r in self.radars if r['layer'] == 'S')
        reward_event = reward_event + reward_dense
        if self.is_shot_down:
            # 被击落：终端罚与成功赏对称（−3000 vs +3000）
            reward_event= -3000.0
            event_occurred = True
            terminated = True

        elif dist_to_goal < self.goal_radius:
            # 成功到达
            reward_event = +3000.0
            event_occurred = True
            self.is_goal_reached = True
            terminated = True

        elif not (0 < self.plane_state[0] < self.map_size[0]
                  and self.y_lo < self.plane_state[1] < self.y_hi):
            # 出界：罚与死亡对齐（否则快速出界严格优于尝试穿门，策略会理性
            # 学会"贴边自杀"）；y 界为动态（reset 里按 S 齿带生成）
            reward_event = -3500.0
            event_occurred = True
            self.is_out_of_bounds = True
            terminated = True

        elif self.timestep >= self.max_timesteps:
            # 超时 = 纯截断、零罚金：terminated=False → TD target 穿过截断点
            # 回传，Q 学真实续值。磨蹭的代价 = 机会成本（早成功少折扣少暴露）
            reward_event = 0.0
            event_occurred = False
            self.is_time_out = True
            truncated = True
        # ==================== 最终奖励合并策略 ====================
        info = self._get_info()
        info['pd_L_list']= pd_L_list
        info['pd_M_list']= pd_M_list
        info['pd_S_list']= pd_S_list
        info['roll']= roll
        obs = self._get_observation(self.plane_state[:2], self.plane_state[2], self.plane_state[3],self.goal_pos)
        return obs, reward_event, terminated, truncated, self._get_info()


    def _get_observation(self, own_pos, own_head, roll,
                    target_pos):
        # ---------- 1. 物理 10 维 ----------
        # own_head and roll are in radians throughout the environment
        head_sin = np.sin(own_head)
        head_cos = np.cos(own_head)
        rel_brg = np.arctan2(target_pos[1] - own_pos[1], target_pos[0] - own_pos[0]) - own_head
        rel_brg = (rel_brg + np.pi) % (2 * np.pi) - np.pi
        rel_asp = rel_brg  # 简化：目标舷角 = 相对方位
        V = self.plane_speed            # m/s
        dt = self.dt                    # s
        # 计算目标相对坐标（km）
        locked_flag = float(any(r.get('lock_state', False) for r in self.radars if r['layer'] == 'S'))
        # 边界余量（km）：[距上边, 距下边]——normalizer 内分段归一（<12km 线性、以外压 1）
        edge_m = np.array([self.y_hi - own_pos[1], own_pos[1] - self.y_lo],
                          dtype=np.float32)
        state = self.state_norm.__call__(own_pos, target_pos, head_sin, head_cos,
                          rel_brg, rel_asp, locked_flag, edge_m=edge_m)

        # RWR威胁信息 (归一化和填充)
        rwr_vec = self.synthetic_rwr_minimal(own_pos, own_head, self.radars, 0.7, 0.7)
        # 固定 RWR 到 128 维（32 槽 × 4）：变长输出空槽补零、超出截断；
        # 零槽被 agent 侧 mask 自动屏蔽
        rwr_flat = np.asarray(rwr_vec, dtype=np.float32).ravel()
        if rwr_flat.shape[0] > 128:
            rwr_flat = rwr_flat[:128]
        elif rwr_flat.shape[0] < 128:
            rwr_flat = np.pad(rwr_flat, (0, 128 - rwr_flat.shape[0]))

        # 缺口方向观测已移除：去门控后"缺口"不再是安全走廊（穿过时侧向距雷达
        # <40km 照样锁定），GRU 已能从 RWR 时序自行学习方位选择
        obs = np.concatenate([state, rwr_flat])
        return np.array(obs, dtype=np.float32)  # 返回numpy数组

    def _gap_features(self, s_radars, own_pos, own_head, target_pos):
        """缺口方向观测（未接入 obs，保留作分析）：从 S 层 RWR 方位计算最优角空隙的方向和宽度。
        选择标准 = 宽度 × 顺路度 cos(空隙中点 − 目标方向)——"宽且顺路"而非
        纯最大（避免被一个很宽但偏航 80° 的侧向空隙带偏）。
        输出 3 维 [cos(θ_gap−机头), sin(θ_gap−机头), gap_w/π]。"""
        if len(s_radars) < 2:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # 1. S 层方位（相对机头）
        brgs = sorted(
            (np.arctan2(r['pos'][1] - own_pos[1], r['pos'][0] - own_pos[0]) - own_head)
            % (2 * np.pi) for r in s_radars)

        # 2. 目标方向（相对机头）
        goal_brg = (np.arctan2(target_pos[1] - own_pos[1],
                               target_pos[0] - own_pos[0]) - own_head) % (2 * np.pi)

        # 3. 候选空隙（含环绕），限目标 ±90°
        cands = []
        n = len(brgs)
        for i in range(n):
            j = (i + 1) % n
            gap_w = (brgs[j] - brgs[i]) % (2 * np.pi)
            gap_mid = (brgs[i] + gap_w / 2) % (2 * np.pi)
            dev = abs((gap_mid - goal_brg + np.pi) % (2 * np.pi) - np.pi)
            if dev <= np.pi / 2:
                # 顺路度：正对目标=1，90°侧=0
                align = np.cos(gap_mid - goal_brg)
                # 综合得分：宽 × 顺路（两者都重要，不是纯最大）
                score = gap_w * max(align, 0.0)
                cands.append((score, gap_w, gap_mid))

        if not cands:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # 4. 最高得分空隙 → 输出
        _, gap_w, gap_mid = max(cands, key=lambda x: x[0])
        return np.array([np.cos(gap_mid), np.sin(gap_mid),
                         gap_w / np.pi], dtype=np.float32)


 


    def _get_info(self):
        # 1. 雷达状态（保持原样）
        radar_states = {f"radar_{r['id']}_state": r['lock_state'] for r in self.radars}
        lock_time = [r['lock_timer'] for r in self.radars]

        # 2. 基础信息 + 当前坐标
        if len(lock_time)==0:
            max_lock_time = 0
        else:
            max_lock_time = np.max(lock_time)
        info = {
            "total_pd": self.last_total_pd,
            "rwr_signals": len(self.last_rwr_signals),
            "curr_pos": self.plane_state[:2].copy(),
            'max_pd':self.max_pd,
            'timestep': self.timestep,
            'max_lock': max_lock_time
        }
        
        # 3. 合并雷达状态
        info.update(radar_states)
        return info
    def close(self):
        if self.fig is not None: plt.ioff(); plt.close(self.fig); self.fig, self.ax = None, None
