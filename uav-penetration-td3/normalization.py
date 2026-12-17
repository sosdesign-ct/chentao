import numpy as np
import torch

class StateNormalizer:
    """
    位置/差分/距离按设计物理上限归一化，
    换地图或改无人机速度上限只需改两个参数。
    """
    def __init__(self, map_size_km=850,        # 地图宽深 km
                 max_spd_km=0.17/1.7, dt=1,            # 无人机最大速度 km/s + 步长
                 mode='inf'):                         # 'inf'|'2'|'1'|'clip'
        # ---- 1. 位置/距离标尺 ----
        self.map_diag = map_size_km
        self.local_half = self.map_diag          # 半对角线 km

        # ---- 2. 差分标尺 ----
        self.delta_max = max_spd_km * dt * 1.2         # 留 20 % 余量

        self.mode = mode
        self.last_rel = np.zeros(2, dtype=np.float32)

    # ---------- 通用范数缩放 ----------
    def _norm(self, vec, half, mode):
        """
        vec  : ndarray (... , d)  输入向量
        half : float             裁剪/缩放上限（正数）
        mode : str               'clip'|'1'|'2'|'inf'
        return : ndarray (... , d)  裁剪后向量
        """
        vec = np.asarray(vec, dtype=float)
        half = float(half)

        # 1. 逐轴硬裁剪（∞-范数 box 裁剪）—— 不保方向
        if mode == 'clip':
            return np.clip(vec / half, -1.0, 1.0)
        # 2. 统一长度缩放（保方向）
        ord_map = {'1': 1, '2': 2, 'inf': np.inf}
        ord = ord_map[mode]
        norm = np.linalg.norm(vec, ord=ord, axis=-1, keepdims=True)
        # 分段：圈内不动，圈外整体压到 1.0
        scale = np.where(norm <= half,
                 1.0,
                 half / (norm + 1e-8))
        vec_norm = vec*scale/half

        return vec_norm

    # ---------- 主入口 ----------
    def __call__(self, own_pos, target_pos, head_sin, head_cos,
                 rel_brg, rel_asp, locked_flag):
        # 1. 相对向量 km
        rel_vec = (np.array(target_pos[:2], dtype=np.float32) -
                   np.array(own_pos[:2], dtype=np.float32))
        r = np.hypot(rel_vec[0], rel_vec[1]) + 1e-6
        unit = rel_vec / r

        # 2. 位置归一化（固定上限）
        rel_local = self._norm(rel_vec, self.local_half, self.mode)

        # 3. 差分归一化（固定上限）
        delta_raw = rel_vec - self.last_rel

        delta_norm = self._norm(delta_raw, self.delta_max, self.mode)
        self.last_rel = rel_vec.copy()
        # 5. 其余物理量
        phys = np.array([head_sin, head_cos,
                         np.sin(rel_brg), np.cos(rel_brg),
                         np.sin(rel_asp), np.cos(rel_asp),
                         float(locked_flag)], dtype=np.float32)

        # 6. 拼接
        return np.concatenate([rel_local, delta_norm, unit, phys])
    

class StateNormalizer2:
    """
    位置/差分/距离按设计物理上限归一化，
    换地图或改无人机速度上限只需改两个参数。
    """
    def __init__(self, map_size_km=[850,850],        # 地图宽深 km
                 max_spd_km=0.17, dt=1,            # 无人机最大速度 km/s + 步长
                 mode='inf',half=30,
                 edge_half=12.0,                   # 边界余量分段半径 km（圈内线性、圈外压 1）
                 ):                         # 'inf'|'2'|'1'|'clip'
        # ---- 1. 位置/距离标尺 ----
        self.map_diag = map_size_km
        self.local_half = half          # 半对角线 km

        # ---- 2. 差分标尺 ----
        self.delta_max = max_spd_km * dt * 1.2         # 留 20 % 余量

        self.mode = mode
        self.last_rel = np.zeros(2, dtype=np.float32)
        self.edge_half = float(edge_half)

    # ---------- 通用范数缩放 ----------
    def _norm(self, vec, half, mode,eps=1e-8):
        """
        vec  : ndarray (... , d)  输入向量
        half : float             裁剪/缩放上限（正数）
        mode : str               'clip'|'1'|'2'|'inf'
        return : ndarray (... , d)  裁剪后向量
        """
        vec = np.asarray(vec, dtype=float)
        half = float(half)

        # 1. 逐轴硬裁剪（∞-范数 box 裁剪）—— 不保方向
        if mode == 'clip':
            return np.clip(vec, -half, half)/half
        if mode == 'None':
            return vec/np.hypot(vec[0],vec[1])
        # 2. 统一长度缩放（保方向）
        ord_map = {'1': 1, '2': 2, 'inf': np.inf}
        ord = ord_map[mode]
        norm = np.linalg.norm(vec, ord=ord, axis=-1, keepdims=True)
        # 分段：圈内不动，圈外整体压到 1.0
        norm = np.maximum(norm, eps)
        scale = np.minimum(norm, half) / norm      # 核心一步
        vec_norm = vec*scale/half

        return vec_norm

    # ---------- 主入口 ----------
    def __call__(self, own_pos, target_pos, head_sin, head_cos,
                 rel_brg, rel_asp, locked_flag, edge_m=None):
        # 1. 相对向量 km
        rel_vec = (np.array(target_pos[:2], dtype=np.float32) -
                   np.array(own_pos[:2], dtype=np.float32))
        r = np.hypot(rel_vec[0], rel_vec[1]) + 1e-6
        unit = rel_vec / r
        # 2. 位置归一化（固定上限）
        rel_local= self._norm(rel_vec, self.local_half, self.mode)
        # 3. 差分归一化（固定上限）
        delta_raw = rel_vec - self.last_rel

        delta_norm = self._norm(delta_raw, self.delta_max, self.mode)
        self.last_rel = rel_vec.copy()
        # 5. 其余物理量
        phys = np.array([head_sin, head_cos,
                         np.sin(rel_brg), np.cos(rel_brg),
                         np.sin(rel_asp), np.cos(rel_asp),
                         float(locked_flag)], dtype=np.float32)

        # 边界余量 2 维：[距上边, 距下边]，min(m, edge_half)/edge_half 分段归一，
        # 与目标向量同款语义：走廊中部恒 1，进入 12km 圈后线性下降，贴边为 0。
        # 为策略提供走廊边界观测（其余状态均不含 y 向信息）。
        if edge_m is not None:
            edge = np.clip(np.asarray(edge_m, dtype=np.float32), 0.0, self.edge_half) / self.edge_half
        else:
            edge = np.ones(2, dtype=np.float32)

        # 6. 拼接（13D：rel2 + delta2 + phys7 + edge2）
        return np.concatenate([rel_local, delta_norm, phys, edge])