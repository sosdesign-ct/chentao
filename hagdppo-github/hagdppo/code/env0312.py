# ================================================================
# COMPUTATION-OPTIMIZED VERSION
# ---------------------------------------------------------------
# Logic/interface preserved. Main optimizations:
#   1) remove redundant pair-mask computation during reset/get_obs
#   2) vectorize recon/assessment progress settlement
#   3) vectorize delivery makespan updates
#   4) vectorize resource masks (remove nested UAV-task loops)
#   5) vectorize actionable-UAV extraction
#   6) use direct squared-distance reduction in hot paths
# ================================================================

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import math
import random

# ---------------- PARAMETERS ----------------
# -------- 地图与基础 --------
GRID_SIZE = 50
BASE_POS = np.array([0.0, 0.0], dtype=np.float32)
SEED = 42
# -------- 时间 --------
max_time = 8000           
max_time_task = 400
time_gap = 1

# -------- 能量 --------
MAX_ENERGY = 300           # 原100，降低使路径规划有压力
ENERGY_PER_UNIT_DIST = 0.1  # 原0.1，移动成本更真实
RECON_ENERGY_COST = 0.3   # 原0.5
DELIVERY_ENERGY_COST = 0.5  # 原1
ASSESS_ENERGY_COST = 0.3  # 原0.5

# -------- 资源 --------
MAX_RESOURCE = 10         # 原40，降低使补给决策有意义
RESUPPLY_TIME = 15        # 原3，补给有真实时间代价

# -------- 效率 --------
recon_efficeny = 1        # 保持不变，多机线性叠加
assess_efficeny = 1       # 保持不变

# -------- 惩罚 --------
MAKESPAN_PENALTY = 0.05   # 原0.01
INDIVIDUAL_PENALTY = 0.005 # 原0.001


# =====================================================
# Environment (SoA 极致矩阵化重构版)
# =====================================================

class UAVTaskEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self,
                 n_uav=4,
                 n_task=6,
                 max_energy=MAX_ENERGY,
                 max_resource=20,
                 world_size=50,
                 max_steps=1000,
                 seed=None,
                 device="auto",
                 mask_mode="predictive"):
        super().__init__()
        self.n_uav = n_uav
        self.n_task = n_task
        self.max_energy = max_energy
        self.max_resource = max_resource
        self.world_size = world_size
        self.max_steps = max_steps
        self.k = 2  # 无人机最大承诺任务数量
        
        # 🟢 状态编码常量
        self.U_TYPE = {"recon": 0, "delivery": 1, "combo": 2}
        self.T_STAGE = {"recon": 0, "delivery": 1, "assess": 2, "done": 3}
        
        self.action_space = spaces.Dict({
            "uav": spaces.Discrete(self.n_uav),
            "task": spaces.Discrete(self.n_task + 1),  # +1 = idle/base
            "resource": spaces.Discrete(self.max_resource + 1)
        })
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)

        # ==========================================
        # 🔪 第一刀：UAV 状态矩阵池 (SoA)
        # ==========================================
        self.uav_pos = np.zeros((self.n_uav, 2), dtype=np.float32)
        self.uav_energy = np.zeros(self.n_uav, dtype=np.float32)
        self.uav_resource = np.zeros(self.n_uav, dtype=np.float32)
        self.uav_time = np.zeros(self.n_uav, dtype=np.float32)
        self.uav_type = np.zeros(self.n_uav, dtype=np.int8)
        self.uav_busy = np.zeros(self.n_uav, dtype=bool)
        self.uav_task_id = np.full(self.n_uav, -1, dtype=np.int32)
        self.uav_assigned_res = np.zeros((self.n_uav, self.n_task), dtype=np.float32)
        self.uav_timeline = [[] for _ in range(self.n_uav)] # 仅用于日志，保留 List
        self.mask_mode = mask_mode
        assert self.mask_mode in ("none", "immediate", "predictive", "predictive_eg", "predictive_noguard", "random_extra", "random_fixed")
        # ==========================================
        # 🔪 第一刀：Task 状态矩阵池 (SoA)
        # ==========================================
        self.task_pos = np.zeros((self.n_task, 2), dtype=np.float32)
        self.task_stage = np.zeros(self.n_task, dtype=np.int8)
        self.task_req = np.zeros(self.n_task, dtype=np.float32)
        
        self.task_recon_time = np.zeros(self.n_task, dtype=np.float32)
        self.task_recon_done = np.zeros(self.n_task, dtype=np.float32)
        self.task_delivery_time = np.zeros(self.n_task, dtype=np.float32)
        self.task_assess_time = np.zeros(self.n_task, dtype=np.float32)
        self.task_assess_done = np.zeros(self.n_task, dtype=np.float32)
        
        self.task_curr_time = np.zeros(self.n_task, dtype=np.float32)
        self.task_makespan = np.zeros(self.n_task, dtype=np.float32)
        self.task_delivery_end = np.zeros(self.n_task, dtype=np.float32)
        self.task_tier_onehot = np.zeros((self.n_task, 3), dtype=np.float32)
        
        # 成员与资源关系矩阵
        self.task_contributors = np.zeros((self.n_uav, self.n_task), dtype=np.float32)
        self.task_recon_uavs = np.zeros((self.n_uav, self.n_task), dtype=bool)
        self.task_assess_uavs = np.zeros((self.n_uav, self.n_task), dtype=bool)
        self.task_assigned_uavs = np.zeros((self.n_uav, self.n_task), dtype=bool)
        self.task_delivery_arrivals = [[] for _ in range(self.n_task)] # 需要严格顺序结算

        self.task_delivery_arrivals = [[] for _ in range(self.n_task)] # 需要严格顺序结算

        # 缓存与 PyG 设备初始化
        self._pair_mask_cache = np.zeros((self.n_uav, self.n_task + 1), dtype=bool)
        self._resource_mask_cache = np.zeros((self.n_uav, self.n_task + 1, self.max_resource+1), dtype=bool)
        # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.graph_data = HeteroData().to(self.device)

    def reset(self, episode_count=None, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.max_contributer = 3
        self.episode_count = episode_count if episode_count is not None else 0
        self.spawn_radius = 1
        
        # 🟢 极速清零矩阵
        self.uav_assigned_res.fill(0)
        self.task_contributors.fill(0)
        self.task_recon_uavs.fill(False)
        self.task_assess_uavs.fill(False)
        self.task_assigned_uavs.fill(False)
        self.uav_busy.fill(False)
        self.uav_task_id.fill(-1)
        self.uav_time.fill(0.0)
        self.task_curr_time.fill(0.0)
        self.task_makespan.fill(0.0)
        self.task_delivery_end.fill(0.0)
        self.uav_timeline = [[] for _ in range(self.n_uav)]
        self.task_delivery_arrivals = [[] for _ in range(self.n_task)]

        # --- UAV 初始化 ---
        n_recon = max(2, int(self.n_uav * 0.25))
        n_delivery = max(2, int(self.n_uav * 0.25))
        n_combo = self.n_uav - n_recon - n_delivery
        
        type_arr = np.array([self.U_TYPE["recon"]]*n_recon + [self.U_TYPE["delivery"]]*n_delivery + [self.U_TYPE["combo"]]*n_combo)
        self.rng.shuffle(type_arr)
        self.uav_type[:] = type_arr
        
        pos_noise = self.rng.integers(0, int(self.spawn_radius) + 1, size=(self.n_uav, 2)).astype(np.float32)
        self.uav_pos[:] = BASE_POS
        self.uav_energy[:] = self.max_energy
        
        # Recon 机无物资，其余满物资
        is_recon = (self.uav_type == self.U_TYPE["recon"])
        self.uav_resource[:] = self.max_resource
        self.uav_resource[is_recon] = 0.0

        # --- Task 初始化 ---
        styles = ["uniform", "all_close", "all_far", "clustered"]
        current_style = self.rng.choice(styles, p=[0.4, 0.2, 0.2, 0.2])
        self.task_pos[:] = self._generate_positions(current_style)
        self.task_stage[:] = self.T_STAGE["recon"]
        
        self.task_recon_done.fill(0)
        self.task_assess_done.fill(0)
        # ★ 中止标志
        self.invalid_termination = False
        self.deadlock_termination = False
        self.crash_termination = False
        self.timeout_termination = False
        target_hard = self.rng.uniform(0.10, 0.25)    # 困难: 10%-25%
        target_medium = self.rng.uniform(0.25, 0.40)  # 中等: 25%-40%
    # 简单任务占剩余部分，约35%-65%
    
        # 计算数量（保底至少1个，避免n_task很小时出问题）
        n_hard = max(1, int(self.n_task * target_hard))
        n_medium = max(1, int(self.n_task * target_medium))
        n_easy = self.n_task - n_hard - n_medium
            # 如果简单任务算出来太少或负数，从其他类借一点
        if n_easy < 1:
            n_easy = 1
            # 优先从中等任务借
            if n_medium > 1:
                n_medium -= 1
            elif n_hard > 1:
                n_hard -= 1
        
        # 打乱顺序，随机分布
        tiers = [0]*n_easy + [1]*n_medium + [2]*n_hard
        self.rng.shuffle(tiers)
        for i, tier in enumerate(tiers):
            if tier == 0:  # 简单
                self.task_tier_onehot[i] = [1, 0, 0]
                base_req, base_time = 5, 75      # 资源基准5，范围1~10
                req_range = (1, 10)
                delivery_range = (15, 25)
                
            elif tier == 1:  # 中等
                self.task_tier_onehot[i] = [0, 1, 0]
                base_req, base_time = 15, 125     # 资源基准15，范围11~20
                req_range = (8, 15)
                delivery_range = (20, 30)
                
            else:  # 困难
                self.task_tier_onehot[i] = [0, 0, 1]
                base_req, base_time = 25, 150     # 资源基准25，范围21~30
                req_range = (16, 25)
                delivery_range = (25, 35)
            
            # 资源需求（正态分布 + 裁剪）
            self.task_req[i] = np.clip(
                int(self.rng.normal(base_req, base_req * 0.1)),  # 10%标准差
                req_range[0], req_range[1]
            )
            
            # 侦察/评估时间：与资源需求正相关，但有随机波动
            load_factor = self.task_req[i] / base_req  # 0.5 ~ 1.5
            
            self.task_recon_time[i] = max(5, int(base_time * load_factor * self.rng.uniform(0.7, 1)))
            self.task_assess_time[i] = max(3, int(base_time * 0.6 * load_factor * self.rng.uniform(0.7, 1)))
            
            # 投递时间
            self.task_delivery_time[i] = int(self.rng.integers(delivery_range[0], delivery_range[1]+1))

        # PyG 显存预分配
        # self.graph_data['uav'].x = torch.zeros((self.n_uav, 10), device=self.device)
        # self.graph_data['task'].x = torch.zeros((self.n_task + 1, 14), device=self.device)
        self.current_global_time =0.0
        # 必须在全部初始化完成后刷新一次 mask 缓存：
        # get_obs/get_action_mask 均直接复用 _pair_mask_cache，reset 不刷会导致首步 mask 全 False
        self.pair_mask()
        return self.get_obs(), {}

    def _generate_positions(self, style):
        # 1. 构建全图的合法整数格子池
        xs = np.arange(int(self.spawn_radius), int(self.world_size))
        ys = np.arange(int(self.spawn_radius), int(self.world_size))
        # 得到所有格点的组合 维度为 (N, 2)
        all_grid_points = np.array(np.meshgrid(xs, ys)).T.reshape(-1, 2).astype(np.float32)
        
        # 算出每个点距离基地的距离，方便 All_close 和 All_far 筛选
        dists_to_base = np.linalg.norm(all_grid_points - BASE_POS, axis=-1)
        max_dist = self.world_size * 1.414
        
        selected_indices = []
        
        if style == "uniform":
            # 均匀分布直接全图随机盲抽 N 个
            selected_indices = self.rng.choice(len(all_grid_points), size=self.n_task, replace=False)
            
        elif style == "all_close":
            # 只在距离基地近的格子池里不放回抽样
            candidate_mask = dists_to_base <= (self.world_size * 0.4)
            candidate_idx = np.where(candidate_mask)[0]
            # 防御性保底：万一候选格子不够，就放开全图抽
            size = min(self.n_task, len(candidate_idx))
            selected_indices = self.rng.choice(candidate_idx, size=size, replace=False)
            if len(selected_indices) < self.n_task:
                rem_idx = np.where(~candidate_mask)[0]
                more = self.rng.choice(rem_idx, size=self.n_task - len(selected_indices), replace=False)
                selected_indices = np.concatenate([selected_indices, more])
                
        elif style == "all_far":
            # 只在距离基地远的格子池里不放回抽样
            candidate_mask = dists_to_base >= (self.world_size * 0.6)
            candidate_idx = np.where(candidate_mask)[0]
            size = min(self.n_task, len(candidate_idx))
            selected_indices = self.rng.choice(candidate_idx, size=size, replace=False)
            # 保底机制同上
            if len(selected_indices) < self.n_task:
                rem_idx = np.where(~candidate_mask)[0]
                more = self.rng.choice(rem_idx, size=self.n_task - len(selected_indices), replace=False)
                selected_indices = np.concatenate([selected_indices, more])
                
        elif style == "clustered":
            # 随机选 2-4 个整数点作为簇中心
            n_centers = self.rng.integers(2, 5)
            center_idx = self.rng.choice(len(all_grid_points), size=n_centers, replace=False)
            centers = all_grid_points[center_idx]
            
            # 计算全图所有格点到最近一个簇中心的距离
            dist_to_centers = np.min(np.linalg.norm(all_grid_points[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=-1), axis=1)
            
            # 距离越近，被选中的概率权重（Weights）越高（采用高斯核映射）
            sigma = self.world_size * 0.08
            weights = np.exp(- (dist_to_centers ** 2) / (2 * sigma ** 2))
            weights /= np.sum(weights) # 归一化概率
            
            # 根据权重进行不放回抽样，天然形成整数网格上的高斯聚类！
            selected_indices = self.rng.choice(len(all_grid_points), size=self.n_task, replace=False, p=weights)

        positions = all_grid_points[selected_indices]
        self.rng.shuffle(positions)
        return positions


    # =====================================================
    # Observation (Graph，使用异构图，异构边)
    # =====================================================
    def get_obs(self):
        # ★ 修改点 1：时间锚点改为环境维护的全局当前时间
        t_anchor = self.current_global_time
        TIME_SCALE = 100.0
        
        # ==================== 1. UAV 特征 ====================
        # rel_time > 0 说明无人机时间在未来，正在忙
        # rel_time <= 0 说明它现在有空
        rel_time = np.arcsinh((self.uav_time - t_anchor) / TIME_SCALE)
        can_delivery = ((self.uav_type == 1) | (self.uav_type == 2)).astype(np.float32)
        can_recon = ((self.uav_type == 0) | (self.uav_type == 2)).astype(np.float32)
        
        is_exec = (self.uav_task_id != -1)
        
        # ★ 修改点 2：真正需要 PPO 在当前步发号施令的“立即可用”标识
        is_ready_now = (~is_exec) & (self.uav_time <= self.current_global_time)
        # 身上没任务，但因为某种原因时间还在未来的无人机
        is_waiting_for_future = (~is_exec) & (self.uav_time > self.current_global_time)
        time_until_free = np.maximum(0, self.uav_time - t_anchor) / TIME_SCALE
        time_overdue    = np.maximum(0, t_anchor - self.uav_time) / TIME_SCALE  
        uav_feats = np.column_stack([
            self.uav_pos[:, 0] / self.world_size,
            self.uav_pos[:, 1] / self.world_size,
            self.uav_energy / MAX_ENERGY,
            self.uav_resource / MAX_RESOURCE,
            np.arcsinh(time_until_free),   # 替换原来的rel_time
            np.arcsinh(time_overdue),      # 新增：等待依赖的代价
            can_delivery, can_recon,
            is_exec.astype(np.float32),
            is_ready_now.astype(np.float32),
            is_waiting_for_future.astype(np.float32)
        ])  # (n_uav, 11)

        # ==================== 2. Task 特征 (保持不变) ====================
        t_rel_time = np.arcsinh((self.task_curr_time - t_anchor) / TIME_SCALE)
        
        is_rec = (self.task_stage == self.T_STAGE["recon"])   
        is_str = (self.task_stage == self.T_STAGE["delivery"])  
        is_ass = (self.task_stage == self.T_STAGE["assess"])  
        is_done = (self.task_stage == self.T_STAGE["done"])   
        
        n_recon_workers = np.sum(self.task_recon_uavs, axis=0)
        n_assess_workers = np.sum(self.task_assess_uavs, axis=0)
        
        num_contrib = np.zeros(self.n_task, dtype=np.float32)
        num_contrib[is_rec] = n_recon_workers[is_rec] / self.max_contributer
        num_contrib[is_ass] = n_assess_workers[is_ass] / self.max_contributer
        num_contrib[is_str] = np.sum(self.task_assigned_uavs[:, is_str], axis=0) / self.max_contributer
        
        rem_time = np.full(self.n_task, 1.0, dtype=np.float32) 
        
        rec_mask = is_rec & (n_recon_workers > 0)
        if np.any(rec_mask):
            remaining_recon = self.task_recon_time[rec_mask] - self.task_recon_done[rec_mask]
            rem_time[rec_mask] = remaining_recon / n_recon_workers[rec_mask] / recon_efficeny / max_time_task
        
        ass_mask = is_ass & (n_assess_workers > 0)
        if np.any(ass_mask):
            remaining_assess = self.task_assess_time[ass_mask] - self.task_assess_done[ass_mask]
            rem_time[ass_mask] = remaining_assess / n_assess_workers[ass_mask] / assess_efficeny / max_time_task
        
        rem_time = np.clip(rem_time, 0.0, 1.0) 
        
        rem_res = np.zeros(self.n_task, dtype=np.float32)
        contrib_sum = np.sum(self.task_contributors, axis=0)
        rem_res[is_str] = np.maximum(0, self.task_req[is_str] - contrib_sum[is_str]) / MAX_RESOURCE
        
        stage_onehot = np.eye(4, dtype=np.float32)[self.task_stage]
        is_base_flag = np.zeros((self.n_task, 1), dtype=np.float32)
        task_time_until_ready = np.maximum(0, self.task_curr_time - t_anchor) / TIME_SCALE  # 任务还要多久才ready
        task_time_been_ready  = np.maximum(0, t_anchor - self.task_curr_time) / TIME_SCALE  # 任务ready了多久没人管
        task_feats = np.column_stack([
            self.task_pos[:, 0] / self.world_size,
            self.task_pos[:, 1] / self.world_size,
            num_contrib,
            np.arcsinh(task_time_until_ready),  # 替换原来的t_rel_time
            np.arcsinh(task_time_been_ready),   # 新增：紧迫程度
            rem_time, rem_res,
            stage_onehot, is_base_flag, self.task_tier_onehot
        ])  # (n_task, 15)
        
        base_feat = np.array([[
            BASE_POS[0] / self.world_size,  # pos_x
            BASE_POS[1] / self.world_size,  # pos_y
            0.0,   # num_contrib
            0.0,   # time_until_ready
            0.0,   # time_been_ready
            0.0,   # rem_time
            0.0,   # rem_res
            0.0, 0.0, 0.0, 1.0,  # stage_onehot: done
            1.0,   # is_base_flag
            0.0, 0.0,0.0  # tier_onehot 按你实际维度补齐
        ]], dtype=np.float32)
        
        full_task_feats = np.vstack([task_feats, base_feat])  # (n_task+1, 15)
        
        # ==================== 全局特征与边组装 (完全保留原有优秀逻辑) ====================
        MAX_UAV_LIMIT, MAX_TASK_LIMIT = 40, 100
        uav_scale = self.n_uav / MAX_UAV_LIMIT
        task_total_scale = self.n_task / MAX_TASK_LIMIT
        task_remain_scale = np.sum(~is_done) / MAX_TASK_LIMIT

        load_ratio = np.sum(~is_done)/max(self.n_uav,1)
        recon_scale = np.sum(is_rec) / MAX_TASK_LIMIT
        delivery_scale = np.sum(is_str) / MAX_TASK_LIMIT
        assess_scale = np.sum(is_ass) / MAX_TASK_LIMIT
        idle_uav_scale = np.sum((self.uav_task_id == -1) & (self.uav_time <= self.current_global_time)) / MAX_UAV_LIMIT
        total_delivery_req = np.maximum(1.0, np.sum(self.task_req))
        remaining_delivery_work = np.sum(np.maximum(0.0, self.task_req - np.sum(self.task_contributors, axis=0))) / total_delivery_req
        available_delivery_resource = np.sum(self.uav_resource[(self.uav_type == self.U_TYPE["delivery"]) | (self.uav_type == self.U_TYPE["combo"])])
        resource_pressure = np.clip(remaining_delivery_work / (available_delivery_resource / max(total_delivery_req, 1.0) + 1e-6), 0.0, 10.0) / 10.0
        
        global_broadcast = np.array([
            uav_scale,
            task_total_scale,
            task_remain_scale,
            load_ratio,
            idle_uav_scale,
        ], dtype=np.float32)
        uav_feats = np.concatenate([uav_feats, np.tile(global_broadcast, (self.n_uav, 1))], axis=-1)
        full_task_feats = np.concatenate([full_task_feats, np.tile(global_broadcast, (self.n_task + 1, 1))], axis=-1)

        # self.graph_data['uav'].x = torch.from_numpy(uav_feats).to(self.device)
        # self.graph_data['task'].x = torch.from_numpy(full_task_feats).to(self.device)

# ==================== 5 & 6. 组装轻量级 Numpy 字典返回 ====================
        # pair_mask 已由 reset()/step() 在状态定型后刷进 _pair_mask_cache，
        # 这里直接复用，不再重复计算（每步省一次全量 mask 推导）
        curr_mask = self._pair_mask_cache
        u_idx, t_idx = np.nonzero(curr_mask)
        
        if len(u_idx) > 0:
            all_t_pos = np.vstack([self.task_pos, BASE_POS])
            dist_raw = np.linalg.norm(self.uav_pos[u_idx] - all_t_pos[t_idx], axis=-1)
            dist = dist_raw / self.world_size
            eta = self.uav_time[u_idx] + np.ceil(dist_raw / time_gap)
            eta_norm = np.arcsinh((eta - self.current_global_time) / TIME_SCALE)
            task_ready_time = np.zeros_like(eta, dtype=np.float32)
            real_task = t_idx < self.n_task
            task_ready_time[real_task] = self.task_curr_time[t_idx[real_task]]
            wait_ready = np.maximum(0.0, task_ready_time - eta)
            wait_ready_norm = np.arcsinh(wait_ready / TIME_SCALE)
            uav_free_norm = np.arcsinh(np.maximum(0.0, self.uav_time[u_idx] - self.current_global_time) / TIME_SCALE)
            task_makespan = np.zeros_like(eta, dtype=np.float32)
            task_makespan[real_task] = self.task_makespan[t_idx[real_task]]
            task_makespan_norm = np.arcsinh((task_makespan - self.current_global_time) / TIME_SCALE)
            arrival_slack = np.zeros_like(eta, dtype=np.float32)
            arrival_slack[real_task] = task_makespan[real_task] - eta[real_task]
            arrival_slack_norm = np.arcsinh(arrival_slack / TIME_SCALE)
            already_committed = np.zeros_like(eta, dtype=np.float32)
            already_committed[real_task] = (self.uav_assigned_res[u_idx[real_task], t_idx[real_task]] > 0).astype(np.float32)
            task_has_participant = np.zeros_like(eta, dtype=np.float32)
            if np.any(real_task):
                participant_counts = (
                    np.sum(self.task_recon_uavs[:, t_idx[real_task]], axis=0) +
                    np.sum(self.task_assess_uavs[:, t_idx[real_task]], axis=0) +
                    np.sum(self.task_assigned_uavs[:, t_idx[real_task]], axis=0)
                )
                task_has_participant[real_task] = (participant_counts > 0).astype(np.float32)
            u2t_edges = np.vstack([u_idx, t_idx])
            t2u_edges = np.vstack([t_idx, u_idx])
            attrs = np.column_stack([
                dist, eta_norm, wait_ready_norm, uav_free_norm,
                task_makespan_norm, arrival_slack_norm,
                already_committed, task_has_participant
            ])
        else:
            u2t_edges = np.empty((2, 0), dtype=np.int64)
            t2u_edges = np.empty((2, 0), dtype=np.int64)
            attrs = np.empty((0, 8), dtype=np.float32)
        
        # 返回纯 Python 字典 + Numpy 数组，极大降低跨进程通信开销
        obs_dict = {
            "uav_x": uav_feats.astype(np.float32),
            "task_x": full_task_feats.astype(np.float32),
            "u2t_edges": u2t_edges.astype(np.int64),
            "t2u_edges": t2u_edges.astype(np.int64),
            "edge_attrs": attrs.astype(np.float32)
        }
        return obs_dict

    def step(self, action, current_iter):
        """
        异步事件驱动的全局环境步进函数 (Asynchronous Event-Driven Step)
        """
        uav_id = int(action["uav"]) if isinstance(action, dict) else int(action[0])
        task_id = int(action["task"]) if isinstance(action, dict) else int(action[1])
        res_idx = int(action["res"]) if isinstance(action, dict) else int(action[2])
        step_reward = 0.0
        self.env_done = False
        # 跳过动作(uav_id==n_uav)不进入下方赋值分支；默认 True 使时间循环推进到下一事件
        is_skip = True
    
        # ★ 中止标志
        invalid_action = 0
        deadlock_flag = False
        crash_flag = False
        timeout_flag = False
        invalid_termination_flag = False
    
        prev_stages = self.task_stage.copy()
        prev_contrib = np.sum(self.task_contributors, axis=0)
        prev_potential = self._makespan_potential()
    
        if uav_id == self.n_uav:
            # skip action
            pass
        else:
            prev_makespan = np.max(self.task_makespan)
            old_task_id = self.uav_task_id[uav_id]
            is_skip = False
    
            if old_task_id == -1:
                at_base = np.linalg.norm(self.uav_pos[uav_id] - BASE_POS) <= 1e-6
    
                if task_id == self.n_task and not at_base:
                    step_reward += self._handle_return(uav_id)
    
                elif task_id == self.n_task and at_base:
                    is_skip = True
    
                else:
                    stage = self.task_stage[task_id]
    
                    # ★ 统一合法性检查：类型 + 资源 + 未完成
                    is_delivery_u = (self.uav_type[uav_id] == self.U_TYPE["delivery"]) or \
                                  (self.uav_type[uav_id] == self.U_TYPE["combo"])
                    is_recon_u = (self.uav_type[uav_id] == self.U_TYPE["recon"]) or \
                                 (self.uav_type[uav_id] == self.U_TYPE["combo"])
                    is_delivery_t = (stage == self.T_STAGE["delivery"])
                    is_recon_t = (stage == self.T_STAGE["recon"])
                    is_assess_t = (stage == self.T_STAGE["assess"])
                    is_done_t = (stage == self.T_STAGE["done"])
    
                    type_ok = (is_delivery_u and is_delivery_t) or \
                              (is_recon_u and (is_recon_t or is_assess_t))
                    res_ok = (not is_delivery_t) or (self.uav_resource[uav_id] > 0)
                    not_done = not is_done_t
    
                    if not (type_ok and res_ok and not_done):
                        # ★ 非法动作 → 立即终止
                        invalid_action = 1
                        invalid_termination_flag = True
                        self.env_done = True
                        step_reward -= 50.0
                        self.step_count += 1
                        completed_count = np.sum(self.task_stage == self.T_STAGE["done"])
                        step_reward = np.clip(step_reward, -50.0, 100.0) / 50.0
                        return self.get_obs(), step_reward, True, {
                            "feasible": False,
                            "completed_tasks": completed_count,
                            "makespan": 8000,
                            "invalid_action": 1,
                            "deadlock": False,
                            "crash": False,
                            "timeout": False,
                            "invalid_termination": True,
                        }
    
                    # ★ 合法动作 → 正常处理
                    if stage == self.T_STAGE["recon"]:
                        step_reward += self._handle_recon(uav_id, task_id, earliest_start=self.task_curr_time[task_id])
                    elif stage == self.T_STAGE["delivery"]:
                        step_reward += self._handle_delivery(uav_id, task_id, res_idx, current_iter, earliest_start=self.task_curr_time[task_id])
                    elif stage == self.T_STAGE["assess"]:
                        step_reward += self._handle_assess(uav_id, task_id, earliest_start=self.task_curr_time[task_id])
    
            else:
                # ★ PPO 试图对忙碌 UAV 下命令 → 非法动作 → 立即终止
                invalid_action = 1
                invalid_termination_flag = True
                self.env_done = True
                step_reward -= 50.0
                self.step_count += 1
                completed_count = np.sum(self.task_stage == self.T_STAGE["done"])
                step_reward = np.clip(step_reward, -50.0, 100.0) / 50.0
                return self.get_obs(), step_reward, True, {
                    "feasible": False,
                    "completed_tasks": completed_count,
                    "makespan": 8000,
                    "invalid_action": 1,
                    "deadlock": False,
                    "crash": False,
                    "timeout": False,
                    "invalid_termination": True,
                }
    
        # ------------------------------------------------------------------
        # 3. 异步环境的心脏：事件结算与时间大跳跃
        # ------------------------------------------------------------------
        current_mask = None   # 循环内每次迭代都会因时间跳跃而重新计算，break 后复用最后一次结果
        while True:
            self._check_and_settle_events()
    
            if np.all(self.task_stage == self.T_STAGE["done"]):
                self.env_done = True
                # settle 刚把任务翻成 done，先刷新缓存再 break，
                # 保证终局 get_obs 用的是终局状态的 mask
                self.pair_mask()
                break
    
            current_mask = self.pair_mask()
            actionable_uavs = self._get_true_actionable_uavs(current_mask)
    
            if len(actionable_uavs) > 0 and not is_skip:
                break
            else:
                is_skip = False
                candidate_times = []
                if len(actionable_uavs) > 1:
                    step_reward -= 0.1
    
                recon_assess_uavs = np.where(
                    (self.uav_task_id != -1)
                )[0]
                if len(recon_assess_uavs) > 0:
                    candidate_times.append(np.min(self.uav_time[recon_assess_uavs]))
    
                pending_deliverys = self.task_delivery_end[
                    (self.task_stage == self.T_STAGE["delivery"]) &
                    (self.task_delivery_end > self.current_global_time) &
                    (np.sum(self.task_contributors, axis=0) >= self.task_req)
                ]
                if len(pending_deliverys) > 0:
                    candidate_times.append(np.min(pending_deliverys))
    
                if len(candidate_times) > 0:
                    self.current_global_time = min(candidate_times)
                else:
                    break
    
        # ------------------------------------------------------------------
        # 4. 奖励塑形
        # ------------------------------------------------------------------
        curr_potential = self._makespan_potential()
        step_reward += (prev_potential - curr_potential) * MAKESPAN_PENALTY
    
        # ------------------------------------------------------------------
        # 5. 边界检测与终局计算
        # ------------------------------------------------------------------
        # 坠毁检测
        dist_to_base = np.linalg.norm(self.uav_pos - BASE_POS, axis=-1)
        if np.any(self.uav_energy < ENERGY_PER_UNIT_DIST * dist_to_base):
            completed_count = np.sum(self.task_stage == self.T_STAGE["done"])
            crash_flag = True
            self.step_count += 1
            return self.get_obs(), -5.0, True, {
                "feasible": False,
                "completed_tasks": completed_count,
                "makespan": 8000,
                "invalid_action": invalid_action,
                "deadlock": False,
                "crash": True,
                "timeout": False,
                "invalid_termination": False,
            }
    
        # 复用 while 循环最后一次迭代的 mask：break 之后到此处状态未再变化。
        # 仅当循环因「全部完成」提前退出时 current_mask 仍为 None，
        # 而那种情况走不到下面的死锁 elif 分支
        curr_makespan = np.max(self.task_makespan)

        if np.all(self.task_stage == self.T_STAGE["done"]):
            # 全部完成
            self.env_done = True
            final_makespan = np.max(self.task_makespan)
            BASELINE_MAKESPAN = 5000
            MAKESPAN_WEIGHT = 0.05
            makespan_bonus = max(0, BASELINE_MAKESPAN - final_makespan) * MAKESPAN_WEIGHT
            step_reward += 50.0 + makespan_bonus
            curr_makespan = final_makespan
    
        elif current_mask is None or not current_mask.any():
            # ★ 死锁：所有 UAV 对所有任务和基地都不可选
            # （current_mask 为 None 说明循环因全部完成提前退出，此时走不到这里；防御性兜底）
            self.env_done = True
            step_reward -= 50.0
            curr_makespan = 8000
            deadlock_flag = True
    
        elif self.step_count >= self.max_steps:
            # 超时
            self.env_done = True
            step_reward -= 50.0
            curr_makespan = 8000
            timeout_flag = True
    
        self.step_count += 1
        completed_count = np.sum(self.task_stage == self.T_STAGE["done"])
    
        step_reward = np.clip(step_reward, -50.0, 100.0) / 50.0
    
        return self.get_obs(), step_reward, self.env_done, {
            "feasible": True,
            "completed_tasks": completed_count,
            "makespan": curr_makespan,
            "invalid_action": invalid_action,
            "deadlock": deadlock_flag,
            "crash": crash_flag,
            "timeout": timeout_flag,
            "invalid_termination": invalid_termination_flag,
        }
    # =====================================================
    # 下方是独立的物理处理器 (Handlers)
    # =====================================================

    def _predictive_deadlock_check(self):
        """
        用 predictive mask 独立验算是否死锁，不受当前 mask_mode 影响。
        返回 True 表示 predictive mask 认为无任何可行动作。
        ⚠️ 注意：pair_mask() 会覆写 _pair_mask_cache；若当前不是 predictive 模式，
        调用后需再执行一次 self.pair_mask() 把缓存刷回原模式的结果，
        否则 get_obs/get_action_mask 会静默拿到 predictive 模式的 mask。
        """
        saved_mode = self.mask_mode
        self.mask_mode = "predictive"
        pred_mask = self.pair_mask()
        self.mask_mode = saved_mode
        return not pred_mask.any()


    def _settle_delivery(self, t_id):
        """Delivery结算：统一处理所有参与者的时间线，推进阶段到assess"""
        delivery_end = self.task_delivery_end[t_id]
        participants = np.where(self.task_assigned_uavs[:, t_id])[0]
        
        for uid in participants:
            dist = math.hypot(
                self.uav_pos[uid, 0] - self.task_pos[t_id, 0],
                self.uav_pos[uid, 1] - self.task_pos[t_id, 1]
            )
            travel_t = math.ceil(dist / time_gap)
            my_arr = self.uav_time[uid] + travel_t
            
            # 时间线记录
            self.uav_timeline[uid].append((self.uav_time[uid], my_arr, t_id, "travel"))
            self.uav_energy[uid] -= math.ceil(ENERGY_PER_UNIT_DIST * travel_t)
            self.uav_pos[uid] = self.task_pos[t_id].copy()
            
            if my_arr < self.task_makespan[t_id]:
                # 早到了要等最晚的人
                self.uav_timeline[uid].append((
                    my_arr, 
                    self.task_makespan[t_id], 
                    t_id, "wait"
                ))
            
            self.uav_timeline[uid].append((
                self.task_makespan[t_id],
                delivery_end, 
                t_id, "delivery"
            ))
            self.uav_energy[uid] -= self.task_delivery_time[t_id] * DELIVERY_ENERGY_COST
            
            # 释放无人机
            self.uav_time[uid] = delivery_end
            self.uav_task_id[uid] = -1
            self.uav_busy[uid] = False
            self.uav_assigned_res[uid, t_id] = 0
            self.task_assigned_uavs[uid, t_id] = False
            # 级联刷新这架飞机承诺的其他delivery任务
            other_deliverys = np.where(self.uav_assigned_res[uid] > 0)[0]
            for ot_id in other_deliverys:
                self._recompute_delivery_makespan(ot_id)
        
        # 推进阶段
        self.task_stage[t_id] = self.T_STAGE["assess"]
        self.task_curr_time[t_id] = delivery_end
        self.task_delivery_end[t_id] = delivery_end  # 清除闹钟
        self.task_delivery_arrivals[t_id].clear()

    def _settle_recon_assess(self):
        """Advance reconstruction/assessment tasks without per-task Python loops."""
        current_time = self.current_global_time

        # Recon
        recon_mask = self.task_stage == self.T_STAGE["recon"]
        recon_workers = np.sum(self.task_recon_uavs, axis=0, dtype=np.int32)
        recon_dt = current_time - self.task_curr_time
        recon_active = recon_mask & (recon_workers > 0) & (recon_dt > 0.0)

        if np.any(recon_active):
            progress = (
                recon_dt[recon_active]
                * recon_workers[recon_active]
                * recon_efficeny
            )
            self.task_recon_done[recon_active] = np.minimum(
                self.task_recon_done[recon_active] + progress,
                self.task_recon_time[recon_active],
            )
            self.task_curr_time[recon_active] = current_time

        # Assess
        assess_mask = self.task_stage == self.T_STAGE["assess"]
        assess_workers = np.sum(self.task_assess_uavs, axis=0, dtype=np.int32)
        assess_dt = current_time - self.task_curr_time
        assess_active = assess_mask & (assess_workers > 0) & (assess_dt > 0.0)

        if np.any(assess_active):
            progress = (
                assess_dt[assess_active]
                * assess_workers[assess_active]
                * assess_efficeny
            )
            self.task_assess_done[assess_active] = np.minimum(
                self.task_assess_done[assess_active] + progress,
                self.task_assess_time[assess_active],
            )
            self.task_curr_time[assess_active] = current_time



    def _check_and_settle_events(self):

        # ── 先推进所有recon/assess的当前进度 ──
        self._settle_recon_assess()

        # ==========================================================
        # 1. 任务状态结算
        # ==========================================================

        # ── A. Recon -> Delivery（进度驱动） ──
        recon_done = np.where(
            (self.task_stage == self.T_STAGE["recon"]) &
            (self.task_recon_done >= self.task_recon_time)
        )[0]
        for t_id in recon_done:
            self.task_stage[t_id] = self.T_STAGE["delivery"]
            self.task_curr_time[t_id] = self.current_global_time
            # worker释放交给第2部分统一处理

        # ── B. Delivery -> Assess（事件驱动，不变） ──
        for t_id in range(self.n_task):
            if self.task_stage[t_id] != self.T_STAGE["delivery"]:
                continue
            if self.task_delivery_end[t_id] <= 0:
                continue
            time_ready = self.current_global_time >= self.task_delivery_end[t_id]
            res_ready = np.sum(self.task_contributors[:, t_id]) >= self.task_req[t_id]
            if time_ready and res_ready:
                self._settle_delivery(t_id)

        # ── C. Assess -> Done（进度驱动） ──
        assess_done = np.where(
            (self.task_stage == self.T_STAGE["assess"]) &
            (self.task_assess_done >= self.task_assess_time)
        )[0]
        for t_id in assess_done:
            self.task_stage[t_id] = self.T_STAGE["done"]
            self.task_curr_time[t_id] = self.current_global_time

        # ==========================================================
        # 2. 无人机释放（不变）
        # ==========================================================
        finished_uavs = np.where(
            (self.uav_time <= self.current_global_time) &
            (self.uav_task_id != -1)
        )[0]
        for u_id in finished_uavs:
            self.uav_task_id[u_id] = -1
            self._update_delivery_makespan(u_id)

        busy_but_free = np.where(
            (self.uav_time <= self.current_global_time) &
            (self.uav_busy == True)
        )[0]
        for u_id in busy_but_free:
            self.uav_busy[u_id] = False
    # =====================================================
    # 投递任务 makespan 级联更新
    # =====================================================
 
    def _update_delivery_makespan(self, u_id):
        """Update all delivery tasks committed to u_id in one vectorized pass."""
        affected = (
            (self.uav_assigned_res[u_id] > 0)
            & (self.task_stage == self.T_STAGE["delivery"])
        )
        task_ids = np.flatnonzero(affected)
        if task_ids.size == 0:
            return

        delta = self.uav_pos[:, None, :] - self.task_pos[task_ids][None, :, :]
        dist = np.sqrt(np.sum(delta * delta, axis=-1))
        travel_t = np.ceil(dist / time_gap)
        arrivals = self.uav_time[:, None] + travel_t

        committed = self.task_assigned_uavs[:, task_ids]
        arrivals = np.where(committed, arrivals, -np.inf)

        new_makespan = np.max(arrivals, axis=0)
        self.task_makespan[task_ids] = new_makespan
        self.task_delivery_end[task_ids] = (
            new_makespan + self.task_delivery_time[task_ids]
        )
    
    def _recompute_delivery_makespan(self, t_id):
        """Recompute one delivery task's synchronization makespan without a UAV loop."""
        committed = self.task_assigned_uavs[:, t_id]
        if not np.any(committed):
            return

        uav_idx = np.flatnonzero(committed)
        delta = self.uav_pos[uav_idx] - self.task_pos[t_id]
        dist = np.sqrt(np.sum(delta * delta, axis=1))
        travel_t = np.ceil(dist / time_gap)
        arrivals = self.uav_time[uav_idx] + travel_t

        new_makespan = np.max(arrivals)
        self.task_makespan[t_id] = new_makespan
        self.task_delivery_end[t_id] = (
            new_makespan + self.task_delivery_time[t_id]
        )
    
        # =====================================================
        # 修改后的 _handle_return
        # 回基地后 uav_time 变了，也要级联更新
        # =====================================================
 
    def _handle_return(self, uav_id,early_start=0):
        dist      = math.hypot(self.uav_pos[uav_id, 0] - BASE_POS[0],
                               self.uav_pos[uav_id, 1] - BASE_POS[1])
        travel_time = math.ceil(dist / time_gap)
        arr_t       = self.uav_time[uav_id] + travel_time
        res_end_t   = arr_t + math.ceil(RESUPPLY_TIME / time_gap)
 
        self.uav_timeline[uav_id].append((self.uav_time[uav_id], arr_t,     'Base', "travel"))
        self.uav_timeline[uav_id].append((arr_t,                  res_end_t, 'Base', "resupply"))
 
        self.uav_time[uav_id]   = res_end_t
        self.uav_energy[uav_id] = self.max_energy
        self.uav_pos[uav_id]    = BASE_POS
 
        assigned_out            = np.sum(self.uav_assigned_res[uav_id])
        self.uav_resource[uav_id] = self.max_resource - assigned_out
 
        # ★ uav_time 变了，级联更新其承诺的投递任务
        self._update_delivery_makespan(uav_id)
 
        if not self.uav_busy[uav_id]:
            self.uav_task_id[uav_id] = -1
 
        return 0
 
 

    def _handle_recon(self, uav_id, task_id,earliest_start=0):
        return self._handle_continuous_stage(
            u_id=uav_id, 
            t_id=task_id, 
            stage_name="recon", 
            uav_mask_matrix=self.task_recon_uavs,   # 🚀 直接传矩阵引用
            done_arr=self.task_recon_done,          # 🚀 直接传矩阵引用
            time_arr=self.task_recon_time,          # 🚀  直接传矩阵引用
            eff=recon_efficeny, 
            cost=RECON_ENERGY_COST, 
            next_stg=self.T_STAGE["delivery"],
            earliest_start=earliest_start  # ★ 侦察阶段的最早开始时刻是当前全局时间
        )

    def _handle_assess(self, uav_id, task_id,earliest_start=0):
        return self._handle_continuous_stage(
            u_id=uav_id, 
            t_id=task_id, 
            stage_name="assess", 
            uav_mask_matrix=self.task_assess_uavs,  # 🚀 直接传矩阵引用
            done_arr=self.task_assess_done,         # 🚀 直接传矩阵引用
            time_arr=self.task_assess_time,         # 🚀 直接传矩阵引用
            eff=assess_efficeny, 
            cost=ASSESS_ENERGY_COST, 
            next_stg=self.T_STAGE["done"], 
            earliest_start=earliest_start  # ★ 评估阶段的最早开始时刻是当前全局时间
        )
 
    def _handle_continuous_stage(self, u_id, t_id, stage_name, uav_mask_matrix,
                                done_arr, time_arr, eff, cost, next_stg,
                                earliest_start=0):
        # 1. 计算旅行时间和理论到达时刻
        dist = math.hypot(self.uav_pos[u_id, 0] - self.task_pos[t_id, 0],
                        self.uav_pos[u_id, 1] - self.task_pos[t_id, 1])
        travel_t = math.ceil(dist / time_gap)
        arrival_t = self.uav_time[u_id] + travel_t
        
        working_uavs = np.where(uav_mask_matrix[:, t_id])[0]

        # =====================================================================
        # ── 情况 A：第一个到达（开荒者） ────────────────────────────────
        # =====================================================================
        if len(working_uavs) == 0:
            # ★ 修复：任务的实际开始时间 = max(到达时间, 任务可开始时间)
            actual_start = max(arrival_t, earliest_start)
            
            # 如果到达时间早于任务开始时间，需要等待
            if arrival_t < actual_start:
                self.uav_timeline[u_id].append((self.uav_time[u_id], arrival_t, t_id, "travel"))
                self.uav_timeline[u_id].append((arrival_t, actual_start, t_id, "wait"))
            else:
                self.uav_timeline[u_id].append((self.uav_time[u_id], actual_start, t_id, "travel"))
            
            # 扣旅行能耗
            self.uav_energy[u_id] -= math.ceil(ENERGY_PER_UNIT_DIST * travel_t)
            
            self.uav_pos[u_id] = self.task_pos[t_id].copy()
            self.uav_task_id[u_id] = t_id
            uav_mask_matrix[u_id, t_id] = True
            self.task_curr_time[t_id] = actual_start

            # 计算预期完工时间
            remaining = time_arr[t_id] - done_arr[t_id]
            exp_work_time = math.ceil(remaining / eff)
            new_exp_finish = actual_start + exp_work_time
            
            # 预扣费和工作排期
            self.uav_timeline[u_id].append((actual_start, new_exp_finish, t_id, stage_name))
            self.uav_energy[u_id] -= cost * exp_work_time
            
            # 时钟推演
            self.uav_time[u_id] = new_exp_finish
            self.task_makespan[t_id] = new_exp_finish
            self._update_delivery_makespan(u_id)
            
            return 0.0

        # =====================================================================
        # ── 任务已有老员工，需推演老员工进度 ──────────────────────────────
        # =====================================================================
        t_curr = self.task_curr_time[t_id]
        n_working = len(working_uavs)
        remaining_before = time_arr[t_id] - done_arr[t_id]
        
        # ★ 修复1：新员工的到达时间可能早于当前任务开始时间
        actual_start = max(arrival_t, t_curr, earliest_start)
        
        # 计算新员工到来前的进度推进
        if actual_start > t_curr:
            # 有新进度产生
            elapsed = actual_start - t_curr
            done_arr[t_id] += elapsed * n_working * eff
            
            # 重新计算剩余工作量
            remaining_after_arrival = time_arr[t_id] - done_arr[t_id]
            
            # 如果已经完成了，直接返回（不需要新员工了）
            if remaining_after_arrival <= 0:
                # 任务已经完成，新员工白跑一趟
                self.uav_energy[u_id] -= math.ceil(ENERGY_PER_UNIT_DIST * travel_t)
                # 给予负奖励，或者记录浪费
                return -1.0
        else:
            # 新员工到达时任务还没开始（等待 earliest_start 或老员工未到）
            remaining_after_arrival = remaining_before
        
        # 计算原有预期完成时间（无新员工时）
        exp_work_old = math.ceil(remaining_before / n_working / eff) if remaining_before > 0 else 0
        exp_finish_old = t_curr + exp_work_old
        
        # =====================================================================
        # ── 情况 B：团队中途加入（动态拼单，提升效率） ────────────────────
        # =====================================================================
        # 1. 新员工就位，扣除路程能耗
        if arrival_t < actual_start:
            self.uav_timeline[u_id].append((self.uav_time[u_id], arrival_t, t_id, "travel"))
            self.uav_timeline[u_id].append((arrival_t, actual_start, t_id, "wait"))
        else:
            self.uav_timeline[u_id].append((self.uav_time[u_id], actual_start, t_id, "travel"))
        
        self.uav_energy[u_id] -= math.ceil(ENERGY_PER_UNIT_DIST * travel_t)
        self.uav_pos[u_id] = self.task_pos[t_id].copy()
        self.uav_task_id[u_id] = t_id
        uav_mask_matrix[u_id, t_id] = True

        # 2. 联合估算：新员工加入后，效率提升
        new_len = n_working + 1
        new_exp_work = math.ceil(remaining_after_arrival / new_len / eff) if remaining_after_arrival > 0 else 0
        new_exp_finish = actual_start + new_exp_work

        # 3. 老员工 Timeline 截断与能耗"退款"
        if new_exp_finish < exp_finish_old:
            time_saved = exp_finish_old - new_exp_finish
            for v in working_uavs:
                self.uav_energy[v] += cost * time_saved  # 退款
                # 更新老员工的 timeline
                for i in range(len(self.uav_timeline[v]) - 1, -1, -1):
                    entry = self.uav_timeline[v][i]
                    if entry[2] == t_id and entry[3] == stage_name:
                        self.uav_timeline[v][i] = (entry[0], new_exp_finish, t_id, stage_name)
                        break

        # 4. 新员工的预扣费与计划排期
        if new_exp_work > 0:
            self.uav_timeline[u_id].append((actual_start, new_exp_finish, t_id, stage_name))
            self.uav_energy[u_id] -= cost * new_exp_work

        # 5. 时钟推演对齐
        working_uavs_after = np.where(uav_mask_matrix[:, t_id])[0]
        for v in working_uavs_after:
            self.uav_time[v] = new_exp_finish
            self._update_delivery_makespan(v)

        self.task_curr_time[t_id] = actual_start
        self.task_makespan[t_id] = new_exp_finish
        
        # 6. 封口判定
        if new_len >= self.max_contributer or remaining_after_arrival <= 0.05 * time_arr[t_id]:
            done_arr[t_id] = time_arr[t_id]

        return 0.0

    def _handle_delivery(self, u_id, t_id, res_idx, current_iter,earliest_start=0):
        curr_contrib = np.sum(self.task_contributors[:, t_id])
        rem_req = self.task_req[t_id] - curr_contrib

        if rem_req <= 0: return 0.0
        act_prov = min(res_idx, self.uav_resource[u_id])
        act_prov = min(act_prov, rem_req)  # 不超过需求
        act_prov = int(act_prov)
                
        # 安全断言防爆
        if act_prov <= 0: 
            return -20.0

        self.uav_resource[u_id] -= act_prov
        self.uav_assigned_res[u_id, t_id] += act_prov
        self.uav_busy[u_id] = True
        
        self.task_contributors[u_id, t_id] = self.uav_assigned_res[u_id, t_id]
        self.task_assigned_uavs[u_id, t_id] = True
        self.task_delivery_arrivals[t_id].append(u_id)
        
        dist = math.hypot(self.uav_pos[u_id, 0]-self.task_pos[t_id, 0], self.uav_pos[u_id, 1]-self.task_pos[t_id, 1])
        self.task_makespan[t_id] = max(self.task_makespan[t_id], self.uav_time[u_id] + math.ceil(dist/time_gap))
        self.task_delivery_end[t_id] = self.task_makespan[t_id] + self.task_delivery_time[t_id]
        return 0.0
    
    def _makespan_potential(self):
        unfinished = self.task_stage != self.T_STAGE["done"]
        if not np.any(unfinished):
            return 0.0

        times = self.task_makespan.astype(np.float32).copy()

        is_recon = self.task_stage == self.T_STAGE["recon"]
        is_delivery = self.task_stage == self.T_STAGE["delivery"]
        is_assess = self.task_stage == self.T_STAGE["assess"]

        unstarted = unfinished & (times <= 0)
        times[unstarted] = self.current_global_time + 100.0

        # recon / assess 是连续执行阶段，预计完成时刻不能早于当前时间
        cont_started = unfinished & (times > 0) & (is_recon | is_assess)
        times[cont_started] = np.maximum(times[cont_started], self.current_global_time)

        # delivery 阶段单独处理
        delivery_tasks = unfinished & is_delivery
        if np.any(delivery_tasks):
            contrib = np.sum(self.task_contributors, axis=0)
            req = np.maximum(self.task_req, 1.0)
            res_ready = contrib >= self.task_req
            res_gap_ratio = np.maximum(0.0, self.task_req - contrib) / req

            # 资源已满足：用delivery_end作为预计完成时间
            ready_delivery = delivery_tasks & res_ready
            times[ready_delivery] = np.maximum(
                self.task_delivery_end[ready_delivery],
                self.current_global_time
            )

            # 资源未满足：它没有完整完成时间，给一个带缺口惩罚的估计
            pending_delivery = delivery_tasks & (~res_ready)
            times[pending_delivery] = self.current_global_time + 100.0 * res_gap_ratio[pending_delivery]

        active_times = times[unfinished]

        tau = 50.0
        m = np.max(active_times)
        soft_makespan = m + tau * np.log(np.mean(np.exp((active_times - m) / tau)))

        return soft_makespan + 0.05 * np.mean(active_times)


    def _is_recon_closed(self, task_id=None):
        """返回 bool 数组 (n_task,) 或单个bool"""
        if task_id is None:
            # 向量化版本，供mask批量使用
            n_workers = np.sum(self.task_recon_uavs, axis=0)
            return (
                (n_workers >= self.max_contributer) |
                (self.task_recon_done >= 0.95 * self.task_recon_time)
            )
        else:
            n_workers = np.sum(self.task_recon_uavs[:, task_id])
            return (
                n_workers >= self.max_contributer or
                self.task_recon_done[task_id] >= 0.95 * self.task_recon_time[task_id]
            )

    def _is_assess_closed(self, task_id=None):
        if task_id is None:
            n_workers = np.sum(self.task_assess_uavs, axis=0)
            return (
                (n_workers >= self.max_contributer) |
                (self.task_assess_done >= 0.95 * self.task_assess_time)
            )
        else:
            n_workers = np.sum(self.task_assess_uavs[:, task_id])
            return (
                n_workers >= self.max_contributer or
                self.task_assess_done[task_id] >= 0.95 * self.task_assess_time[task_id]
            )
        

    def _predictive_pair_mask(self, energy_guard=False):
        """
        计算异构多UAV与多任务之间的双向动态掩码矩阵 (完全适配异步时间推进与资源承诺机制)
        返回维度: (n_uav, n_task + 1)，其中最后一列为返回基地的 base_mask
        energy_guard=True 时额外做任务列的能量可行性预判（predictive_eg 模式）：
        去得起 + 干得起 + 干完还回得来基地，否则该 (uav, task) 对非法
        """
        # =====================================================================
        # 1. 空间距离计算
        # =====================================================================
        delta_pos = self.uav_pos[:, np.newaxis, :] - self.task_pos[np.newaxis, :, :]
        dist_matrix = np.sqrt(np.sum(delta_pos * delta_pos, axis=-1))
        
        # =====================================================================
        # 2. 机型与任务阶段的硬匹配 (Type-Stage Alignment)
        # =====================================================================
        is_recon_u = (self.uav_type == self.U_TYPE["recon"])
        is_delivery_u = (self.uav_type == self.U_TYPE["delivery"])
        is_combo_u = (self.uav_type == self.U_TYPE["combo"])
        
        is_recon_t = (self.task_stage == self.T_STAGE["recon"])
        is_delivery_t = (self.task_stage == self.T_STAGE["delivery"])
        is_assess_t = (self.task_stage == self.T_STAGE["assess"])
        is_done_t = (self.task_stage == self.T_STAGE["done"])

        # 侦察/评估阶段：Recon 和 Combo 均可执行
        recon_assess_valid = (is_recon_u | is_combo_u)[:, np.newaxis] & (is_recon_t | is_assess_t)[np.newaxis, :]
        # 投递阶段：Delivery 和 Combo 均可执行
        delivery_valid = (is_delivery_u | is_combo_u)[:, np.newaxis] & is_delivery_t[np.newaxis, :]
        
        type_match_mask = recon_assess_valid | delivery_valid
        
        # =====================================================================
        # 3. 物资资源底线校验 (Resource Depletion Check)
        # =====================================================================
        # 如果任务处于 Delivery 阶段，无人机必须还有可用资源（物资量 > 0）
        has_res = (self.uav_resource > 1e-6)[:, np.newaxis]
        resource_valid_mask = ~(is_delivery_t[np.newaxis, :] & ~has_res)

        # =====================================================================
        # 4. 全局死锁预判 (Deadlock Prevention) 
        # =====================================================================
        assigned_count = np.sum(self.uav_assigned_res > 0, axis=1)
        avail_uav_mask = ((is_delivery_u | is_combo_u) & (self.uav_resource > 0) & (assigned_count < self.k))
        
        req_rem = self.task_req - np.sum(self.task_contributors, axis=0)
        deadlock_mask = np.zeros(self.n_task, dtype=bool)
        delivery_tasks_idx = np.where(is_delivery_t)[0] # 获取所有投递任务的索引
        if len(delivery_tasks_idx) > 0:
            # 1. 扩展维度以适配广播机制
            # avail_uav_mask 扩展为 (n_uav, n_delivery_tasks)
            avail_expanded = avail_uav_mask[:, np.newaxis] 
            # task_assigned_uavs 提取投递任务列，形状同样为 (n_uav, n_delivery_tasks)
            assigned_expanded = self.task_assigned_uavs[:, delivery_tasks_idx]
            
            # 2. 一次性计算所有投递任务的有效资源池掩码
            # 利用按位或(|)操作，满足任一条件即为 True
            valid_pool_mask_2d = avail_expanded | assigned_expanded 
            
            # 3. 计算每个投递任务对应的剩余资源池总和
            # 将 uav_resource 扩展为列向量 (n_uav, 1)，与掩码相乘后沿 axis=0 求和
            remaining_pool_sum = np.sum(self.uav_resource[:, np.newaxis] * valid_pool_mask_2d, axis=0)
            
            # 4. 批量判断是否发生死锁
            deadlock_mask[delivery_tasks_idx] = remaining_pool_sum < req_rem[delivery_tasks_idx]
        # --- 向量化逻辑结束 ---

        not_deadlock_mask = ~deadlock_mask[np.newaxis, :]

        # =====================================================================
        # 5. 异步合作控制：个体过载保护与任务防刷单 (Coop & Deduplication)
        # =====================================================================
        # (1) Delivery 挂载上限保护（Recon / Assess 阶段不受此约束！）
        is_delivery_committed_max = (assigned_count > self.k)
        # 允许追加：即便挂架全占满，如果是之前已经承诺过的 Delivery 任务，依然允许继续输出
        delivery_overload_mask = ~is_delivery_committed_max[:, np.newaxis] | (self.uav_assigned_res > 0)
        
        overload_protect_mask = np.ones((self.n_uav, self.n_task), dtype=bool)
        overload_protect_mask[:, is_delivery_t] = delivery_overload_mask[:, is_delivery_t]
        
        # (2) 动态任务协同防重复（防止单机在异步时间轴中分身）
        # 历史记录：查明这架无人机是否已经在某个任务里了（包括已承诺的Delivery，或正在飞行的阶段）
        
        is_single_phase_t = is_recon_t | is_assess_t
        
        # 约束：同一架飞机不能对同一个 Recon/Assess 任务套娃式下单。
        # 注意：这里完全放开其他空闲飞机对该任务的"拼单"选择权！
        uav_busy_history = (self.uav_task_id[:, np.newaxis] == np.arange(self.n_task)[np.newaxis, :])
        no_repeat_mask = ~(uav_busy_history & is_single_phase_t[np.newaxis, :])
        # =====================================================================
        # 5.5 封口判定：进度满的recon/assess任务不再接受新人,资源满足该阶段也不分配
        # =====================================================================
        recon_closed = self._is_recon_closed() & is_recon_t    # (n_task,)
        assess_closed = self._is_assess_closed() & is_assess_t  # (n_task,)
        delivery_closed = (np.sum(self.task_contributors, axis=0) >= self.task_req) & is_delivery_t
        not_closed_mask = ~(recon_closed | assess_closed | delivery_closed)
        # =====================================================================
        # 5.6 异步时间窗口兜底校验 (ETA Validity Check)
        # =====================================================================
        # 逻辑：对于 recon / assess 任务，如果无人机赶到时，该任务预计已经结束，则禁止前往（防无效奔波）
        # 如果你的代码中每架飞机速度不一样，可以使用对应数组；如果是常数直接除即可
        travel_time = np.ceil(dist_matrix / time_gap) # 请替换为实际速度属性
        est_arrival = self.uav_time[:, np.newaxis] + travel_time  # (n_uav, n_task)
        
        # 只对 recon 和 assess 任务应用 late arrival 约束，并且只有当任务已有参与者时才应用
        makespan_valid = self.task_makespan[np.newaxis, :] >= 0
        is_recon_or_assess = ((self.task_stage == self.T_STAGE["recon"]) | 
                            (self.task_stage == self.T_STAGE["assess"]))

        # 计算 recon 和 assess 任务的参与者数量
        recon_workers = np.sum(self.task_recon_uavs, axis=0)
        assess_workers = np.sum(self.task_assess_uavs, axis=0)
        n_workers = np.where(is_recon_t, recon_workers, 
                            np.where(is_assess_t, assess_workers, 0))

        # 只有当该任务已经有参与者时，才应用迟到约束
        has_participants = n_workers > 0
        # 只对有参与者的 recon/assess 任务应用 late arrival 约束
        relevant_for_late_arrival = makespan_valid & is_recon_or_assess[np.newaxis, :] & has_participants[np.newaxis, :]
        late_arrival_mask = (est_arrival > self.task_makespan[np.newaxis, :]) & relevant_for_late_arrival

        # 此约束仅对 recon / assess 生效
        time_valid_mask = ~(is_single_phase_t[np.newaxis, :] & late_arrival_mask)
        # =====================================================================
        # 5.7 能量可行性预判 (Energy Feasibility Check, 仅 energy_guard=True)
        # ---------------------------------------------------------------------
        # 原版 predictive 只对 base 列做 can_return 检查（“现在回不回得去”），
        # 任务列没有能量约束：去干完活可能搁浅在任务点 → 下一步 crash。
        # 这里补全：预估 [出发→任务点旅行能耗] + [该阶段工作能耗]，
        # 要求剩余能量 >= [任务点→基地返程能耗]，否则该任务对非法。
        # 工作时长估计：recon/assess 用剩余进度/(现有参与者+1)（与联工加速一致，
        # 偏保守取 ceil）；delivery 用 delivery_time。旅行能耗与 handler 一致取双重 ceil。
        # =====================================================================
        if energy_guard:
            work_time_est = np.zeros(self.n_task, dtype=np.float32)
            work_cost = np.zeros(self.n_task, dtype=np.float32)
            is_rec_g = is_recon_t
            is_ass_g = is_assess_t
            is_str_g = is_delivery_t

            rec_rem = np.maximum(self.task_recon_time - self.task_recon_done, 0.0)
            ass_rem = np.maximum(self.task_assess_time - self.task_assess_done, 0.0)
            work_time_est[is_rec_g] = np.ceil(
                rec_rem[is_rec_g] / np.maximum(recon_workers[is_rec_g] + 1, 1) / recon_efficeny)
            work_time_est[is_ass_g] = np.ceil(
                ass_rem[is_ass_g] / np.maximum(assess_workers[is_ass_g] + 1, 1) / assess_efficeny)
            work_time_est[is_str_g] = self.task_delivery_time[is_str_g]
            work_cost[is_rec_g] = RECON_ENERGY_COST
            work_cost[is_ass_g] = ASSESS_ENERGY_COST
            work_cost[is_str_g] = DELIVERY_ENERGY_COST

            e_work = work_time_est * work_cost                            # (n_task,)
            travel_t_g = np.ceil(dist_matrix / time_gap)
            e_travel = np.ceil(ENERGY_PER_UNIT_DIST * travel_t_g)         # (n_uav, n_task)
            dist_task_base = np.linalg.norm(self.task_pos - BASE_POS, axis=-1)
            e_return = ENERGY_PER_UNIT_DIST * dist_task_base              # (n_task,)

            energy_feasible = (
                self.uav_energy[:, np.newaxis] - e_travel - e_work[np.newaxis, :]
                >= e_return[np.newaxis, :]
            )
            time_valid_mask = time_valid_mask & energy_feasible
        # =====================================================================
        # 6. 基础状态掩码合并与 Base 计算
        # =====================================================================
        task_mask = (
                        (~is_done_t)[np.newaxis, :] & 
                        type_match_mask & 
                        resource_valid_mask & 
                        not_deadlock_mask & 
                        overload_protect_mask & 
                        no_repeat_mask &
                        not_closed_mask[np.newaxis, :] & 
                        time_valid_mask                  # ← 新增：时间有效性校验并入总掩码
                    )
        
        is_busy_uav = (self.uav_task_id != -1)
        active_recon_assess = np.any(self.uav_task_id != -1)
        delivery_ready = np.any(
        (self.task_stage == self.T_STAGE["delivery"]) &
        (np.sum(self.task_contributors, axis=0) >= self.task_req)
    )

        # Base 掩码：要求能量足够飞回去，并且还没在基地里
        dist_to_base = np.linalg.norm(self.uav_pos - BASE_POS, axis=-1)
        at_base = dist_to_base <= 1e-6 
        not_at_base = ~at_base
        # 规则1，不在基地，能量足够回到基地
        can_return = not_at_base & (self.uav_energy >= dist_to_base * ENERGY_PER_UNIT_DIST)
        # 规则2：有任务在执行或者有投递任务准备好了，基地必须保持开放状态（允许飞回去）
        base_unlocked = active_recon_assess or delivery_ready
        # ★ 在基地的UAV天然可选Base；不在基地的UAV需要能量够飞回去才可选
        base_mask = np.where(at_base, base_unlocked, can_return)
        # =====================================================================
        # 7. ★ 异步核心封锁：UAV维度硬锁死，Task维度敞开 (Asynchronous State Lock)
        # =====================================================================

        
        if np.any(is_busy_uav):
            busy_uav_indices = np.where(is_busy_uav)[0]
            assigned_task_ids = self.uav_task_id[busy_uav_indices]
            
            # (1) 剥夺正在执行任务的无人机挑选【新任务】的权利
            task_mask[busy_uav_indices, :] = False
            
            
            # (3) 忙碌中途不允许折返基地
            base_mask[busy_uav_indices] = False
            
            # 【设计精髓】：
            # 因为没有对 task_mask[:, assigned_task_ids] 的其他空闲飞机做任何掩码阻断。
            # 在异步推进时，空闲飞机会看到一张完美的协作图：忙碌的队友正在执行某任务，
            # 若该任务尚未完工，空闲飞机可以名正言顺地选择飞去帮忙！

        # =====================================================================
        # 8. 返回组装
        # =====================================================================
        self._pair_mask_cache = np.column_stack([task_mask, base_mask])
        return self._pair_mask_cache


    def pair_mask(self):
        if self.mask_mode == "none":
            return self._no_mask_pair()
        elif self.mask_mode == "immediate":
            return self._immediate_pair_mask()
        elif self.mask_mode == "predictive_noguard":
            # 旧行为（无任务列能量护栏），仅供复现历史实验
            return self._predictive_pair_mask(energy_guard=False)
        elif self.mask_mode == "predictive":
            # ★ 修复：任务列能量护栏默认启用——指派前校验 去程+工作+返程 能量
            return self._predictive_pair_mask(energy_guard=True)
        elif self.mask_mode == "random_extra":
            return self._random_extra_pair_mask()
        elif self.mask_mode == "random_fixed":
            return self._random_fixed_pair_mask()
        else:  # "predictive_eg": 等价于 predictive（保留名称向后兼容）
            return self._predictive_pair_mask(energy_guard=True)

    def _random_extra_pair_mask(self):
        """Immediate mask + 随机额外屏蔽，使总屏蔽率达到 predictive 同等水平（~87.1%）。

        对照实验：如果 random_extra 表现差于 predictive → 改进来自智能选择而非动作空间大小。
        """
        m = self._immediate_pair_mask().copy()
        pred = self._predictive_pair_mask()
        target_blocked = 1.0 - pred.mean()  # 动态：当前状态下 predictive 的屏蔽率
        current_blocked = 1.0 - m.mean()
        extra = target_blocked - current_blocked
        if extra <= 0:
            # 已超过目标，不额外屏蔽
            if m.sum() == 0:
                m[0, -1] = True
            return m

        total = m.size
        n_block = int(total * extra)
        if n_block == 0:
            return m

        # 随机把 n_block 个 True→False
        flat = m.ravel()
        true_idx = np.flatnonzero(flat)
        if len(true_idx) <= n_block:
            # 几乎全被屏蔽，保留最后一个
            flat[:] = False
            flat[-1] = True  # base 列保底
            return flat.reshape(m.shape)

        block = np.random.choice(true_idx, size=n_block, replace=False)
        flat[block] = False
        m = flat.reshape(m.shape)

        # 保底：每行至少一个动作（返回基地）
        for i in range(m.shape[0]):
            if not m[i].any():
                m[i, -1] = True
        # 全局至少一个
        if not m.any():
            m[0, -1] = True
        return m

    def _random_fixed_pair_mask(self):
        """Immediate mask + 随机额外屏蔽，目标为固定常数总屏蔽率（RANDOM_FIXED_TARGET，默认 0.871）。
        与 random_extra 的区别：不逐状态对齐 predictive 的屏蔽率，
        彻底切断对 predictive 强度曲线的信息继承。"""
        import os as _os
        target_blocked = float(_os.environ.get("RANDOM_FIXED_TARGET", "0.871"))
        m = self._immediate_pair_mask().copy()
        current_blocked = 1.0 - m.mean()
        extra = target_blocked - current_blocked
        if extra <= 0:
            if m.sum() == 0:
                m[0, -1] = True
            return m

        total = m.size
        n_block = int(total * extra)
        if n_block == 0:
            return m

        flat = m.ravel()
        true_idx = np.flatnonzero(flat)
        if len(true_idx) <= n_block:
            flat[:] = False
            flat[-1] = True
            return flat.reshape(m.shape)

        block = np.random.choice(true_idx, size=n_block, replace=False)
        flat[block] = False
        m = flat.reshape(m.shape)

        for i in range(m.shape[0]):
            if not m[i].any():
                m[i, -1] = True
        if not m.any():
            m[0, -1] = True
        return m

    def _no_mask_pair(self):
        is_done_t = (self.task_stage == self.T_STAGE["done"])
        task_mask = np.ones((self.n_uav, self.n_task), dtype=bool)
        task_mask[:, is_done_t] = False
        base_mask = np.ones(self.n_uav, dtype=bool)
        self._pair_mask_cache = np.column_stack([task_mask, base_mask])
        return self._pair_mask_cache

    def _immediate_pair_mask(self):
        delta_pos = self.uav_pos[:, np.newaxis, :] - self.task_pos[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(delta_pos, axis=-1)

        is_recon_u = (self.uav_type == self.U_TYPE["recon"])
        is_delivery_u = (self.uav_type == self.U_TYPE["delivery"])
        is_combo_u = (self.uav_type == self.U_TYPE["combo"])

        is_recon_t = (self.task_stage == self.T_STAGE["recon"])
        is_delivery_t = (self.task_stage == self.T_STAGE["delivery"])
        is_assess_t = (self.task_stage == self.T_STAGE["assess"])
        is_done_t = (self.task_stage == self.T_STAGE["done"])

        recon_assess_valid = (is_recon_u | is_combo_u)[:, np.newaxis] & (is_recon_t | is_assess_t)[np.newaxis, :]
        delivery_valid = (is_delivery_u | is_combo_u)[:, np.newaxis] & is_delivery_t[np.newaxis, :]
        type_match_mask = recon_assess_valid | delivery_valid

        has_res = (self.uav_resource > 1e-6)[:, np.newaxis]
        resource_valid_mask = ~(is_delivery_t[np.newaxis, :] & ~has_res)

        assigned_count = np.sum(self.uav_assigned_res > 0, axis=1)
        is_delivery_committed_max = (assigned_count > self.k)
        delivery_overload_mask = ~is_delivery_committed_max[:, np.newaxis] | (self.uav_assigned_res > 0)
        overload_protect_mask = np.ones((self.n_uav, self.n_task), dtype=bool)
        overload_protect_mask[:, is_delivery_t] = delivery_overload_mask[:, is_delivery_t]

        is_single_phase_t = is_recon_t | is_assess_t
        uav_busy_history = (self.uav_task_id[:, np.newaxis] == np.arange(self.n_task)[np.newaxis, :])
        no_repeat_mask = ~(uav_busy_history & is_single_phase_t[np.newaxis, :])

        recon_closed = self._is_recon_closed() & is_recon_t
        assess_closed = self._is_assess_closed() & is_assess_t
        delivery_closed = (np.sum(self.task_contributors, axis=0) >= self.task_req) & is_delivery_t
        not_closed_mask = ~(recon_closed | assess_closed | delivery_closed)

        task_mask = (
            (~is_done_t)[np.newaxis, :] &
            type_match_mask &
            resource_valid_mask &
            overload_protect_mask &
            no_repeat_mask &
            not_closed_mask[np.newaxis, :]
        )

        is_busy_uav = (self.uav_task_id != -1)
        base_mask = np.ones(self.n_uav, dtype=bool)
        if np.any(is_busy_uav):
            busy_uav_indices = np.where(is_busy_uav)[0]
            task_mask[busy_uav_indices, :] = False
            base_mask[busy_uav_indices] = False

        self._pair_mask_cache = np.column_stack([task_mask, base_mask])
        return self._pair_mask_cache

    def _predictive_resource_mask(self):
        """Build resource-allocation mask using broadcasting instead of nested loops."""
        pair_mask = self._pair_mask_cache
        self._resource_mask_cache.fill(False)

        n_res = self.max_resource + 1

        req_rem = np.maximum(
            self.task_req - np.sum(self.task_contributors, axis=0),
            0.0,
        )
        is_delivery = self.task_stage == self.T_STAGE["delivery"]

        # Extend task arrays with the implicit base action.
        req_rem_ext = np.concatenate((req_rem, np.array([0.0])))
        is_delivery_ext = np.concatenate((is_delivery, np.array([False])))

        res_idx = np.arange(n_res, dtype=np.int16)[None, None, :]
        pair = pair_mask[:, :, None]

        # Non-delivery / no-remaining-resource cases: only resource 0 is legal.
        zero_only = (
            (~is_delivery_ext[None, :])
            | (req_rem_ext[None, :] <= 0.0)
            | (self.uav_resource[:, None] <= 0)
        )
        zero_valid = pair & zero_only[:, :, None] & (res_idx == 0)

        # Delivery actions: resources 1..min(UAV resource, remaining requirement).
        max_can_give = np.floor(
            np.minimum(self.uav_resource[:, None], req_rem_ext[None, :])
        ).astype(np.int16)

        delivery_valid = (
            pair
            & is_delivery_ext[None, :, None]
            & (req_rem_ext[None, :, None] > 0.0)
            & (self.uav_resource[:, None, None] > 0)
            & (res_idx >= 1)
            & (res_idx <= max_can_give[:, :, None])
        )

        self._resource_mask_cache[:] = zero_valid | delivery_valid
        return self._resource_mask_cache


    def resource_mask(self):
        if self.mask_mode == "predictive":
            return self._predictive_resource_mask()
        else:
            return self._basic_resource_mask()

    def get_action_mask(self):
        # step()/reset() 返回前 get_obs() 刚刷新过 _pair_mask_cache，
        # 直接复用即可，避免每个训练步重复计算一遍 pair_mask
        return {"pair": self._pair_mask_cache, "resource": self.resource_mask()}

    def _basic_resource_mask(self):
        """Build the basic resource mask without nested Python loops."""
        pair_mask = self._pair_mask_cache
        self._resource_mask_cache.fill(False)

        n_res = self.max_resource + 1

        req_rem = np.maximum(
            self.task_req - np.sum(self.task_contributors, axis=0),
            0.0,
        )
        is_delivery = self.task_stage == self.T_STAGE["delivery"]

        req_rem_ext = np.concatenate((req_rem, np.array([0.0])))
        is_delivery_ext = np.concatenate((is_delivery, np.array([False])))

        res_idx = np.arange(n_res, dtype=np.int16)[None, None, :]
        pair = pair_mask[:, :, None]

        zero_only = (
            (~is_delivery_ext[None, :])
            | (req_rem_ext[None, :] <= 0.0)
            | (self.uav_resource[:, None] <= 0)
        )
        zero_valid = pair & zero_only[:, :, None] & (res_idx == 0)

        max_can_give = np.floor(
            np.minimum(self.uav_resource[:, None], req_rem_ext[None, :])
        ).astype(np.int16)

        delivery_valid = (
            pair
            & is_delivery_ext[None, :, None]
            & (req_rem_ext[None, :, None] > 0.0)
            & (self.uav_resource[:, None, None] > 0)
            & (res_idx >= 1)
            & (res_idx <= max_can_give[:, :, None])
        )

        self._resource_mask_cache[:] = zero_valid | delivery_valid
        return self._resource_mask_cache

    def _get_true_actionable_uavs(self, current_mask):
        """Return synchronized, idle UAVs that have a meaningful action."""
        idle = self.uav_task_id == -1
        synchronized = self.uav_time <= self.current_global_time
        valid_uav = idle & synchronized

        has_action = np.any(current_mask, axis=1)

        at_base = np.sum(
            (self.uav_pos - BASE_POS) ** 2,
            axis=1,
        ) <= 1e-12

        only_base = (
            current_mask[:, -1]
            & ~np.any(current_mask[:, :-1], axis=1)
        )

        meaningful = ~(at_base & only_base)
        return np.flatnonzero(valid_uav & has_action & meaningful)
