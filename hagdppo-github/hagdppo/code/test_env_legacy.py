import numpy as np
import gymnasium as gym
from gymnasium import spaces
from torch_geometric.data import HeteroData
import torch
import math
import random

# ---------------- PARAMETERS ----------------
GRID_SIZE = 50
BASE_POS = np.array([0.0, 0.0], dtype=np.float32)
SEED = 42
max_time = 8000
max_time_task = 400
time_gap = 1

MAX_ENERGY = 300
ENERGY_PER_UNIT_DIST = 0.1
RECON_ENERGY_COST = 0.3
DELIVERY_ENERGY_COST = 0.5
ASSESS_ENERGY_COST = 0.3

MAX_RESOURCE = 10
RESUPPLY_TIME = 15

recon_efficeny = 1
assess_efficeny = 1

MAKESPAN_PENALTY = 0.05
INDIVIDUAL_PENALTY = 0.005


class TestEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self,
                 n_uav=4,
                 n_task=6,
                 max_energy=MAX_ENERGY,
                 max_resource=10,
                 world_size=50,
                 max_steps=1500,
                 seed=None,
                 device='auto',
                 mask_mode="predictive"):          # ★ 新增
        super().__init__()
        self.n_uav = n_uav
        self.n_task = n_task
        self.max_energy = max_energy
        self.max_resource = max_resource
        self.world_size = world_size
        self.max_steps = max_steps
        self.k = 2

        # ★ 新增
        self.mask_mode = mask_mode
        assert self.mask_mode in ("none", "immediate", "predictive"), \
            f"Unknown mask_mode: {self.mask_mode}"

        self.U_TYPE = {"recon": 0, "delivery": 1, "combo": 2}
        self.T_STAGE = {"recon": 0, "delivery": 1, "assess": 2, "done": 3}

        self.action_space = spaces.Dict({
            "uav": spaces.Discrete(self.n_uav),
            "task": spaces.Discrete(self.n_task + 1),
            "resource": spaces.Discrete(self.max_resource + 1)
        })
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)

        # UAV 状态矩阵池
        self.uav_pos = np.zeros((self.n_uav, 2), dtype=np.float32)
        self.uav_energy = np.zeros(self.n_uav, dtype=np.float32)
        self.uav_resource = np.zeros(self.n_uav, dtype=np.float32)
        self.uav_time = np.zeros(self.n_uav, dtype=np.float32)
        self.uav_type = np.zeros(self.n_uav, dtype=np.int8)
        self.uav_busy = np.zeros(self.n_uav, dtype=bool)
        self.uav_task_id = np.full(self.n_uav, -1, dtype=np.int32)
        self.uav_assigned_res = np.zeros((self.n_uav, self.n_task), dtype=np.float32)
        self.uav_timeline = [[] for _ in range(self.n_uav)]

        # Task 状态矩阵池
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

        self.task_contributors = np.zeros((self.n_uav, self.n_task), dtype=np.float32)
        self.task_recon_uavs = np.zeros((self.n_uav, self.n_task), dtype=bool)
        self.task_assess_uavs = np.zeros((self.n_uav, self.n_task), dtype=bool)
        self.task_assigned_uavs = np.zeros((self.n_uav, self.n_task), dtype=bool)
        self.task_delivery_arrivals = [[] for _ in range(self.n_task)]

        self._pair_mask_cache = np.zeros((self.n_uav, self.n_task + 1), dtype=bool)
        self._resource_mask_cache = np.zeros((self.n_uav, self.n_task + 1, self.max_resource + 1), dtype=bool)

    def reset(self, episode_count=None, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.max_contributer = 3
        self.episode_count = episode_count if episode_count is not None else 0
        self.spawn_radius = 1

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
        self.current_global_time = 0.0

        # 与训练环境 env0312 保持一致：侦察/投递机型下限为 2（原为 1，会造成训练/评估机队组成错位）
        n_recon = max(2, int(self.n_uav * 0.25))
        n_delivery = max(2, int(self.n_uav * 0.25))
        n_combo = self.n_uav - n_recon - n_delivery

        while n_combo < 0:
            if n_recon > 1:
                n_recon -= 1
            elif n_delivery > 1:
                n_delivery -= 1
            else:
                break
            n_combo = self.n_uav - n_recon - n_delivery

        if n_combo < 0:
            n_recon = 0
            n_delivery = 0
            n_combo = self.n_uav

        pos_noise = self.rng.integers(0, int(self.spawn_radius) + 1, size=(self.n_uav, 2)).astype(np.float32)
        self.uav_pos[:] = BASE_POS
        self.uav_energy[:] = self.max_energy
        type_arr = np.array(
            [self.U_TYPE["recon"]] * n_recon +
            [self.U_TYPE["delivery"]] * n_delivery +
            [self.U_TYPE["combo"]] * n_combo
        )
        self.rng.shuffle(type_arr)
        self.uav_type[:] = type_arr
        is_recon = (self.uav_type == self.U_TYPE["recon"])
        self.uav_resource[:] = self.max_resource
        self.uav_resource[is_recon] = 0.0

        styles = ["uniform", "all_close", "all_far", "clustered"]
        self.current_style = styles[self.episode_count % 4]
        self.task_pos[:] = self._generate_positions(self.current_style)
        self.task_stage[:] = self.T_STAGE["recon"]

        self.task_recon_done.fill(0)
        self.task_assess_done.fill(0)

        # target_hard = self.rng.uniform(0.10, 0.25)
        # target_medium = self.rng.uniform(0.25, 0.40)

        target_hard = self.rng.uniform(0.10, 0.25)
        target_medium = self.rng.uniform(0.25, 0.40)

        n_hard = max(1, int(self.n_task * target_hard))
        n_medium = max(1, int(self.n_task * target_medium))
        n_easy = self.n_task - n_hard - n_medium

        # ★ 修复：保证 n_easy >= 1，且总和 == n_task
        while n_easy < 1:
            if n_medium > 1:
                n_medium -= 1
            elif n_hard > 1:
                n_hard -= 1
            else:
                # n_task 太小，直接全部用 easy
                n_hard = 0
                n_medium = 0
                n_easy = self.n_task
                break
            n_easy = self.n_task - n_hard - n_medium

        # ★ 二次保险：如果 n_hard + n_medium + n_easy != n_task，强制修正
        total = n_hard + n_medium + n_easy
        if total != self.n_task:
            n_easy = self.n_task - n_hard - n_medium
            if n_easy < 0:
                n_easy = 0
                n_medium = self.n_task - n_hard
                if n_medium < 0:
                    n_medium = 0
                    n_hard = self.n_task

        tiers = [0] * n_easy + [1] * n_medium + [2] * n_hard
        self.rng.shuffle(tiers)

        # ★ 断言：tiers 长度必须等于 n_task
        assert len(tiers) == self.n_task, f"tiers length {len(tiers)} != n_task {self.n_task}"

        for i, tier in enumerate(tiers):
            if tier == 0:
                self.task_tier_onehot[i] = [1, 0, 0]
                base_req, base_time = 5, 75
                req_range = (1, 10)
                delivery_range = (15, 25)
            elif tier == 1:
                self.task_tier_onehot[i] = [0, 1, 0]
                base_req, base_time = 15, 125
                req_range = (8, 15)
                delivery_range = (20, 30)
            else:
                self.task_tier_onehot[i] = [0, 0, 1]
                base_req, base_time = 25, 150
                req_range = (16, 25)
                delivery_range = (25, 35)

            self.task_req[i] = np.clip(
                int(self.rng.normal(base_req, base_req * 0.1)),
                req_range[0], req_range[1]
            )
            load_factor = self.task_req[i] / base_req
            self.task_recon_time[i] = max(5, int(base_time * load_factor * self.rng.uniform(0.7, 1)))
            self.task_assess_time[i] = max(3, int(base_time * 0.6 * load_factor * self.rng.uniform(0.7, 1)))
            self.task_delivery_time[i] = int(self.rng.integers(delivery_range[0], delivery_range[1] + 1))

        self.pair_mask()
        return self.get_obs(), {}

    def _generate_positions(self, style):
        xs = np.arange(int(self.spawn_radius), int(self.world_size))
        ys = np.arange(int(self.spawn_radius), int(self.world_size))
        all_grid_points = np.array(np.meshgrid(xs, ys)).T.reshape(-1, 2).astype(np.float32)
        dists_to_base = np.linalg.norm(all_grid_points - BASE_POS, axis=-1)
        max_dist = self.world_size * 1.414
        selected_indices = []

        if style == "uniform":
            selected_indices = self.rng.choice(len(all_grid_points), size=self.n_task, replace=False)
        elif style == "all_close":
            candidate_mask = dists_to_base <= (self.world_size * 0.4)
            candidate_idx = np.where(candidate_mask)[0]
            size = min(self.n_task, len(candidate_idx))
            selected_indices = self.rng.choice(candidate_idx, size=size, replace=False)
            if len(selected_indices) < self.n_task:
                rem_idx = np.where(~candidate_mask)[0]
                more = self.rng.choice(rem_idx, size=self.n_task - len(selected_indices), replace=False)
                selected_indices = np.concatenate([selected_indices, more])
        elif style == "all_far":
            candidate_mask = dists_to_base >= (self.world_size * 0.6)
            candidate_idx = np.where(candidate_mask)[0]
            size = min(self.n_task, len(candidate_idx))
            selected_indices = self.rng.choice(candidate_idx, size=size, replace=False)
            if len(selected_indices) < self.n_task:
                rem_idx = np.where(~candidate_mask)[0]
                more = self.rng.choice(rem_idx, size=self.n_task - len(selected_indices), replace=False)
                selected_indices = np.concatenate([selected_indices, more])
        elif style == "clustered":
            base_centers = max(3, self.n_task // 8)
            n_centers = self.rng.integers(max(2, base_centers - 1), base_centers + 2)
            center_idx = self.rng.choice(len(all_grid_points), size=n_centers, replace=False)
            centers = all_grid_points[center_idx]
            dist_to_centers = np.min(
                np.linalg.norm(all_grid_points[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=-1),
                axis=1
            )
            sigma = self.world_size * 0.08
            weights = np.exp(- (dist_to_centers ** 2) / (2 * sigma ** 2))
            weights /= np.sum(weights)
            selected_indices = self.rng.choice(len(all_grid_points), size=self.n_task, replace=False, p=weights)

        positions = all_grid_points[selected_indices]
        self.rng.shuffle(positions)
        return positions

    # =====================================================
    # Mask 引擎
    # =====================================================
    def _is_recon_closed(self, task_id=None):
        if task_id is None:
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

    # ★ 新增：三档 pair_mask 入口
    def pair_mask(self):
        if self.mask_mode == "none":
            return self._no_mask_pair()
        elif self.mask_mode == "immediate":
            return self._immediate_pair_mask()
        else:
            return self._predictive_pair_mask()

    def _no_mask_pair(self):
        is_done_t = (self.task_stage == self.T_STAGE["done"])
        task_mask = np.ones((self.n_uav, self.n_task), dtype=bool)
        task_mask[:, is_done_t] = False
        base_mask = np.ones(self.n_uav, dtype=bool)
        self._pair_mask_cache = np.column_stack([task_mask, base_mask])
        return self._pair_mask_cache

    def _immediate_pair_mask(self):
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

    # ★ 原 pair_mask 改名为 _predictive_pair_mask
    def _predictive_pair_mask(self):
        """
        计算异构多UAV与多任务之间的双向动态掩码矩阵
        返回维度: (n_uav, n_task + 1)
        """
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
        avail_uav_mask = ((is_delivery_u | is_combo_u) & (self.uav_resource > 0) & (assigned_count < self.k))

        req_rem = self.task_req - np.sum(self.task_contributors, axis=0)
        deadlock_mask = np.zeros(self.n_task, dtype=bool)
        delivery_tasks_idx = np.where(is_delivery_t)[0]
        if len(delivery_tasks_idx) > 0:
            avail_expanded = avail_uav_mask[:, np.newaxis]
            assigned_expanded = self.task_assigned_uavs[:, delivery_tasks_idx]
            valid_pool_mask_2d = avail_expanded | assigned_expanded
            remaining_pool_sum = np.sum(self.uav_resource[:, np.newaxis] * valid_pool_mask_2d, axis=0)
            deadlock_mask[delivery_tasks_idx] = remaining_pool_sum < req_rem[delivery_tasks_idx]

        not_deadlock_mask = ~deadlock_mask[np.newaxis, :]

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

        travel_time = np.ceil(dist_matrix / time_gap)
        est_arrival = self.uav_time[:, np.newaxis] + travel_time

        makespan_valid = self.task_makespan[np.newaxis, :] >= 0
        is_recon_or_assess = ((self.task_stage == self.T_STAGE["recon"]) |
                              (self.task_stage == self.T_STAGE["assess"]))

        recon_workers = np.sum(self.task_recon_uavs, axis=0)
        assess_workers = np.sum(self.task_assess_uavs, axis=0)
        n_workers = np.where(is_recon_t, recon_workers,
                             np.where(is_assess_t, assess_workers, 0))

        has_participants = n_workers > 0
        relevant_for_late_arrival = makespan_valid & is_recon_or_assess[np.newaxis, :] & has_participants[np.newaxis, :]
        late_arrival_mask = (est_arrival > self.task_makespan[np.newaxis, :]) & relevant_for_late_arrival

        time_valid_mask = ~(is_single_phase_t[np.newaxis, :] & late_arrival_mask)

        task_mask = (
            (~is_done_t)[np.newaxis, :] &
            type_match_mask &
            resource_valid_mask &
            not_deadlock_mask &
            overload_protect_mask &
            no_repeat_mask &
            not_closed_mask[np.newaxis, :] &
            time_valid_mask
        )

        is_busy_uav = (self.uav_task_id != -1)
        active_recon_assess = np.any(self.uav_task_id != -1)
        delivery_ready = np.any(
            (self.task_stage == self.T_STAGE["delivery"]) &
            (np.sum(self.task_contributors, axis=0) >= self.task_req)
        )

        dist_to_base = np.linalg.norm(self.uav_pos - BASE_POS, axis=-1)
        at_base = dist_to_base <= 1e-6
        not_at_base = ~at_base
        can_return = not_at_base & (self.uav_energy >= dist_to_base * ENERGY_PER_UNIT_DIST)
        base_unlocked = active_recon_assess or delivery_ready
        base_mask = np.where(at_base, base_unlocked, can_return)

        if np.any(is_busy_uav):
            busy_uav_indices = np.where(is_busy_uav)[0]
            task_mask[busy_uav_indices, :] = False
            base_mask[busy_uav_indices] = False

        self._pair_mask_cache = np.column_stack([task_mask, base_mask])
        return self._pair_mask_cache

    # ★ 两档 resource_mask 入口
    def resource_mask(self):
        if self.mask_mode == "predictive":
            return self._predictive_resource_mask()
        else:
            return self._basic_resource_mask()

    def _basic_resource_mask(self):
        task_mask = self._pair_mask_cache
        self._resource_mask_cache.fill(False)
        req_rem = self.task_req - np.sum(self.task_contributors, axis=0)
        for i in range(self.n_uav):
            for j in range(self.n_task + 1):
                if not task_mask[i, j]:
                    continue
                if j == self.n_task:
                    self._resource_mask_cache[i, j, 0] = True
                    continue
                if self.task_stage[j] != self.T_STAGE["delivery"]:
                    self._resource_mask_cache[i, j, 0] = True
                    continue
                max_can_give = int(np.minimum(self.uav_resource[i], req_rem[j]))
                if req_rem[j] > 0 and self.uav_resource[i] > 0:
                    self._resource_mask_cache[i, j, :(max_can_give + 1)] = True
                    self._resource_mask_cache[i, j, 0] = False
                else:
                    self._resource_mask_cache[i, j, 0] = True
        return self._resource_mask_cache

    # ★ 原 resource_mask 改名为 _predictive_resource_mask
    def _predictive_resource_mask(self):
        task_mask = self._pair_mask_cache
        self._resource_mask_cache.fill(False)
        req_rem = self.task_req - np.sum(self.task_contributors, axis=0)
        for i in range(self.n_uav):
            for j in range(self.n_task + 1):
                if not task_mask[i, j]:
                    continue
                if j == self.n_task:
                    self._resource_mask_cache[i, j, 0] = True
                    continue
                if self.task_stage[j] != self.T_STAGE["delivery"]:
                    self._resource_mask_cache[i, j, 0] = True
                    continue
                max_can_give = int(np.minimum(self.uav_resource[i], req_rem[j]))
                if req_rem[j] > 0 and self.uav_resource[i] > 0:
                    self._resource_mask_cache[i, j, :(max_can_give + 1)] = True
                    self._resource_mask_cache[i, j, 0] = False
                else:
                    self._resource_mask_cache[i, j, 0] = True
        return self._resource_mask_cache

    def get_action_mask(self):
        return {"pair": self.pair_mask(), "resource": self.resource_mask()}

    # =====================================================
    # get_obs（保持不变）
    # =====================================================
    def get_obs(self):
        t_anchor = self.current_global_time
        TIME_SCALE = 100.0

        rel_time = np.arcsinh((self.uav_time - t_anchor) / TIME_SCALE)
        can_delivery = ((self.uav_type == 1) | (self.uav_type == 2)).astype(np.float32)
        can_recon = ((self.uav_type == 0) | (self.uav_type == 2)).astype(np.float32)

        is_exec = (self.uav_task_id != -1)
        is_ready_now = (~is_exec) & (self.uav_time <= self.current_global_time)
        is_waiting_for_future = (~is_exec) & (self.uav_time > self.current_global_time)
        time_until_free = np.maximum(0, self.uav_time - t_anchor) / TIME_SCALE
        time_overdue = np.maximum(0, t_anchor - self.uav_time) / TIME_SCALE
        uav_feats = np.column_stack([
            self.uav_pos[:, 0] / self.world_size,
            self.uav_pos[:, 1] / self.world_size,
            self.uav_energy / MAX_ENERGY,
            self.uav_resource / MAX_RESOURCE,
            np.arcsinh(time_until_free),
            np.arcsinh(time_overdue),
            can_delivery, can_recon,
            is_exec.astype(np.float32),
            is_ready_now.astype(np.float32),
            is_waiting_for_future.astype(np.float32)
        ])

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
        task_time_until_ready = np.maximum(0, self.task_curr_time - t_anchor) / TIME_SCALE
        task_time_been_ready = np.maximum(0, t_anchor - self.task_curr_time) / TIME_SCALE
        task_feats = np.column_stack([
            self.task_pos[:, 0] / self.world_size,
            self.task_pos[:, 1] / self.world_size,
            num_contrib,
            np.arcsinh(task_time_until_ready),
            np.arcsinh(task_time_been_ready),
            rem_time, rem_res,
            stage_onehot, is_base_flag, self.task_tier_onehot
        ])

        base_feat = np.array([[
            BASE_POS[0] / self.world_size,
            BASE_POS[1] / self.world_size,
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
            1.0,
            0.0, 0.0, 0.0
        ]], dtype=np.float32)

        full_task_feats = np.vstack([task_feats, base_feat])

        MAX_UAV_LIMIT, MAX_TASK_LIMIT = 40, 100
        uav_scale = self.n_uav / MAX_UAV_LIMIT
        task_total_scale = self.n_task / MAX_TASK_LIMIT
        task_remain_scale = np.sum(~is_done) / MAX_TASK_LIMIT
        load_ratio = np.sum(~is_done) / max(self.n_uav, 1)
        recon_scale = np.sum(is_rec) / MAX_TASK_LIMIT
        delivery_scale = np.sum(is_str) / MAX_TASK_LIMIT
        assess_scale = np.sum(is_ass) / MAX_TASK_LIMIT
        idle_uav_scale = np.sum((self.uav_task_id == -1) & (self.uav_time <= self.current_global_time)) / MAX_UAV_LIMIT
        total_delivery_req = np.maximum(1.0, np.sum(self.task_req))
        remaining_delivery_work = np.sum(np.maximum(0.0, self.task_req - np.sum(self.task_contributors, axis=0))) / total_delivery_req
        available_delivery_resource = np.sum(self.uav_resource[(self.uav_type == self.U_TYPE["delivery"]) | (self.uav_type == self.U_TYPE["combo"])])
        resource_pressure = np.clip(remaining_delivery_work / (available_delivery_resource / max(total_delivery_req, 1.0) + 1e-6), 0.0, 10.0) / 10.0

        global_broadcast = np.array([
            uav_scale, task_total_scale, task_remain_scale,
            load_ratio, idle_uav_scale,
        ], dtype=np.float32)
        uav_feats = np.concatenate([uav_feats, np.tile(global_broadcast, (self.n_uav, 1))], axis=-1)
        full_task_feats = np.concatenate([full_task_feats, np.tile(global_broadcast, (self.n_task + 1, 1))], axis=-1)

        curr_mask = self._pair_mask_cache
        self.pair_mask()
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

        obs_dict = {
            "uav_x": uav_feats.astype(np.float32),
            "task_x": full_task_feats.astype(np.float32),
            "u2t_edges": u2t_edges.astype(np.int64),
            "t2u_edges": t2u_edges.astype(np.int64),
            "edge_attrs": attrs.astype(np.float32)
        }
        return obs_dict

    # =====================================================
    # step（补统计字段）
    # =====================================================
    def step(self, action, current_iter):
        """
        异步事件驱动的全局环境步进函数 (Asynchronous Event-Driven Step)
        """
        uav_id = int(action["uav"]) if isinstance(action, dict) else int(action[0])
        task_id = int(action["task"]) if isinstance(action, dict) else int(action[1])
        res_idx = int(action["res"]) if isinstance(action, dict) else int(action[2])
        step_reward = 0.0
        self.env_done = False
    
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
        while True:
            self._check_and_settle_events()
    
            if np.all(self.task_stage == self.T_STAGE["done"]):
                self.env_done = True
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
    
        # 刷新 mask
        pair_mask = self.pair_mask()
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
    
        elif self._predictive_deadlock_check():
            # ★ 死锁：所有 UAV 对所有任务和基地都不可选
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
        """
        saved_mode = self.mask_mode
        self.mask_mode = "predictive"
        pred_mask = self.pair_mask()
        self.mask_mode = saved_mode
        return not pred_mask.any()
    def _settle_delivery(self, t_id):
        delivery_end = self.task_delivery_end[t_id]
        participants = np.where(self.task_assigned_uavs[:, t_id])[0]

        for uid in participants:
            dist = math.hypot(
                self.uav_pos[uid, 0] - self.task_pos[t_id, 0],
                self.uav_pos[uid, 1] - self.task_pos[t_id, 1]
            )
            travel_t = math.ceil(dist / time_gap)
            my_arr = self.uav_time[uid] + travel_t

            self.uav_timeline[uid].append((self.uav_time[uid], my_arr, t_id, "travel"))
            self.uav_energy[uid] -= math.ceil(ENERGY_PER_UNIT_DIST * travel_t)
            self.uav_pos[uid] = self.task_pos[t_id].copy()

            if my_arr < self.task_makespan[t_id]:
                self.uav_timeline[uid].append((my_arr, self.task_makespan[t_id], t_id, "wait"))

            self.uav_timeline[uid].append((self.task_makespan[t_id], delivery_end, t_id, "delivery"))
            self.uav_energy[uid] -= self.task_delivery_time[t_id] * DELIVERY_ENERGY_COST

            self.uav_time[uid] = delivery_end
            self.uav_task_id[uid] = -1
            self.uav_busy[uid] = False
            self.uav_assigned_res[uid, t_id] = 0
            self.task_assigned_uavs[uid, t_id] = False
            other_deliverys = np.where(self.uav_assigned_res[uid] > 0)[0]
            for ot_id in other_deliverys:
                self._recompute_delivery_makespan(ot_id)

        self.task_stage[t_id] = self.T_STAGE["assess"]
        self.task_curr_time[t_id] = delivery_end
        self.task_delivery_end[t_id] = delivery_end
        self.task_delivery_arrivals[t_id].clear()

    def _settle_recon_assess(self):
        for t_id in range(self.n_task):
            if self.task_stage[t_id] == self.T_STAGE["recon"]:
                workers = np.where(self.task_recon_uavs[:, t_id])[0]
                if len(workers) == 0:
                    continue
                t_last = self.task_curr_time[t_id]
                dt = self.current_global_time - t_last
                if dt <= 0:
                    continue
                progress = dt * len(workers) * recon_efficeny
                self.task_recon_done[t_id] = min(
                    self.task_recon_done[t_id] + progress,
                    self.task_recon_time[t_id]
                )
                self.task_curr_time[t_id] = self.current_global_time

            elif self.task_stage[t_id] == self.T_STAGE["assess"]:
                workers = np.where(self.task_assess_uavs[:, t_id])[0]
                if len(workers) == 0:
                    continue
                t_last = self.task_curr_time[t_id]
                dt = self.current_global_time - t_last
                if dt <= 0:
                    continue
                progress = dt * len(workers) * assess_efficeny
                self.task_assess_done[t_id] = min(
                    self.task_assess_done[t_id] + progress,
                    self.task_assess_time[t_id]
                )
                self.task_curr_time[t_id] = self.current_global_time

    def _check_and_settle_events(self):
        self._settle_recon_assess()

        recon_done = np.where(
            (self.task_stage == self.T_STAGE["recon"]) &
            (self.task_recon_done >= self.task_recon_time)
        )[0]
        for t_id in recon_done:
            self.task_stage[t_id] = self.T_STAGE["delivery"]
            self.task_curr_time[t_id] = self.current_global_time

        for t_id in range(self.n_task):
            if self.task_stage[t_id] != self.T_STAGE["delivery"]:
                continue
            if self.task_delivery_end[t_id] <= 0:
                continue
            time_ready = self.current_global_time >= self.task_delivery_end[t_id]
            res_ready = np.sum(self.task_contributors[:, t_id]) >= self.task_req[t_id]
            if time_ready and res_ready:
                self._settle_delivery(t_id)

        assess_done = np.where(
            (self.task_stage == self.T_STAGE["assess"]) &
            (self.task_assess_done >= self.task_assess_time)
        )[0]
        for t_id in assess_done:
            self.task_stage[t_id] = self.T_STAGE["done"]
            self.task_curr_time[t_id] = self.current_global_time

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

    def _update_delivery_makespan(self, u_id):
        committed_tasks = np.where(
            (self.uav_assigned_res[u_id] > 0) &
            (self.task_stage == self.T_STAGE["delivery"])
        )[0]
        for t_id in committed_tasks:
            self._recompute_delivery_makespan(t_id)

    def _recompute_delivery_makespan(self, t_id):
        committed_uavs = np.where(self.task_assigned_uavs[:, t_id])[0]
        if len(committed_uavs) == 0:
            return
        arrivals = []
        for uid in committed_uavs:
            dist = math.hypot(
                self.uav_pos[uid, 0] - self.task_pos[t_id, 0],
                self.uav_pos[uid, 1] - self.task_pos[t_id, 1]
            )
            travel_t = math.ceil(dist / time_gap)
            arr_t = self.uav_time[uid] + travel_t
            arrivals.append(arr_t)
        new_makespan = max(arrivals)
        self.task_makespan[t_id] = new_makespan
        self.task_delivery_end[t_id] = new_makespan + self.task_delivery_time[t_id]

    def _handle_return(self, uav_id, early_start=0):
        dist = math.hypot(self.uav_pos[uav_id, 0] - BASE_POS[0],
                          self.uav_pos[uav_id, 1] - BASE_POS[1])
        travel_time = math.ceil(dist / time_gap)
        arr_t = self.uav_time[uav_id] + travel_time
        res_end_t = arr_t + math.ceil(RESUPPLY_TIME / time_gap)

        self.uav_timeline[uav_id].append((self.uav_time[uav_id], arr_t, 'Base', "travel"))
        self.uav_timeline[uav_id].append((arr_t, res_end_t, 'Base', "resupply"))

        self.uav_time[uav_id] = res_end_t
        self.uav_energy[uav_id] = self.max_energy
        self.uav_pos[uav_id] = BASE_POS

        assigned_out = np.sum(self.uav_assigned_res[uav_id])
        self.uav_resource[uav_id] = self.max_resource - assigned_out

        self._update_delivery_makespan(uav_id)

        if not self.uav_busy[uav_id]:
            self.uav_task_id[uav_id] = -1

        return 0

    def _handle_recon(self, uav_id, task_id, earliest_start=0):
        return self._handle_continuous_stage(
            u_id=uav_id,
            t_id=task_id,
            stage_name="recon",
            uav_mask_matrix=self.task_recon_uavs,
            done_arr=self.task_recon_done,
            time_arr=self.task_recon_time,
            eff=recon_efficeny,
            cost=RECON_ENERGY_COST,
            next_stg=self.T_STAGE["delivery"],
            earliest_start=earliest_start
        )

    def _handle_assess(self, uav_id, task_id, earliest_start=0):
        return self._handle_continuous_stage(
            u_id=uav_id,
            t_id=task_id,
            stage_name="assess",
            uav_mask_matrix=self.task_assess_uavs,
            done_arr=self.task_assess_done,
            time_arr=self.task_assess_time,
            eff=assess_efficeny,
            cost=ASSESS_ENERGY_COST,
            next_stg=self.T_STAGE["done"],
            earliest_start=earliest_start
        )

    def _handle_continuous_stage(self, u_id, t_id, stage_name, uav_mask_matrix,
                                 done_arr, time_arr, eff, cost, next_stg,
                                 earliest_start=0):
        dist = math.hypot(self.uav_pos[u_id, 0] - self.task_pos[t_id, 0],
                          self.uav_pos[u_id, 1] - self.task_pos[t_id, 1])
        travel_t = math.ceil(dist / time_gap)
        arrival_t = self.uav_time[u_id] + travel_t

        working_uavs = np.where(uav_mask_matrix[:, t_id])[0]

        if len(working_uavs) == 0:
            actual_start = max(arrival_t, earliest_start)

            if arrival_t < actual_start:
                self.uav_timeline[u_id].append((self.uav_time[u_id], arrival_t, t_id, "travel"))
                self.uav_timeline[u_id].append((arrival_t, actual_start, t_id, "wait"))
            else:
                self.uav_timeline[u_id].append((self.uav_time[u_id], actual_start, t_id, "travel"))

            self.uav_energy[u_id] -= math.ceil(ENERGY_PER_UNIT_DIST * travel_t)

            self.uav_pos[u_id] = self.task_pos[t_id].copy()
            self.uav_task_id[u_id] = t_id
            uav_mask_matrix[u_id, t_id] = True
            self.task_curr_time[t_id] = actual_start

            remaining = time_arr[t_id] - done_arr[t_id]
            exp_work_time = math.ceil(remaining / eff)
            new_exp_finish = actual_start + exp_work_time

            self.uav_timeline[u_id].append((actual_start, new_exp_finish, t_id, stage_name))
            self.uav_energy[u_id] -= cost * exp_work_time

            self.uav_time[u_id] = new_exp_finish
            self.task_makespan[t_id] = new_exp_finish
            self._update_delivery_makespan(u_id)

            return 0.0

        t_curr = self.task_curr_time[t_id]
        n_working = len(working_uavs)
        remaining_before = time_arr[t_id] - done_arr[t_id]

        actual_start = max(arrival_t, t_curr, earliest_start)

        if actual_start > t_curr:
            elapsed = actual_start - t_curr
            done_arr[t_id] += elapsed * n_working * eff
            remaining_after_arrival = time_arr[t_id] - done_arr[t_id]
            if remaining_after_arrival <= 0:
                self.uav_energy[u_id] -= math.ceil(ENERGY_PER_UNIT_DIST * travel_t)
                return -1.0
        else:
            remaining_after_arrival = remaining_before

        exp_work_old = math.ceil(remaining_before / n_working / eff) if remaining_before > 0 else 0
        exp_finish_old = t_curr + exp_work_old

        if arrival_t < actual_start:
            self.uav_timeline[u_id].append((self.uav_time[u_id], arrival_t, t_id, "travel"))
            self.uav_timeline[u_id].append((arrival_t, actual_start, t_id, "wait"))
        else:
            self.uav_timeline[u_id].append((self.uav_time[u_id], actual_start, t_id, "travel"))

        self.uav_energy[u_id] -= math.ceil(ENERGY_PER_UNIT_DIST * travel_t)
        self.uav_pos[u_id] = self.task_pos[t_id].copy()
        self.uav_task_id[u_id] = t_id
        uav_mask_matrix[u_id, t_id] = True

        new_len = n_working + 1
        new_exp_work = math.ceil(remaining_after_arrival / new_len / eff) if remaining_after_arrival > 0 else 0
        new_exp_finish = actual_start + new_exp_work

        if new_exp_finish < exp_finish_old:
            time_saved = exp_finish_old - new_exp_finish
            for v in working_uavs:
                self.uav_energy[v] += cost * time_saved
                for i in range(len(self.uav_timeline[v]) - 1, -1, -1):
                    entry = self.uav_timeline[v][i]
                    if entry[2] == t_id and entry[3] == stage_name:
                        self.uav_timeline[v][i] = (entry[0], new_exp_finish, t_id, stage_name)
                        break

        if new_exp_work > 0:
            self.uav_timeline[u_id].append((actual_start, new_exp_finish, t_id, stage_name))
            self.uav_energy[u_id] -= cost * new_exp_work

        working_uavs_after = np.where(uav_mask_matrix[:, t_id])[0]
        for v in working_uavs_after:
            self.uav_time[v] = new_exp_finish
            self._update_delivery_makespan(v)

        self.task_curr_time[t_id] = actual_start
        self.task_makespan[t_id] = new_exp_finish

        if new_len >= self.max_contributer or remaining_after_arrival <= 0.05 * time_arr[t_id]:
            done_arr[t_id] = time_arr[t_id]

        return 0.0

    def _handle_delivery(self, u_id, t_id, res_idx, current_iter, earliest_start=0):
        curr_contrib = np.sum(self.task_contributors[:, t_id])
        rem_req = self.task_req[t_id] - curr_contrib

        if rem_req <= 0:
            return 0.0

        act_prov = min(res_idx, self.uav_resource[u_id])
        act_prov = min(act_prov, rem_req)
        act_prov = int(act_prov)

        if act_prov <= 0:
            return -20.0

        self.uav_resource[u_id] -= act_prov
        self.uav_assigned_res[u_id, t_id] += act_prov
        self.uav_busy[u_id] = True

        self.task_contributors[u_id, t_id] = self.uav_assigned_res[u_id, t_id]
        self.task_assigned_uavs[u_id, t_id] = True
        self.task_delivery_arrivals[t_id].append(u_id)

        dist = math.hypot(self.uav_pos[u_id, 0] - self.task_pos[t_id, 0],
                          self.uav_pos[u_id, 1] - self.task_pos[t_id, 1])
        self.task_makespan[t_id] = max(self.task_makespan[t_id],
                                       self.uav_time[u_id] + math.ceil(dist / time_gap))
        self.task_delivery_end[t_id] = self.task_makespan[t_id] + self.task_delivery_time[t_id]
        return 0.0

    def reward_shaping(self, prev_contrib, prev_stages):
        reward = 0.0
        curr_contrib = np.sum(self.task_contributors, axis=0)
        for i in range(self.n_task):
            p_stg = prev_stages[i]
            if p_stg == self.T_STAGE["delivery"]:
                delta_contrib = curr_contrib[i] - prev_contrib[i]
                if delta_contrib > 0:
                    reward += delta_contrib / self.task_req[i]
        return reward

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

        cont_started = unfinished & (times > 0) & (is_recon | is_assess)
        times[cont_started] = np.maximum(times[cont_started], self.current_global_time)

        delivery_tasks = unfinished & is_delivery
        if np.any(delivery_tasks):
            contrib = np.sum(self.task_contributors, axis=0)
            req = np.maximum(self.task_req, 1.0)
            res_ready = contrib >= self.task_req
            res_gap_ratio = np.maximum(0.0, self.task_req - contrib) / req

            ready_delivery = delivery_tasks & res_ready
            times[ready_delivery] = np.maximum(
                self.task_delivery_end[ready_delivery],
                self.current_global_time
            )

            pending_delivery = delivery_tasks & (~res_ready)
            times[pending_delivery] = self.current_global_time + 100.0 * res_gap_ratio[pending_delivery]

        active_times = times[unfinished]
        tau = 50.0
        m = np.max(active_times)
        soft_makespan = m + tau * np.log(np.mean(np.exp((active_times - m) / tau)))
        return soft_makespan + 0.05 * np.mean(active_times)

    def _get_true_actionable_uavs(self, current_mask):
        actionable = []
        for u_id in range(self.n_uav):
            if self.uav_task_id[u_id] != -1:
                continue
            if self.uav_time[u_id] > self.current_global_time:
                continue
            u_mask = current_mask[u_id]
            if not np.any(u_mask):
                continue
            at_base = np.linalg.norm(self.uav_pos[u_id] - BASE_POS) <= 1e-6
            only_base_action = u_mask[-1] and not np.any(u_mask[:-1])
            if only_base_action and at_base:
                continue
            actionable.append(u_id)
        return actionable