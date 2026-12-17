# -*- coding: utf-8 -*-
"""穿插阶段链环境（零样本测试用 wrapper）。

阶段编码不变（0=recon, 1=delivery, 2=assess, 3=done），只是任务链变长：
- extra="delivery"：done 后重注入一轮 delivery（重新投递，资源需求用原值保持分布内）
  delivery 资源满足后经 assess（上一轮进度已满）瞬间到 done
- extra="recon"：done 后重注入一轮 recon（完整第二周期 recon→delivery→assess→done）
"""
import numpy as np

from test_env import TestEnv


class ChainEnv(TestEnv):
    """extra_pattern: 长度为 n_task 的列表，元素为 None / "delivery" / "recon"。"""

    def __init__(self, *args, extra_pattern=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._extra_pattern = extra_pattern
        self._pending = None

    def reset(self, episode_count=None, seed=None, options=None):
        obs = super().reset(episode_count=episode_count, seed=seed, options=options)
        if self._extra_pattern is not None:
            assert len(self._extra_pattern) == self.n_task
            self._pending = np.array([e is not None for e in self._extra_pattern])
            self._extra_kind = list(self._extra_pattern)
        else:
            self._pending = np.zeros(self.n_task, dtype=bool)
            self._extra_kind = [None] * self.n_task
        return obs

    def step(self, action, current_iter=0):
        obs, reward, done, info = super().step(action, current_iter)

        just_done = (self.task_stage == self.T_STAGE["done"]) & self._pending
        if just_done.any():
            for i in np.flatnonzero(just_done):
                kind = self._extra_kind[i]
                self._pending[i] = False
                # 公共清理：工人矩阵残留会让 5.6 迟到禁入误触发（makespan 已重置为 0）
                self.task_recon_uavs[:, i] = False
                self.task_assess_uavs[:, i] = False
                if kind == "delivery":
                    self.task_stage[i] = self.T_STAGE["delivery"]
                    self.task_contributors[:, i] = 0
                    self.task_assigned_uavs[:, i] = 0
                    self.task_delivery_end[i] = 0
                    self.task_makespan[i] = 0
                    # task_req 保持原值；assess_done 不重置（delivery 满足后瞬间 done）
                elif kind == "recon":
                    self.task_stage[i] = self.T_STAGE["recon"]
                    self.task_recon_done[i] = 0
                    self.task_curr_time[i] = self.current_global_time
                    self.task_assess_done[i] = 0
                    self.task_contributors[:, i] = 0
                    self.task_assigned_uavs[:, i] = 0
                    self.task_delivery_end[i] = 0
                    self.task_makespan[i] = 0
            self.pair_mask()
            all_done = np.all(self.task_stage == self.T_STAGE["done"])
            done = all_done
            info["feasible"] = all_done
            if not all_done:
                info["makespan"] = None

        return obs, reward, done, info
