# -*- coding: utf-8 -*-
"""
混合 3+4 阶段训练环境（wrapper 方式，不改 env0312.py 原始代码）。

设计：
- 3 阶段: recon → delivery → assess → done
- 4 阶段: recon → delivery → assess → re_delivery → done
  re_delivery 的类型兼容和 delivery 相同（delivery/combo UAV），资源需求约为原 delivery 的 50%

实现：
- 在 reset 后随机标记 50% 任务为 4 阶段
- 当任务 assess 完成标 done 时，4 阶段任务重置为 "re_delivery"
- re_delivery 用 task_stage = delivery 值 + 额外标记区分
- re_delivery 完成后标真正的 done
"""
import numpy as np

from env0312 import UAVTaskEnv


class MixedStageEnv(UAVTaskEnv):
    """3+4 阶段混合环境。"""

    def __init__(self, *args, four_stage_ratio=None, **kwargs):
        if four_stage_ratio is None:
            import os
            four_stage_ratio = float(os.environ.get('FOUR_STAGE_RATIO', '0.5'))
        super().__init__(*args, **kwargs)
        self.four_stage_ratio = four_stage_ratio
        self._is_4stage = None
        self._re_delivery_phase = None  # True 表示当前处于 re_delivery 阶段

    def reset(self, episode_count=None, seed=None, options=None):
        obs = super().reset(episode_count=episode_count, seed=seed, options=options)
        # 随机标记 4 阶段任务
        self._is_4stage = np.random.rand(self.n_task) < self.four_stage_ratio
        self._re_delivery_phase = np.zeros(self.n_task, dtype=bool)
        return obs

    def step(self, action, current_iter=0):
        # 正常执行 3 阶段逻辑
        obs, reward, done, info = super().step(action, current_iter)

        # 检查是否有任务刚完成 assess → 标为 done
        # 如果是 4 阶段任务，重置为 re_delivery
        just_done = (self.task_stage == self.T_STAGE["done"])
        if just_done.any() and self._is_4stage is not None:
            to_restage = just_done & self._is_4stage & ~self._re_delivery_phase
            if to_restage.any():
                # 重置为 re_delivery 阶段
                # 类型兼容：和 delivery 相同（用相同的 stage 值）
                self.task_stage[to_restage] = self.T_STAGE["delivery"]
                # 设置减半的资源需求
                self.task_req[to_restage] = np.maximum(
                    1, (self.task_req[to_restage] * 0.5).astype(int))
                # 清空贡献者（需要重新分配）
                self.task_contributors[:, to_restage] = 0
                self._re_delivery_phase[to_restage] = True
                # 刷新 mask
                self.pair_mask()
                # 重新计算 done（4阶段任务还没真正完成）
                all_done = np.all(self.task_stage == self.T_STAGE["done"])
                done = all_done
                info["feasible"] = all_done
                if not all_done:
                    info["makespan"] = None  # 还没完成

        return obs, reward, done, info


if __name__ == "__main__":
    # 快速测试
    env = MixedStageEnv(n_uav=5, n_task=5, max_resource=10,
                        world_size=50, max_steps=2000, mask_mode="predictive")
    obs, _ = env.reset()
    print(f"4-stage tasks: {env._is_4stage.sum()}/{env.n_task}")
    print(f"stages: {env.task_stage}")

    # 跑一个 episode
    done, steps = False, 0
    while not done and steps < 3000:
        mask = env.get_action_mask()
        # 简单策略：选第一个可用动作
        if isinstance(mask, dict):
            pair = mask.get("pair", mask.get("task_mask"))
            if pair is not None:
                valid = np.argwhere(np.asarray(pair) > 0)
                if len(valid) == 0:
                    break
                idx = np.random.randint(len(valid))
                u, t = valid[idx]
        else:
            valid = np.argwhere(np.asarray(mask) > 0)
            if len(valid) == 0:
                break
        action = (int(u), int(t), 0)
        obs, r, done, info = env.step(action, 0)
        steps += 1

    print(f"\nsteps: {steps}, done: {done}")
    print(f"final stages: {env.task_stage}")
    print(f"re_delivery phase: {env._re_delivery_phase}")
    if "makespan" in info and info["makespan"]:
        print(f"makespan: {info['makespan']:.1f}")
