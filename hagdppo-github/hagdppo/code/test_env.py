# test_env.py — 评估环境（重写版：env0312 的薄封装）
# ============================================================
# 设计：完全复用训练环境 env0312.UAVTaskEnv 的全部逻辑
#      （机队组成、任务生成、事件结算、动作掩码、奖励、终止判定——同一份代码），
#      仅保留评估特有的布局协议：
#        style = styles[episode_count % 4]
#      即按回合序号轮换 uniform / all_close / all_far / clustered，
#      100 回合 = 四布局各 25 个（均衡协议，与旧评估口径一致）。
#
# 与旧版 test_env_legacy.py 的区别：旧文件是 env 的手工拷贝（相似度仅 ~0.49，
# 存在多处漂移：机型下限 max(1,..) vs 训练的 max(2,..)、布局改轮换等）；
# 本版通过继承保证评估与训练在逻辑上逐行一致，消除一切隐性口径差。
#
# 注意：episode_count 不传时为 0（布局锁定 uniform）——评估时请传
#      env.reset(seed=..., episode_count=ep) 以启用均衡轮换。
# ============================================================
from env0312 import UAVTaskEnv

_STYLES = ["uniform", "all_close", "all_far", "clustered"]


class TestEnv(UAVTaskEnv):
    """评估专用环境：训练环境 + 布局按 episode_count%4 轮换，其余零差异。"""

    def reset(self, episode_count=None, seed=None, options=None):
        self._eval_episode_count = episode_count if episode_count is not None else 0
        return super().reset(episode_count=episode_count, seed=seed, options=options)

    def _generate_positions(self, style):
        # 忽略父类随机抽取的 style，改用轮换协议；位置生成逻辑与训练完全一致
        forced = _STYLES[self._eval_episode_count % 4]
        self.current_style = forced   # 记录本次布局，便于调试/核验
        return super()._generate_positions(forced)
