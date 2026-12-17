import os
os.environ.setdefault("SWANLAB_MODE", "disabled")   # 离线模式（服务器无 TTY 时在线模式会崩）
try:
    import swanlab as wandb
except ImportError:
    # 未安装 swanlab 时退化为空实现，日志仍走 TensorBoard
    class _SwanlabStub:
        @staticmethod
        def init(**kwargs):
            return _SwanlabStub()
        @staticmethod
        def log(*args, **kwargs):
            pass
        @staticmethod
        def finish():
            pass
    wandb = _SwanlabStub
import datetime
import csv
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from normalization import StateNormalizer2 as StateNormalizer
from collections import deque, namedtuple


class Logger:
    def __init__(self, config):
        self.config = config
        self.success_buffer = deque(maxlen=100)

        # 日志目录按实验名隔离（算法+消融后缀+种子，与模型目录命名一致），
        # 避免多种子/多消融运行混写同一目录
        self.log_dir = os.path.join("logs", config.experiment_name)
        self.run = wandb.init(
            project=f'penaration-1v1',
            name=config.experiment_name,
            config={
                "algo":                     config.algo,
                "seed":                     config.seed,
                "sac_lr":                   config.sac_params['learning_rate'],
                "batch_size":               config.sac_params['batch_size'],
                'mode':                     config.clip_mode,
                'policy_delay':             config.sac_params['policy_delay'],
                'seed':                     config.seed,
                'reply':                    config.replay_strategy,
                'map_size':                 config.env.map_size,
                'half':                     StateNormalizer().local_half,
                'rollout_len':             config.train_params.get('rollout_len', 50),
                'updates_per_rollout':     config.train_params.get('updates_per_rollout', 4),
                'WINDOW_LEN':              config.train_params.get('WINDOW_LEN', 16)
            },
            dir=self.log_dir,
            # mode="disabled"
        )
        # 2. TensorBoard 后端
        self.tb = SummaryWriter(log_dir=os.path.join(self.log_dir, "tb"))
    # 接口转发到 wandb
    def log_train(self, episode, recent_rewards, steps, total_steps, info):
        outcome = 0  # Default to failure
        if episode % 100 == 0:
            window_rewards = list(recent_rewards)  # 假设 recent_rewards 是最近 100 个 reward
            if len(window_rewards) > 0:
                median_r = np.median(window_rewards)
                p10 = np.percentile(window_rewards, 10)
                p90 = np.percentile(window_rewards, 90)
                wandb.log({
            "train/reward_median": median_r,
            "train/reward_p10": p10,
            "train/reward_p90": p90,
        }, step=total_steps)

                # TensorBoard 同理
                self.tb.add_scalar("train/reward_median", median_r, total_steps)
                self.tb.add_scalar("train/reward_p10", p10, total_steps)
                self.tb.add_scalar("train/reward_p90", p90, total_steps)
                # Check if the episode was successful
        if info.get('outcome') == 'goal_reached':
            outcome = 1
        self.success_buffer.append(outcome)

        # 攒满 20 回合后再显示成功率，避免早期样本过少导致曲线失真
        success_rate_100 = sum(self.success_buffer) / len(self.success_buffer) if len(self.success_buffer) >= 20 else 0
        
        # Log metrics to wandb
        wandb.log({
            "train/episode_reward": recent_rewards[-1] if recent_rewards else 0,
            "train/episode_steps": steps,
            "train/avg_reward_100": np.mean(recent_rewards) if recent_rewards else 0,
            "train/success_rate_100": success_rate_100,
        }, step=total_steps)
        
        # Log similar metrics to TensorBoard
        self.tb.add_scalar("train/episode_reward", recent_rewards[-1] if recent_rewards else 0, total_steps)
        self.tb.add_scalar("train/episode_steps", steps, total_steps)
        self.tb.add_scalar("train/avg_reward_100", np.mean(recent_rewards) if recent_rewards else 0, total_steps)
        self.tb.add_scalar("train/success_rate_100", success_rate_100, total_steps)

    def log_update(self, update_info, total_steps):
        wandb.log(update_info, step=total_steps)
        # TensorBoard
        for k, v in update_info.items():
            self.tb.add_scalar(k, v, total_steps)


    def evaluate_and_log(self, eval_func, config, max_steps):
        """
        eval_func : 必须返回 (success_rate:float, steps:list[int])
        config    : 要有 eval_seeds, difficulty_dict
        """
        difficulty_dict = config.course_dict          # COURSE_NUM
        csv_path  = os.path.join(self.log_dir, f"eval.csv")
        txt_path  = os.path.join(self.log_dir, f"eval.txt")

        with open(csv_path, 'w', newline='') as cf, open(txt_path, 'w') as tf:
            writer = csv.writer(cf)
            writer.writerow(["total_steps","difficulty", "success_rate", "mean_rewards"])
            tf.write("===  Fixed-Seed Evaluation  ===\n")
            tf.write(f"total_steps = {max_steps}\n\n")

            results = {}
            for diff_name in difficulty_dict:
                print(f"\n----- Evaluating {diff_name} -----")
                success_rate, mean_reward = eval_func(config.eval_seeds, diff_name)
                # 写文件
                writer.writerow([max_steps,diff_name, f"{success_rate:.4f}", f"{mean_reward:.2f}"])
                tf.write(f"total_step={max_steps} {diff_name:<15}  succ={success_rate:6.2%}  mean_steps={mean_reward:7.2f}\n")

                # 写日志
                self.log_eval(diff_name, success_rate, mean_reward, max_steps)
                results[diff_name] = success_rate

            tf.write("\n=== Summary ===\n")
            for k, v in results.items():
                tf.write(f"{k:<15}  {v:6.2%}\n")
        print(f"\nEval results saved to:\n  CSV: {csv_path}\n  TXT: {txt_path}")
        return results

    def log_eval(self, diff, succ, mean_reward, total_steps):
        # SwanLab / TensorBoard 双写
        wandb.log({
            f"eval/{diff}_success_rate": succ,
            f"eval/{diff}_mean_reawrds":   mean_reward,
        }, step=total_steps)
        if hasattr(self, 'tb'):
            self.tb.add_scalar(f"eval/{diff}_success_rate", succ, total_steps)
            self.tb.add_scalar(f"eval/{diff}_mean_steps",   mean_reward, total_steps)

    def close(self):
        wandb.finish()
        self.tb.close()