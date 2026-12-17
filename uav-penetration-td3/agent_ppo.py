# -*- coding: utf-8 -*-
"""PPO（MLP，无记忆）——标准 on-policy 基线，接入 train.py。

接口约定（train.py 调用）：
  - select_action(state, noise_scale=0.0, use_cache=False) -> (action, log_prob)
        state = 单帧观测（train.py 补零到 OBS_DIM=141）
        noise_scale<=0 → 确定性动作（eval）；>0 → 采样（训练）
        log_prob 训练时返回（train.py 存进 Experience.h_in 供 update 使用）
  - update(rollout) -> dict {'q_loss','pi_loss','sigma'}（整段 rollout 直接更新）
  - .actor 属性（save_checkpoint 用它存权重）
  - 无 memory / reset_hidden（on-policy 单帧；train.py 对无 memory 的 agent
    走"整段 rollout 直接 update"分支，不走经验池）
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

ACT_DIM = 1            # 连续动作（网络输出 -1~1，环境内 ×35 缩放）


class MLPActorCritic(nn.Module):
    """共享主干 + 动作均值头 + log_std + 价值头。均值 tanh 压缩到 [-1,1]。"""

    def __init__(self, obs_dim, act_dim=ACT_DIM, hidden=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.7))  # 初始 std≈0.5
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs):
        h = self.shared(obs)
        mu_raw = self.mean_head(h)
        log_std = self.log_std.clamp(-5.0, 2.0)
        std = torch.exp(log_std).expand_as(mu_raw)
        value = self.value_head(h).squeeze(-1)
        return mu_raw, std, value


class PPO:
    def __init__(self, config, env):
        # 观测维度从 env 读取
        self.obs_dim = int(env.observation_space.shape[0])
        self.actor = MLPActorCritic(self.obs_dim)         # 必须有 .actor（checkpoint 兼容）
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.actor.to(self.device)

        # 学习率：与主方法同源（config 用 learning_rate 键）
        try:
            lr = float(config.sac_params.get('learning_rate',
                                             config.sac_params.get('a_learning_rate', 3e-4)))
        except Exception:
            lr = 3e-4
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=lr)

        # PPO 超参
        self.clip_eps = 0.2
        # γ 与其他算法同源；GAE λ=0.95 控方差，γ 只影响偏差
        try:
            self.gamma = float(config.sac_params.get('gamma', 0.999))
        except Exception:
            self.gamma = 0.999
        self.gae_lambda = 0.95
        self.n_epochs = 10
        self.batch_size = 256
        self.ent_coef = 0.0
        self.vf_coef = 0.5
        self.max_grad_norm = 0.5
        # 兼容外部脚本读 OBS_DIM
        self.OBS_DIM = self.obs_dim

    def _to_obs(self, state):
        arr = np.asarray(state, dtype=np.float32).ravel()
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.shape[0] < self.obs_dim:
            arr = np.pad(arr, (0, self.obs_dim - arr.shape[0]), 'constant')
        elif arr.shape[0] > self.obs_dim:
            arr = arr[:self.obs_dim]
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device)

    @property
    def sigma(self):
        return self.actor.log_std.exp().detach().cpu().item()

    def select_action(self, state, noise_scale=0.0, use_cache=False):
        obs = self._to_obs(state)
        with torch.no_grad():
            mu_raw, std, _ = self.actor(obs)
            if noise_scale <= 0:                          # eval / 确定性
                a = torch.tanh(mu_raw)
                return a.detach().cpu(), None
            dist = Normal(mu_raw, std)
            u = dist.sample()
            a = torch.tanh(u)
            # tanh-squash log_prob 修正：logp = log N(u) - Σ log(1 - tanh²(u))
            logp = (dist.log_prob(u).sum(-1)
                    - torch.log(1.0 - a.pow(2) + 1e-6).sum(-1))
            return a.detach().cpu(), logp.detach().cpu().item()

    def update(self, rollout):
        """整段 rollout 更新（on-policy）：GAE → 多 epoch mini-batch clip 更新。"""
        if not rollout:
            return None
        T = len(rollout)
        states = np.nan_to_num(np.stack([e.state for e in rollout]),
                               nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        actions = np.nan_to_num(np.array([e.action for e in rollout], dtype=np.float32),
                                nan=0.0, posinf=0.0, neginf=0.0).reshape(-1, ACT_DIM)
        rewards = np.nan_to_num(np.array([e.reward for e in rollout], dtype=np.float32),
                                nan=0.0, posinf=0.0, neginf=0.0)
        dones = np.array([e.done for e in rollout], dtype=np.float32)
        old_logps = np.nan_to_num(np.array([e.h_in if e.h_in is not None else 0.0
                                            for e in rollout], dtype=np.float32),
                                  nan=0.0, posinf=0.0, neginf=0.0)

        # ---- GAE ----
        with torch.no_grad():
            obs_t = torch.as_tensor(states, device=self.device)
            _, _, values = self.actor(obs_t)
            values = values.detach().cpu().numpy()
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        next_v = 0.0
        for t in reversed(range(T)):
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_v * mask - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * mask * last_gae
            adv[t] = last_gae
            next_v = values[t]
        adv = np.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)
        ret = np.nan_to_num(adv + values, nan=0.0, posinf=0.0, neginf=0.0)

        obs_t = torch.as_tensor(states, device=self.device)
        act_t = torch.as_tensor(actions, device=self.device)
        adv_t = torch.as_tensor(adv, device=self.device)
        ret_t = torch.as_tensor(ret, device=self.device)
        old_logp_t = torch.as_tensor(old_logps, device=self.device)

        idx = np.arange(T)
        bs = min(self.batch_size, T)                    # batch 自适应（早期段可能 <256）
        for _ in range(self.n_epochs):
            np.random.shuffle(idx)
            for st in range(0, T, bs):
                b = idx[st:st + bs]
                mu_raw, std, v = self.actor(obs_t[b])
                # 防御：前向仍非有限则跳过该 batch
                if not torch.isfinite(mu_raw).all() or not torch.isfinite(std).all():
                    continue
                dist = Normal(mu_raw, std)
                # 逆 tanh：u = atanh(a_clamped)
                a_cl = act_t[b].clamp(-0.999, 0.999)
                u = 0.5 * torch.log((1.0 + a_cl) / (1.0 - a_cl))
                logp_new = (dist.log_prob(u).sum(-1)
                            - torch.log(1.0 - a_cl.pow(2) + 1e-6).sum(-1))
                ratio = torch.exp(logp_new - old_logp_t[b]).clamp(0.0, 20.0)
                adv_b = adv_t[b]
                if adv_b.numel() > 1:                   # 单样本 batch 不做归一化
                    adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
                pg_loss = -torch.min(
                    ratio * adv_b,
                    torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_b,
                ).mean()
                vf_loss = ((v - ret_t[b]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * ent
                if not torch.isfinite(loss):            # 防御：loss NaN 跳过
                    continue
                self.actor_optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optim.step()
                self.actor.log_std.data.clamp_(-5.0, 2.0)  # 夹紧 log_std 防漂移

        return {
            'q_loss': float(vf_loss.item()),          # 复用 logger 认识的键
            'pi_loss': float(pg_loss.item()),
            'sigma': float(self.sigma),
        }
