import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.distributions import Categorical
import numpy as np
import os
from copy import deepcopy
from environment import StealthEnv
from normalization import StateNormalizer
from replay_buffers import UniformReplayBuffer,PrioritizedLatestReplayBuffer

N = int(360 / 5)
token_dim = int(N*7)
class CrossAttnEncoder(nn.Module):
    def __init__(self, radar_token_dim=7, state_dim=10, token_dim=token_dim, heads=2):
        super().__init__()
        self.radar_proj = nn.Linear(radar_token_dim, token_dim)
        self.state_proj = nn.Linear(state_dim, token_dim)
        self.attn = nn.MultiheadAttention(token_dim, heads, dropout=0., batch_first=True)
        self.out = nn.Linear(token_dim, radar_token_dim)  # 残差降回 4-d

    def forward(self, radar, state, return_attn=False):
        r = self.radar_proj(radar)                      # [B,8,D]
        s = self.state_proj(state).unsqueeze(1)         # [B,1,D]
        out, attn_weights = self.attn(query=r, key=s, value=s)  # out:[B,8,D]
        out = self.out(out)                             # [B,8,4]
        if return_attn:
            return radar + out, attn_weights.squeeze(-1)  # [B,8]
        return radar + out                              # [B,8,4]


class GaussianActor(nn.Module):
    def __init__(self, obs_dim,state_encoder, action_dim=1, hidden_dim=128,
                 state_dim=10, radar_token_dim=7, num_radars=N,
                 network_arch='HPE', use_global=False):
        super().__init__()
        self.state_dim = state_dim
        self.radar_token_dim = radar_token_dim
        self.num_radars = num_radars
        self.action_dim = action_dim
        self.use_global = use_global
        self.hidden_dim = hidden_dim
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # 1. 直接 Flatten(obs) -> FC 的轻量化实现
        # obs 包含 state (state_dim) + radar tokens (num_radars * radar_token_dim)
        obs_flat_dim = state_dim + num_radars * radar_token_dim
        self.obs_fc = nn.Sequential(
            nn.Linear(obs_flat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        ).to(self.device)

        # 2. 策略头
        self.shared = nn.Identity()
        self.mu = nn.Linear(hidden_dim, action_dim).to(self.device)
        self.log_std = nn.Linear(hidden_dim, action_dim).to(self.device)

    def forward(self, obs, a_prev=None, q_prev=None, return_attn=False, use_mem=True):
        # 直接使用扁平化的 obs 经过 FC 得到特征，再输出动作参数
        # obs 已经是 [B, obs_dim] 的扁平向量（state + radar_flat）
        B = obs.size(0)
        base_state = obs[:, :self.state_dim] 
        radar = obs[:, self.state_dim:]
        obs = torch.cat([base_state, radar], dim=-1)
        x = self.obs_fc(obs)
        x = self.shared(x)

        mu = torch.tanh(self.mu(x))                       # [B, 1]  → [-1, 1]
        log_std = torch.clamp(self.log_std(x), -20, 2)           # [B, 1]
        std = log_std.exp()

        attn_weights = None
        if return_attn:
            return mu, std, attn_weights
        return mu, std

    def sample(self, obs, **kwargs):
        mu, std = self.forward(obs, **kwargs)

        a = torch.clamp(mu, -1.0, 1.0)

        return a, None

class ContinuousQNet(nn.Module):
    """
    连续动作版 Q(s,a) 网络，输出单值 Q
    动作在交叉注意之后、融合之前加入，与雷达/状态联合编码
    """
    def __init__(self, obs_dim,state_encoder, action_dim=1, hidden_dim=128,
                 state_dim=10, radar_token_dim=7, num_radars=N,
                 network_arch='HPE', use_global=False):
        super().__init__()
        self.state_dim = state_dim
        self.radar_token_dim = radar_token_dim
        self.num_radars = num_radars
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # Flatten(obs)+action -> FC critic
        obs_flat_dim = state_dim + num_radars * radar_token_dim
        q_in = obs_flat_dim + action_dim
        q_hidden = hidden_dim
        self.q_fc = nn.Sequential(
            nn.Linear(q_in, q_hidden),
            nn.ReLU(),
            nn.Linear(q_hidden, q_hidden),
            nn.ReLU()
        ).to(self.device)
        self.q_head = nn.Linear(q_hidden, 1).to(self.device)     # 单值 Q

    def forward(self, obs, action, a_prev=None, q_prev=None, return_attn=False):
        # obs 为扁平向量（state + radar_flat）
        # 将 obs 与 action 连接后通过 FC 得到 Q 值
        B = obs.size(0)
        base_state = obs[:, :self.state_dim] 
        radar = obs[:, self.state_dim:]
        obs = torch.cat([base_state, radar], dim=-1)
        a = action.view(B, -1).float()
        x = torch.cat([obs, a], dim=-1)
        x = self.q_fc(x)
        q = self.q_head(x)
        attn_weights = None
        if return_attn:
            return q, attn_weights
        return q


# 基线 TD3：MLP 编码器，无注意力、无 GRU 记忆通路

class TD3:
    """
    TD3 baseline (deterministic policy gradient):
    - Deterministic MLP Actor (use `Actor`'s mu output)
    - Twin Q critics with target networks, min over both for the TD target
    - Target policy smoothing noise + delayed policy updates
    """
    def __init__(self, config, env):
        self.device = config.device
        obs_dim = env.observation_space.shape[0]
        self.action_dim = 1                         # 连续 1-D
        hidden_dim = config.sac_params['hidden_dim']
        state_encoder = StateNormalizer()
        # 观测格式：141 = 13 状态 + 32 雷达 × 4 维
        # Actor and target
        self.actor = GaussianActor(obs_dim,state_encoder, action_dim=1, hidden_dim=hidden_dim,
                      state_dim=13, radar_token_dim=4, num_radars=32).to(self.device)
        self.actor_target = deepcopy(self.actor)

        # Critic (single Q) and target
        self.q1 = ContinuousQNet(obs_dim,state_encoder, action_dim=1, hidden_dim=hidden_dim,
                           state_dim=13, radar_token_dim=4, num_radars=32).to(self.device)
        self.q2 = ContinuousQNet(obs_dim,state_encoder, action_dim=1, hidden_dim=hidden_dim,
                           state_dim=13, radar_token_dim=4, num_radars=32).to(self.device)
        self.q1_target = deepcopy(self.q1)
        self.q2_target = deepcopy(self.q2)
        self.policy_noise = config.sac_params['policy_noise']
        self.noise_clip = config.sac_params['noise_clip']
        min_lr = config.sac_params.get('min_lr', 1e-5)
        # Freeze targets
        for p in list(self.actor_target.parameters()) + list(self.q1_target.parameters()) + list(self.q2_target.parameters()):
            p.requires_grad = False
        # 课程学习下 lr 恒定
        def lr_lambda(step):
            return 1.0
        # Optimizers
        lr = config.sac_params['learning_rate']
        self.decay_step = config.sac_params.get('decay_steps', 10000)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q1_optimizer = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_optimizer = torch.optim.Adam(self.q2.parameters(), lr=lr)
        self.q1_scheduler = torch.optim.lr_scheduler.LambdaLR(self.q1_optimizer, lr_lambda=lr_lambda)
        self.q2_scheduler = torch.optim.lr_scheduler.LambdaLR(self.q2_optimizer, lr_lambda=lr_lambda)
        self.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(self.actor_optimizer, lr_lambda=lr_lambda)

        # Replay & hyperparams
        if config.replay_strategy == 'uniform':
            self.memory = UniformReplayBuffer(capacity=config.sac_params['buffer_size'],seed=config.seed, device=self.device)
        else:   # 'per' / 'AER_PER' 等其余策略走 PER
            self.memory = PrioritizedLatestReplayBuffer(capacity=config.sac_params['buffer_size'],latest=config.latest_lenth,seed=config.seed, device=self.device)
        # PER β 退火参数（Schaul et al. 2016）
        self.per_beta0 = config.sac_params.get('per_beta_initial', 0.4)
        self.per_beta_steps = config.sac_params.get('per_beta_steps', 60000)
        self.gamma = config.sac_params['gamma']
        self.tau = config.sac_params['tau']
        self.batch_size = config.sac_params['batch_size']
        self.demo_frac = float(getattr(config, 'demo_frac', 0) or 0)   # 演示混合比例
        self.bc_lambda = float(config.sac_params.get('bc_lambda', 0.5))          # BC 起始权重
        self.bc_lambda_min = float(config.sac_params.get('bc_lambda_min', 0.1)) # BC 退火下限
        self.bc_anneal_steps = float(config.sac_params.get('bc_anneal_steps', 50000))
        self.policy_delay = config.sac_params['policy_delay']
        self.total_steps = 0

    def current_noise_scale(self,noise_scale):
        """线性退火 + 维护底噪；评估路径不加噪声"""
        NOISE_FLOOR = 0.05
        if noise_scale <= 0:
            return 0.0
        if self.total_steps >= self.decay_step:
            return NOISE_FLOOR
        ratio = self.total_steps / self.decay_step
        return max(noise_scale * (1 - ratio), NOISE_FLOOR)


    def select_action(self, state, noise_scale=0.0, **kwargs):
        """Return deterministic action (actor mu) with optional Gaussian exploration noise.

        Args:
            state: raw observation (1D array)
            noise_scale: float standard deviation of Gaussian noise (applied on CPU numpy)

        Returns:
            (action_np, None) keeping old interface
        """
        with torch.no_grad():
            state = torch.as_tensor(state[None], device=self.device, dtype=torch.float32)
            # actor 输出为归一化动作（[-1,1]）
            mu, _ = self.actor(state)
            mu_np = mu.cpu().numpy()[0]
            noise_scale = self.current_noise_scale(noise_scale)
            if noise_scale and noise_scale > 0.0:
                # 在归一化动作空间添加探索噪声
                mu_np = mu_np + np.random.normal(loc=0.0, scale=noise_scale, size=mu_np.shape)
            # clip 到归一化区间，再 scale 到物理动作发给 env
            mu_np = np.clip(mu_np, -1.0, 1.0)
            return mu_np, None

    def update_parameters(self):
        # 采样层演示混合（无演示/关闭时退化）
        if getattr(self, 'demo_frac', 0) > 0 and hasattr(self.memory, 'sample_mixed'):
            batch = self.memory.sample_mixed(self.batch_size, self.demo_frac)
        else:
            batch = self.memory.sample(self.batch_size)
        if batch is None:
            return None

        s  = batch['states'].to(self.device)
        a  = batch['actions'].to(self.device).view(-1, 1).float()
        r  = batch['rewards'].to(self.device).view(-1, 1)
        s2 = batch['next_states'].to(self.device)
        d  = batch['dones'].view(-1, 1).to(self.device)
        # PER IS 权重（Schaul et al. 2016）；uniform buffer 无此键则不加权
        is_w = batch.get('is_weight', None)
        if is_w is not None:
            is_w = is_w.to(self.device).view(-1, 1)

        # ---- 1. Target 动作 + 噪声 ----
        with torch.no_grad():
            a2_mu, _ = self.actor_target(s2)                  # [B,1]
            # target 平滑噪声
            noise = torch.randn_like(a2_mu) * self.policy_noise   # policy_noise ≈ 0.1
            noise = torch.clamp(noise, -self.noise_clip, self.noise_clip)
            a2 = torch.clamp(a2_mu + noise, -1.0, 1.0)            # 假设动作已归一化 [-1,1]

            # Twin Critic 取 min
            q1_next = self.q1_target(s2, a2)
            q2_next = self.q2_target(s2, a2)
            q_next  = torch.min(q1_next, q2_next)

            target = r + (1.0 - d.float()) * self.gamma * q_next
            # TD 目标夹紧（奖励量级大）
            target = torch.clamp(target, -8000.0, 8000.0)
        # ---- 2. Critic 更新 ----
        q1_pred = self.q1(s, a)
        q2_pred = self.q2(s, a)
        if is_w is not None:
            # critic 损失 = Huber/smooth-L1（截断重尾梯度）
            q1_loss = (is_w * F.smooth_l1_loss(q1_pred, target, reduction='none')).mean()
            q2_loss = (is_w * F.smooth_l1_loss(q2_pred, target, reduction='none')).mean()
        else:
            q1_loss = F.smooth_l1_loss(q1_pred, target)
            q2_loss = F.smooth_l1_loss(q2_pred, target)
        with torch.no_grad():
            td_error = torch.min(torch.abs(q1_pred - target), torch.abs(q2_pred - target))
        critic_loss = q1_loss + q2_loss
        # 非有限损失直接跳过（inf/NaN backward 后权重不可恢复）
        if not torch.isfinite(critic_loss):
            self.q1_optimizer.zero_grad()
            self.q2_optimizer.zero_grad()
            return {'q_loss': float(critic_loss), 'skipped': True}
        self.q1_optimizer.zero_grad()
        self.q2_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters())
                                       + list(self.q2.parameters()), 10.0)
        self.q1_optimizer.step()
        self.q2_optimizer.step()
        self._soft_update(self.q1_target, self.q1)
        self._soft_update(self.q2_target, self.q2)
        self.q1_scheduler.step()
        self.q2_scheduler.step()        
        # ---- 3. Actor 延迟更新 ----
        # 延迟策略更新（policy delay）。用标志记录是否执行了 actor 更新，
        # 避免后续在未定义 actor_loss 时引用它。
        actor_updated = False
        actor_loss = 0.0
        q_loss = F.smooth_l1_loss(q1_pred, target) + F.smooth_l1_loss(q2_pred, target)
        if self.total_steps % self.policy_delay == 0:
            # λ 退火；bc_lambda=0 时恒 0（BC 旁路）
            lam_now = (max(self.bc_lambda_min,
                           self.bc_lambda * (1.0 - self.total_steps / self.bc_anneal_steps))
                       if self.bc_lambda > 0 else 0.0)
            a_curr_mu, _ = self.actor(s)
            actor_loss = -self.q1(s, a_curr_mu).mean()  # 只用 q1 提梯度
            # BC 辅助（λ 小，只固化选口级行为）
            bc_log = None
            demo_mask = batch.get('demo_mask', None)
            if lam_now > 0 and demo_mask is not None and bool(demo_mask.any()):
                m = demo_mask.to(self.device).float()
                a_demo = batch['actions'].to(self.device).view(-1, 1).float()
                bc = (a_curr_mu - a_demo).pow(2).squeeze(-1)
                bc_item = (bc * m).sum() / m.sum().clamp(min=1.0)
                actor_loss = actor_loss + lam_now * bc_item
                bc_log = float(bc_item.detach())

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor_optimizer.step()

            self.actor_scheduler.step()
            # ---- 4. 软更新 Target 网络 ----
            # 延迟时才软更新 target
            self._soft_update(self.actor_target, self.actor)
            actor_updated = True

        self.total_steps += 1
        # 优先级消毒：inf/NaN 夹回有限域，防 sum-tree 被污染
        self.memory.update_priorities(batch['indices'], np.clip(
            np.nan_to_num(td_error.cpu().numpy(), nan=1.0, posinf=1e3, neginf=1.0), 0.0, 1e3))
        # PER β 退火至 1.0（作用于后续采样的 IS 权重）
        if hasattr(self.memory, 'beta'):
            self.memory.beta = min(getattr(self, "_beta_max", 0.6), self.per_beta0 +
                                   (1.0 - self.per_beta0) * self.total_steps /
                                   max(1, self.per_beta_steps))
        out = {'q_loss': q_loss.item()}
        if actor_updated:   # 只在真实 actor 更新时记录，避免占位 0 稀释 pi_loss 读数
            out['pi_loss'] = actor_loss.item()
            if bc_log is not None:          # BC 分量与当前 λ 单独入 TB
                out['bc_loss'] = bc_log
                out['bc_lambda'] = float(lam_now)
        return out

    def _soft_update(self, target, source):
        tparams = list(target.parameters())
        sparams = list(source.parameters())
        with torch.no_grad():
            torch._foreach_mul_(tparams, 1.0 - self.tau)
            torch._foreach_add_(tparams, sparams, alpha=self.tau)

    def eval(self):
        self.actor.eval()
        self.q1.eval()
        self.q2.eval()

    def train(self, mode=True):
        self.actor.train(mode)
        self.q1.train(mode)
        self.q2.train(mode)