# -*- coding: utf-8 -*-
"""SAC with TD3 backbone (GRU + CrossAttn)。
与主方法共享 Actor/QNet，差异仅在更新规则：
- 随机策略（学习 σ + 熵正则）
- 自动温度 α
- Twin Q + min（同 TD3）
- 目标含熵项：y = r + γ(min(Q₁,Q₂) − α·log π)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from copy import deepcopy
from normalization import StateNormalizer
from replay_buffers import PrioritizedLatestReplayBuffer

class SAC:
    def __init__(self, config, env):
        from agent_td3 import Actor as Td3Actor, QNet as Td3QNet

        self.device = config.device
        obs_dim = env.observation_space.shape[0]
        self.action_dim = 1
        hidden_dim = config.sac_params['hidden_dim']
        state_encoder = StateNormalizer()

        # 共享骨干（与 TD3/DDPG 完全一致）
        _wl = int(config.train_params.get('WINDOW_LEN', 32))   # 序列窗口长度
        self.actor = Td3Actor(obs_dim, state_encoder, action_dim=1, hidden_dim=hidden_dim,
                               state_dim=13, radar_token_dim=4, num_radars=32,
                               max_lenth=_wl,
                               use_att=True, use_gru=True).to(self.device)
        self.actor_target = deepcopy(self.actor)
        self.q1 = Td3QNet(obs_dim, state_encoder, action_dim=1, hidden_dim=hidden_dim,
                           state_dim=13, radar_token_dim=4, num_radars=32,
                           max_lenth=_wl,
                           use_att=True, use_gru=True).to(self.device)
        self.q2 = Td3QNet(obs_dim, state_encoder, action_dim=1, hidden_dim=hidden_dim,
                           state_dim=13, radar_token_dim=4, num_radars=32,
                           max_lenth=_wl,
                           use_att=True, use_gru=True).to(self.device)
        self.q1_target = deepcopy(self.q1)
        self.q2_target = deepcopy(self.q2)
        for p in list(self.actor_target.parameters()) + \
                 list(self.q1_target.parameters()) + list(self.q2_target.parameters()):
            p.requires_grad = False

        # SAC 专属：学习 σ（策略噪声）和 α（温度）
        self.log_std = nn.Parameter(torch.tensor([-0.5], device=self.device))   # σ≈0.61
        self.log_alpha = nn.Parameter(torch.tensor([0.0], device=self.device))  # α=1.0
        self.target_entropy = -1.0 * config.sac_params.get('target_entropy', 1.0)

        lr = config.sac_params.get('learning_rate', 3e-4)
        self.actor_optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + [self.log_std], lr=lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)

        # 回放
        self.memory = PrioritizedLatestReplayBuffer(
            capacity=config.sac_params['buffer_size'],
            latest=config.latest_lenth, seed=config.seed, device=self.device)
        self.per_beta0 = config.sac_params.get('per_beta_initial', 0.4)
        self.per_beta_steps = config.sac_params.get('per_beta_steps', 60000)
        self._beta_max = float(config.sac_params.get('per_beta_max', 0.6))
        self.gamma = config.sac_params['gamma']
        self.tau = config.sac_params['tau']
        self.batch_size = config.sac_params['batch_size']
        self.demo_frac = float(getattr(config, 'demo_frac', 0) or 0)
        self.policy_delay = config.sac_params.get('policy_delay', 2)
        self.actor_delay_steps = config.sac_params.get('actor_delay_steps', 2000)
        # BC 辅助：与 TD3/DDPG 同一套演示与辅助（公平对比）；bc_lambda=0 时旁路
        self.bc_lambda = float(config.sac_params.get('bc_lambda', 0.0))
        self.bc_lambda_min = float(config.sac_params.get('bc_lambda_min', 0.1))
        self.bc_anneal_steps = float(config.sac_params.get('bc_anneal_steps', 12000))
        # 课程感知退火：课程期冻结 λ；终档入场重置锚点
        self.bc_freeze = True
        self.bc_anneal_anchor = float(self.actor_delay_steps)
        self.total_steps = 0

    def set_bc_curriculum(self, final_stage):
        """课程晋级时由 trainer 调用"""
        if final_stage:
            self.bc_freeze = False
            self.bc_anneal_anchor = float(self.total_steps)
        else:
            self.bc_freeze = True

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @property
    def sigma(self):
        return self.log_std.exp()

    def reset_hidden(self):
        self._h = None
        if hasattr(self.actor, 'memory') and hasattr(self.actor.memory, 'reset'):
            self.actor.memory.reset()

    def eval(self):
        self.actor.eval(); self.q1.eval(); self.q2.eval()

    def train(self, mode=True):
        self.actor.train(mode); self.q1.train(mode); self.q2.train(mode)

    def select_action(self, state, noise_scale=0.2, **kwargs):
        with torch.no_grad():
            mu, _, _ = self.actor(state, h=None, return_h=True)
            mu = mu[:, -1, :] if mu.dim() > 2 else mu
            if noise_scale <= 0:
                return mu.cpu().numpy()[0], None
            else:
                eps = torch.randn_like(mu)
                a = torch.clamp(mu + self.sigma * eps, -1, 1)
                return a.cpu().numpy()[0], None

    def _sample_from_actor(self, obs):
        """从当前策略采样（用于 actor loss 和 target）"""
        mu, _, _ = self.actor(obs, h=None, return_h=True)
        mu = mu[:, -1, :]  # [B,1]
        eps = torch.randn_like(mu)
        a = torch.clamp(mu + self.sigma * eps, -1, 1)
        # 近似 log π（忽略 clip 修正，实践常用）
        log_pi = (-0.5 * ((a - mu) / self.sigma).pow(2)
                  - self.log_std - 0.5 * float(np.log(2 * np.pi)))
        return a, log_pi.sum(dim=-1)  # [B], [B]

    def update_parameters_sequence(self, batch):
        if batch is None:
            return None
        obs = batch['seq_obs']
        nxt = batch['seq_next']
        act = batch['seq_act'].to(self.device).view(-1, 1)
        rew = batch['seq_rew'].to(self.device).view(-1, 1)
        done = batch['seq_done'].to(self.device).view(-1, 1).float()
        is_w = batch.get('is_weight', None)
        if is_w is not None:
            is_w = is_w.to(self.device).view(-1, 1)

        # 1. Critic：y = r + γ(min Q' − α·log π')
        with torch.no_grad():
            a2, log_pi2 = self._sample_from_actor(nxt)
            q1n, _ = self.q1_target(nxt, a2, h=None, return_h=True)
            q2n, _ = self.q2_target(nxt, a2, h=None, return_h=True)
            q_next = torch.min(q1n, q2n) - self.alpha * log_pi2.view(-1, 1)
            target = rew + (1 - done) * self.gamma * q_next
            target = torch.clamp(target, -8000.0, 8000.0)

        q1p, _ = self.q1(obs, act, h=None, return_h=True)
        q2p, _ = self.q2(obs, act, h=None, return_h=True)
        if is_w is not None:
            q_loss = ((is_w * F.smooth_l1_loss(q1p, target, reduction='none')).mean()
                      + (is_w * F.smooth_l1_loss(q2p, target, reduction='none')).mean())
        else:
            q_loss = F.smooth_l1_loss(q1p, target) + F.smooth_l1_loss(q2p, target)
        with torch.no_grad():
            td_error = torch.min(torch.abs(q1p - target), torch.abs(q2p - target))
        if not torch.isfinite(q_loss):
            self.critic_optimizer.zero_grad()
            return {'q_loss': float(q_loss), 'skipped': True}
        self.critic_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.q1.parameters()) + list(self.q2.parameters()), 10.0)
        self.critic_optimizer.step()

        # 2. Actor + α（延迟更新）
        pi_loss_val = 0.0
        alpha_loss_val = 0.0
        if self.total_steps % self.policy_delay == 0 and \
           self.total_steps > self.actor_delay_steps:
            a_curr, log_pi = self._sample_from_actor(obs)
            q1v, _ = self.q1(obs, a_curr, h=None, return_h=True)
            q2v, _ = self.q2(obs, a_curr, h=None, return_h=True)
            q_val = torch.min(q1v, q2v)
            pi_loss = (self.alpha.detach() * log_pi - q_val).mean()

            # 课程感知 λ：课程期冻结；终档内从锚点退火
            if self.bc_lambda > 0:
                if self.bc_freeze:
                    lam_now = self.bc_lambda
                else:
                    lam_now = max(self.bc_lambda_min,
                                  self.bc_lambda * (1.0 - (self.total_steps - self.bc_anneal_anchor)
                                                    / self.bc_anneal_steps))
            else:
                lam_now = 0.0
            demo_mask = batch.get('demo_mask', None)
            if lam_now > 0 and demo_mask is not None and bool(demo_mask.any()):
                m = demo_mask.to(self.device).float()
                a_demo = batch['seq_act'].to(self.device).view(-1, 1)
                # return_h=True 返回三元组 (mu, std, h)
                mu_b, _, _ = self.actor(obs, h=None, return_h=True)
                mu_b = mu_b[:, -1, :]
                bc_item = ((mu_b - a_demo).pow(2).squeeze(-1) * m).sum() / m.sum().clamp(min=1.0)
                pi_loss = pi_loss + lam_now * bc_item
            else:
                bc_item = None

            # α 自适应：L_α = -α·(log π + H_target)
            alpha_loss = -(self.log_alpha.exp() *
                           (log_pi + self.target_entropy).detach()).mean()

            self.actor_optimizer.zero_grad()
            pi_loss.backward(retain_graph=False)
            torch.nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + [self.log_std], 10.0)
            self.actor_optimizer.step()

            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            pi_loss_val = float(pi_loss.detach())
            alpha_loss_val = float(alpha_loss.detach())

            self._soft_update(self.actor_target, self.actor)
            self._soft_update(self.q1_target, self.q1)
            self._soft_update(self.q2_target, self.q2)

        self.total_steps += 1
        if hasattr(self.memory, 'beta'):
            self.memory.beta = min(self._beta_max, self.per_beta0 +
                                   (1 - self.per_beta0) * self.total_steps /
                                   max(1, self.per_beta_steps))
        self.memory.update_priorities(batch['indices'], np.clip(
            np.nan_to_num(td_error.cpu().numpy(), nan=1.0, posinf=1e3, neginf=1.0), 0.0, 1e3))

        out = {'q_loss': q_loss.item()}
        if pi_loss_val:
            out['pi_loss'] = pi_loss_val
            out['alpha'] = float(self.alpha)
            out['sigma'] = float(self.sigma)
            if bc_item is not None:                 # BC 分量入 TB
                out['bc_loss'] = float(bc_item.detach())
                out['bc_lambda'] = float(lam_now)
        return out

    def update_parameters(self):
        if self.demo_frac > 0 and hasattr(self.memory, 'sample_mixed'):
            batch = self.memory.sample_mixed(self.batch_size, self.demo_frac)
        else:
            batch = self.memory.sample(self.batch_size)
        if batch is None:
            return None
        return self.update_parameters_sequence(batch)

    def _soft_update(self, target, source):
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_(tp.data * (1 - self.tau) + sp.data * self.tau)
