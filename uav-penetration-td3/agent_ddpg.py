import torch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.distributions import Categorical
import numpy as np
import os
from copy import deepcopy
from normalization import StateNormalizer


from replay_buffers import PrioritizedLatestReplayBuffer


N = int(360 / 5)
token_dim = int(N*4)


# 轻量 GRU，隐藏 64，batch_first=True
class GRUMemory(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, x, h=None, return_h=False):
        # x: [B, L, F] → out: [B, L, H]（保持维度，调用方自行取 [:, -1, :]）
        # 注意：不可无条件 squeeze(1)，L=1 时会压成 [B,H] 导致下游越界
        if x.dim() == 2:
            x = x.unsqueeze(1)          # [B, 1, F]
        out, h_n = self.gru(x, h)       # out:[B, L, H]  h_n:[1,B,H]
        if return_h:
            return out, h_n
        return out


class CrossAttnEncoder(nn.Module):
    """
    将多个 radar token 聚合到一个增强后的 state 向量：state(query) attend to radar(key/value).
    返回: enhanced_state [B, token_dim]，以及可选的 attention 权重 [B, n_radars]
    """
    def __init__(self, radar_token_dim=5, state_dim=11, token_dim=64, heads=2):
        super().__init__()
        self.radar_proj = nn.Linear(radar_token_dim, token_dim)   # K/V 映射
        self.state_proj = nn.Linear(state_dim, token_dim)   # Q 映射
        self.attn = nn.MultiheadAttention(token_dim, heads, dropout=0., batch_first=True)
        self.fc_out = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        self.ln = nn.LayerNorm(token_dim)

    def forward(self, radar, state,return_attn=False):
        # radar: [B, k, 1]   state: [B, 10]
        r = self.radar_proj(radar)                      # [B, k, 64]
        q = self.state_proj(state).unsqueeze(1)         # [B, 1, 64]
        out, attn_weights = self.attn(q, r, r)                     # [B,1,64]
        out = out.squeeze(1)                            # [B,64]
        if return_attn:
            # 返回 attention weights 的雷达维度分布
            return out, attn_weights.squeeze(1)        
        out = self.fc_out(out) + q.squeeze(1)           # 残差
        return self.ln(out)                             # [B,64]

class Actor(nn.Module):
    def __init__(self, obs_dim, state_encoder, action_dim=1, hidden_dim=128,
                 state_dim=10, radar_token_dim=2, num_radars=N,
                 network_arch='HPE', use_global=False):
        super().__init__()
        self.state_dim      = state_dim
        self.radar_token_dim= radar_token_dim
        self.num_radars     = num_radars
        self.action_dim     = action_dim
        self.hidden_dim     = hidden_dim
        self.device         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 1. 交叉注意
        self.cross_attn = CrossAttnEncoder(radar_token_dim, state_dim, token_dim=hidden_dim).to(self.device)
        self.state_encoder = state_encoder

        # 2. 融合
        fusion_dim = hidden_dim + state_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        ).to(self.device)

        # 3. GRU 记忆
        self.memory = GRUMemory(hidden_dim, 64).to(self.device)
        self.gru_hidden = 64

        # 4. 策略头：GRU 记忆 ⊕ 末帧状态直连（reactive 通路，与主方法对称）
        self.mu     = nn.Linear(64 + state_dim, action_dim).to(self.device)
        self.log_std= nn.Linear(64 + state_dim, action_dim).to(self.device)
        # 残差式零初始化：GRU 列置零 → 初始策略 = 纯 reactive，记忆从零生长
        nn.init.zeros_(self.mu.weight[:, :self.gru_hidden])
        nn.init.zeros_(self.log_std.weight[:, :self.gru_hidden])

    # -------------------- 前向：单步 / 序列 + done 掩码 --------------------
    def forward(self, obs, h=None, seq_mode=False, return_h=False, done=None):
        # 维度统一
        if not seq_mode and obs.dim() == 2:          # 机载单帧 [B,F]
            obs = obs.unsqueeze(1)                   # [B,1,F]
        B, L, _ = obs.shape
        obs = obs.view(B * L, -1)                      # [B*L, F]
        base  = obs[:, :self.state_dim]                # [B*L, S]
        radar = obs[:, self.state_dim:].view(B*L, self.num_radars, self.radar_token_dim)

        radar_feat = self.cross_attn(radar, base)      # [B*L, H]
        x = torch.cat([radar_feat, base], -1)          # [B*L, H+S]
        x = self.fusion(x)                             # [B*L, H]
        x = x.view(B, L, -1)                           # [B, L, H]

        # GRU 前向
        if seq_mode or h is not None:
            out, h_n = self.memory(x, h, return_h=True)   # [B, L, H] , [1, B, H]

            # ---- 批量 done 掩码 ----
            if done is not None:                             # [B, L]
                # 构造「累计 done」：一旦某帧 done=1，其后所有位置都掩 0
                done_mask = done.float()                     # [B, L]
                done_mask = torch.cumsum(done_mask, dim=1)   # 0→1→2…
                done_mask = (done_mask == 0).float()         # 未 done=1，done 及之后=0
                done_mask = done_mask.unsqueeze(0)           # [1, B, L]  匹配 h_n 形状
                h_n = h_n * done_mask[:, :, -1:]             # 只影响最后一步输出 h_n
                done_mask = done_mask.squeeze(0).unsqueeze(-1)
                # 中间帧 hidden 也清零：out 乘 done mask
                out = out * done_mask       # [B, L, H] * [B, L, 1]
        else:
            out = self.memory(x)                          # 单步
            h_n = None

        # 策略头（GRU 记忆 ⊕ 末帧状态直连 reactive 通路）
        base_seq = base.view(B, L, self.state_dim)         # [B,L,S]
        head_in = torch.cat([out, base_seq], -1)           # [B,L, H+S]
        mu      = torch.tanh(self.mu(head_in))            # [B,L,1]
        log_std = torch.clamp(self.log_std(head_in), -20, 2)
        std     = log_std.exp()

        if not seq_mode:                              # 单步调用
            mu  = mu.squeeze(1)                       # [B,1]
            std = std.squeeze(1)

        if return_h:
            return mu, std, h_n
        return mu, std

    # -------------------- 采样（连续动作）--------------------
    def sample(self, obs, h=None, seq_mode=False, done=None, **kwargs):
        mu, std, h_n = self.forward(obs, h=h, seq_mode=seq_mode,
                                    return_h=True, done=done)
        # 这里可加可学习的随机策略，目前直接取确定值
        a = torch.clamp(mu, -1.0, 1.0)
        return a, h_n          # 返回动作 + 新隐状态（在线用）
    

class QNet(nn.Module):
    """
    连续动作版 Q(s,a) 网络
    支持 seq_mode=True 时 [B,L,*] 逐帧 GRU  rollout
    done 掩码：遇到 episode 边界清零隐状态
    """
    def __init__(self, obs_dim, state_encoder, action_dim=1, hidden_dim=128,
                 state_dim=10, radar_token_dim=2, num_radars=N, use_global=False):
        super().__init__()
        self.state_dim      = state_dim
        self.radar_token_dim= radar_token_dim
        self.num_radars     = num_radars
        self.action_dim     = action_dim
        self.hidden_dim     = hidden_dim
        self.device         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 1. 交叉注意
        self.cross_attn = CrossAttnEncoder(radar_token_dim, state_dim, token_dim=hidden_dim).to(self.device)
        self.state_encoder = state_encoder

        # 2. 融合：雷达特征 + 状态 + 动作
        fusion_dim = hidden_dim + state_dim + action_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        ).to(self.device)

        # 3. GRU 记忆
        self.memory = GRUMemory(hidden_dim, 64).to(self.device)
        self.gru_hidden = 64

        # 4. Q 值输出：GRU 末帧 ⊕ 末帧状态直连（reactive 通路，与 Actor 对称）
        self.q_head = nn.Linear(64 + state_dim, 1).to(self.device)
        # 残差式零初始化：GRU 列置零 → 初始 Q = 纯 reactive 估值
        nn.init.zeros_(self.q_head.weight[:, :self.gru_hidden])

    # -------------------- 前向：单步 / 序列 双模式 --------------------
    def forward(self, obs, action, h=None, seq_mode=False, return_h=False, done=None):
        """
        obs   : [B, F] or [B, L, F]
        action: [B, 1] or [B, L, 1]
        h     : None 或外部隐状态（在线滚动用）
        done  : [B, L] 训练时传入，用于逐帧清零
        return_h: 是否把最后一帧/最后一步隐状态返回（在线用）
        """
        # 维度统一
        if not seq_mode:                    # 机载/评估单帧
            obs   = obs.unsqueeze(1)        # [B, F] → [B, 1, F]
            action= action.unsqueeze(1)     # [B, 1] → [B, 1, 1]


        # 批量特征提取（无循环）
        B, L, _ = obs.shape
        # 把 L 并入 batch → [B*L, *]
        obs_flat   = obs.view(B * L, -1)
        base_flat  = obs_flat[:, :self.state_dim]                      # [B*L, S]
        radar_flat = obs_flat[:, self.state_dim:].view(B * L, self.num_radars, self.radar_token_dim)
        action_flat= action.view(B * L, self.action_dim)               # [B*L, 1]

        # 一次前向
        radar_feat = self.cross_attn(radar_flat, base_flat)            # [B*L, H]
        x = torch.cat([radar_feat, base_flat, action_flat], -1)        # [B*L, H+S+1]
        x = self.fusion(x)                                             # [B*L, H]
        feat = x.view(B, L, -1)                                        # [B, L, H]

        # 批量 done 掩码（无循环）
        if seq_mode or h is not None:
            out, h_n = self.memory(feat, h, return_h=True)             # out:[B,L,H]  h_n:[1,B,H]

            if done is not None:                                       # [B, L]
                # 累计 done：一旦某帧 done=1，其后所有位置掩 0
                done_mask = torch.cumsum(done.int(), dim=1)            # [B, L]  0→1→2…
                done_mask = (done_mask == 0).float()                   # 未 done=1，done 及之后=0
                # 同时掩 hidden 输出 & 最终 h_n
                out = out * done_mask.unsqueeze(-1)                    # [B, L, H]
                h_n = h_n * done_mask[:, -1].unsqueeze(0).unsqueeze(-1)  # [1,B,1] 只影响最后一步
        else:
            out = self.memory(feat)                                    # 单步
            h_n = None

        # Q 值（GRU 末帧 ⊕ 末帧状态直连；动作已在 fusion 层与特征交互）
        base_2d = base_flat.view(B, L, self.state_dim)
        q = self.q_head(torch.cat([out, base_2d], -1))    # [B, L, 1]

        # 返回格式
        if not seq_mode:                     # 单步调用
            q = q.squeeze(1)                 # [B, 1]
        if return_h:
            return q, h_n
        return q          # [B, L] or [B]


# 普通DDPG算法

class DDPG:
    """
    Standard DDPG implementation (deterministic policy gradient):
    - Deterministic Actor (use `Actor`'s mu output)
    - Single Q critic (`QNet`) with target network
    - Soft updates for both actor and critic targets
    - No entropy / temperature terms (unlike SAC)
    """
    def __init__(self, config, env):
        self.device = config.device
        obs_dim = env.observation_space.shape[0]
        self.action_dim = 1                         # 连续 1-D
        hidden_dim = config.sac_params['hidden_dim']

        state_encoder = StateNormalizer()
        # 网络统一：直接复用 agent_td3 的 Actor/QNet（同骨干同维度），
        # DDPG 行 = 同一网络 + 经典 DDPG 更新规则（单 critic/无平滑/无周期延迟）
        from agent_td3 import Actor as Td3Actor, QNet as Td3QNet
        _wl = int(config.train_params.get('WINDOW_LEN', 32))
        self.actor = Td3Actor(obs_dim, state_encoder, action_dim=1, hidden_dim=hidden_dim,
                              state_dim=13, radar_token_dim=4, num_radars=32,
                              max_lenth=_wl,
                              use_att=True, use_gru=True).to(self.device)
        self.actor_target = deepcopy(self.actor)

        # Critic (single Q) and target
        self.q = Td3QNet(obs_dim, state_encoder, action_dim=1, hidden_dim=hidden_dim,
                         state_dim=13, radar_token_dim=4, num_radars=32,
                         max_lenth=_wl,
                         use_att=True, use_gru=True).to(self.device)
        self.q_target = deepcopy(self.q)

        # Freeze targets
        for p in list(self.actor_target.parameters()) + list(self.q_target.parameters()):
            p.requires_grad = False

        # Optimizers
        lr = config.sac_params['learning_rate']
        self.decay_step = config.sac_params.get('decay_steps', 10000)
        min_lr = config.sac_params.get('min_lr', 1e-5)
        # 课程学习下 lr 恒定（与 agent_td3 同步）：cosine 退火会让课程后半程学习率过低
        def lr_lambda(step):
            return 1.0
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(self.actor_optimizer, lr_lambda)
        self.critic_optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.critic_scheduler = torch.optim.lr_scheduler.LambdaLR(self.critic_optimizer, lr_lambda)

        # Replay & hyperparams

        self.memory = PrioritizedLatestReplayBuffer(capacity=config.sac_params['buffer_size'],latest=config.latest_lenth,seed=config.seed, device=self.device)
        # PER β 退火参数（Schaul et al. 2016）
        self.per_beta0 = config.sac_params.get('per_beta_initial', 0.4)
        self.per_beta_steps = config.sac_params.get('per_beta_steps', 60000)
        # actor 延迟启动（与 SAC/TD3 同款保护）
        self.actor_delay_steps = config.sac_params.get('actor_delay_steps', 5000)
        self.gamma = config.sac_params['gamma']
        self.tau = config.sac_params['tau']
        self.batch_size = config.sac_params['batch_size']
        self.bc_lambda = float(config.sac_params.get('bc_lambda', 0.5))          # BC 起始权重
        self.bc_lambda_min = float(config.sac_params.get('bc_lambda_min', 0.1)) # 退火下限
        # 课程感知退火（同 agent_td3）：课程期冻结 λ；终档入场重置锚点
        self.bc_anneal_steps = float(config.sac_params.get('bc_anneal_steps', 12000))
        self.bc_freeze = True
        self.bc_anneal_anchor = float(config.sac_params.get('actor_delay_steps', 5000))
        self.total_steps = 0
        self._h_actor  = None
        self._h_critic = None

    def set_bc_curriculum(self, final_stage):
        """课程晋级时由 trainer 调用（语义同 agent_td3）"""
        if final_stage:
            self.bc_freeze = False
            self.bc_anneal_anchor = float(self.total_steps)
        else:
            self.bc_freeze = True

    def reset_hidden(self):
        self._h_actor  = None
        self._h_critic = None
        self._cache_age = 0

    def current_noise_scale(self,noise_scale):
        """固定探索噪声 σ=0.1（同 agent_td3，对比公平：同骨干同探索）；评估路径恒 0。"""
        if noise_scale <= 0:
            return 0.0
        return 0.1


    # -------------------- 在线单步推理（状态滚动）--------------------
    def select_action(self, state, noise_scale=0.0, use_cache=False):
        """
        每步处理完整 32 帧窗口、从 h=0 起算（与训练逐位一致）。
        agent_td3 的 Actor 自带 pack_radar_batch，直接喂 [[32帧]] 包裹格式。
        """
        with torch.no_grad():
            mu, _, _ = self.actor(state, h=None, return_h=True)
            mu = mu[:, -1, :].squeeze(0)
            mu_np = mu.cpu().numpy()
            noise_scale = self.current_noise_scale(noise_scale)
            if noise_scale > 0:
                mu_np += np.random.normal(0, noise_scale, size=mu_np.shape)
            mu_np = np.clip(mu_np, -1.0, 1.0)
            return mu_np, None
    # -------------------- 兼容旧接口（单步）--------------------
    def update_parameters(self, batch=None):
        """原接口：把单步 batch 包装成 L=1 的序列，再复用序列逻辑"""
        if batch is None:
            return None
        # 把 dict [B, *] → [B, 1, *]
        seq_batch = {k: v.unsqueeze(1) for k, v in batch.items()
                     if k in ['states', 'actions', 'rewards',
                              'next_states', 'dones']}
        seq_batch['indices'] = batch['indices']
        return self.update_parameters_sequence(seq_batch)


    def update_parameters_sequence(self, batch):
        """
        batch 来自 PrioritizedLatestReplayBuffer.sample()：
        每条 Experience = 一个 32 帧窗口 + 窗口末帧的转移 (s_T, a_T, r, s_{T+1}, done)。
        网络复用 agent_td3 的 Actor/QNet（自带 pack 与决策帧动作注入），
        更新规则为经典 DDPG：单 critic、无目标平滑噪声、
        无周期性策略延迟（仅保留启动延迟保护）。
        """
        if batch is None:
            return None
        obs   = batch['seq_obs']
        nxt   = batch['seq_next']
        act   = batch['seq_act'].to(self.device).view(-1, 1)      # [B,1]
        rew   = batch['seq_rew'].to(self.device).view(-1, 1)      # [B,1]
        done  = batch['seq_done'].to(self.device).view(-1, 1).float()
        is_w = batch.get('is_weight', None)
        if is_w is not None:
            is_w = is_w.to(self.device).view(-1, 1)

        # --- Critic: TD target（无目标平滑噪声 = DDPG 特征） ---
        with torch.no_grad():
            a_next, _, _ = self.actor_target(nxt, h=None, return_h=True)
            a_next = a_next[:, -1, :]                                   # [B,1]
            q_next, _ = self.q_target(nxt, a_next, h=None, return_h=True)
            target = rew + (1.0 - done) * self.gamma * q_next          # [B,1]
            # TD 目标夹紧（同 agent_td3；奖励量级下 |Q|≤~3k）
            target = torch.clamp(target, -8000.0, 8000.0)

        q_pred, _ = self.q(obs, act, h=None, return_h=True)
        # critic 损失 = Huber/smooth-L1（与 agent_td3 同步）：重尾奖励下 MSE
        # 与 PER 采样构成发散正反馈；smooth-L1 截断尾部梯度
        if is_w is not None:
            q_loss = (is_w * F.smooth_l1_loss(q_pred, target, reduction='none')).mean()
        else:
            q_loss = F.smooth_l1_loss(q_pred, target)
        with torch.no_grad():
            td_error = torch.abs(q_pred - target).squeeze(-1)          # [B]
        # 非有限损失守门：inf/NaN backward 权重不可恢复
        if not torch.isfinite(q_loss):
            self.critic_optimizer.zero_grad()
            return {'q_loss': float(q_loss), 'skipped': True}
        self.critic_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)   # 梯度裁剪
        self.critic_optimizer.step()
        self.critic_scheduler.step()

        # --- Actor update（延迟启动：critic 先在探索数据上成形，防策略塌缩） ---
        actor_loss = torch.tensor(0.0, device=self.device)
        actor_on = self.total_steps > getattr(self, 'actor_delay_steps', 5000)
        if actor_on:
            # λ 退火（课程感知，同 agent_td3）：课程期冻结；终档内从锚点退火
            if self.bc_lambda > 0:
                if self.bc_freeze:
                    lam_now = self.bc_lambda
                else:
                    lam_now = max(self.bc_lambda_min,
                                  self.bc_lambda * (1.0 - (self.total_steps - self.bc_anneal_anchor)
                                                    / self.bc_anneal_steps))
            else:
                lam_now = 0.0
            a_curr, _, _ = self.actor(obs, h=None, return_h=True)
            a_curr = a_curr[:, -1, :]                                   # [B,1]
            q_val, _ = self.q(obs, a_curr, h=None, return_h=True)
            actor_loss = -q_val.mean()
            # BC 辅助（同 agent_td3；λ 小，只固化选口级行为）
            bc_log = None
            demo_mask = batch.get('demo_mask', None)
            if lam_now > 0 and demo_mask is not None and bool(demo_mask.any()):
                m = demo_mask.to(self.device).float()
                a_demo = batch['seq_act'].to(self.device).view(-1, 1)
                bc = (a_curr - a_demo).pow(2).squeeze(-1)
                bc_item = (bc * m).sum() / m.sum().clamp(min=1.0)
                actor_loss = actor_loss + lam_now * bc_item
                bc_log = float(bc_item.detach())
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)   # 梯度裁剪
            self.actor_optimizer.step()
            self.actor_scheduler.step()

        # --- Soft update targets ---
        self._soft_update(self.actor_target, self.actor)
        self._soft_update(self.q_target, self.q)

        self.total_steps += 1
        # 优先级消毒：inf/NaN 夹回有限域，防 sum-tree 中毒
        self.memory.update_priorities(batch['indices'], np.clip(
            np.nan_to_num(td_error.cpu().numpy(), nan=1.0, posinf=1e3, neginf=1.0), 0.0, 1e3))
        # PER β 退火：0.4 → 1.0（作用于后续采样的 IS 权重）
        if hasattr(self.memory, 'beta'):
            self.memory.beta = min(getattr(self, "_beta_max", 0.6), self.per_beta0 +
                                   (1.0 - self.per_beta0) * self.total_steps /
                                   max(1, self.per_beta_steps))
        out = {'q_loss': q_loss.item()}
        if actor_on:   # 只在真实 actor 更新时记录，避免占位 0 稀释读数
            out['pi_loss'] = actor_loss.item()
            if bc_log is not None:          # BC 分量与当前 λ 单独入 TB
                out['bc_loss'] = bc_log
                out['bc_lambda'] = float(lam_now)
        return out

    def _seq_to_tensor(self, seq_list):
        """PER.sample 的窗口列表 → [B, L, F] 张量（解开 [[32帧]] 包裹）"""
        if torch.is_tensor(seq_list):
            return seq_list.to(self.device)
        xs = []
        for s in seq_list:
            if isinstance(s, (list, tuple)) and len(s) == 1 and \
               isinstance(s[0], (list, tuple, np.ndarray)):
                s = s[0]
            xs.append(np.asarray(s, dtype=np.float32))
        return torch.as_tensor(np.stack(xs, axis=0)).to(self.device)

    def _soft_update(self, target, source):
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_(tp.data * (1 - self.tau) + sp.data * self.tau)

    def eval(self):
        self.actor.eval()
        self.q.eval()

    def train(self, mode=True):
        self.actor.train(mode)
        self.q.train(mode)