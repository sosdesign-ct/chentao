# TD3算法实现，基于连续动作空间的DDPG改进

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.distributions import Categorical
import numpy as np
import os
from copy import deepcopy
from normalization import StateNormalizer
from torch.nn.utils.rnn import pad_sequence,pad_packed_sequence,pack_padded_sequence

from replay_buffers import PrioritizedLatestReplayBuffer


N = int(360 / 5)
token_dim = int(N*4)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def _fast_uniform_pack(list_of_seq):
    """快路径：更新阶段的均匀批（每个元素 = [List[T 帧×ndarray(D)]] 或 List[T 帧]）。
    全部帧等长时用一次 C 级 numpy 转换得到 [B,T,D]；任何不规则输入返回 None 走慢路径。"""
    try:
        s0 = list_of_seq[0]
        # 解开 batch=1 的包裹 [[]]
        if isinstance(s0, (list, tuple)) and len(s0) == 1 and \
           isinstance(s0[0], (list, tuple, np.ndarray)) and not isinstance(s0[0], np.ndarray):
            s0 = s0[0]
        if not isinstance(s0, (list, tuple)) or len(s0) < 2:
            return None
        if not isinstance(s0[0], np.ndarray) or s0[0].ndim != 1:
            return None
        rows = []
        for s in list_of_seq:
            if isinstance(s, (list, tuple)) and len(s) == 1 and \
               isinstance(s[0], (list, tuple, np.ndarray)) and not isinstance(s[0], np.ndarray):
                s = s[0]
            if isinstance(s, np.ndarray):
                rows.append(s.astype(np.float32, copy=False))
            else:
                rows.append(np.asarray(s, dtype=np.float32))
        X = np.stack(rows, axis=0)          # [B, T, D]
        if X.ndim != 3:
            return None
        return X
    except Exception:
        return None


def pack_radar_batch(list_of_seq,max_lenth=32, max_radar=32,radar_token_dim=4,state_dim=13):
    """
    输入: list_of_seq 长度 = B
          每个元素是 List[Tensor] 长度 = T
          每个 Tensor 形状 (n_radars, d)  n_radars<=max_radar
    返回:
        x  : (B, T, max_radar, d)  0-pad
        mask: (B, T, max_radar)    True=real
    """
    B = len(list_of_seq)
    d = radar_token_dim

    # ---------- 快路径：均匀 [B][T][D] 批（训练更新的主流输入） ----------
    # 慢路径等价性：对等长 139 维帧，逐帧 slice(11)+reshape(32,4)+view(128) 是恒等变换，
    # mask=全 True、time_mask=前 T 帧真、T<max_lenth 时零填充 —— 与慢路径完全一致
    X = _fast_uniform_pack(list_of_seq)
    if X is not None and X.shape[1] == max_lenth and X.shape[2] == state_dim + max_radar * d:
        x = torch.as_tensor(X, dtype=torch.float32, device=device)   # [B,T,139]
        mask = torch.ones(B, max_lenth, max_radar, dtype=torch.bool, device=device)
        time_mask = torch.ones(B, max_lenth, dtype=torch.bool, device=device)
        return x, mask, time_mask

    x_pad, mask = [], []
    time_mask = torch.zeros(B, max_lenth, dtype=torch.bool, device=device)

    # --- 格式归一化：确保 list_of_seq 是 [B][T][D] 的嵌套 numpy 数组 ---
    _norm = []
    for seq in list_of_seq:
        if isinstance(seq, torch.Tensor):
            seq = seq.cpu().numpy()
        elif isinstance(seq, (list, tuple)):
            if len(seq) == 1 and isinstance(seq[0], (list, tuple, np.ndarray)):
                seq = seq[0]
            seq = np.array([np.asarray(o, dtype=np.float32) for o in seq])
        _norm.append(seq)
    # 检测：如果每个元素是 1D 观测（不是 2D 序列），说明是单条序列被拆成了批次
    # 需要重新包装为 batch=1 的格式
    if len(_norm) > 0 and isinstance(_norm[0], np.ndarray) and _norm[0].ndim == 1:
        _norm = [np.stack(_norm, axis=0)]  # [T,D] → 包成 batch=1
    list_of_seq = _norm

    for b in range(B):
        T = len(list_of_seq[b])
        seq_pad, seq_mask = [], []
        time_mask[b, :T] = True   #前t帧为真实向量  
        pad_t  = max_lenth - T               # 需要补的帧数
        tmp = list_of_seq[b][:, :state_dim] if isinstance(list_of_seq[b], torch.Tensor) \
            else [r[:state_dim] for r in list_of_seq[b]]
        if isinstance(tmp, torch.Tensor):           # 已是一张 Tensor
            state = tmp.to(device)
        elif isinstance(tmp[0], torch.Tensor):      # List[Tensor]
            state = torch.stack(tmp, dim=0).to(device)
        else:                                       # List[list] / ndarray
            state = torch.as_tensor(np.array(tmp), dtype=torch.float32, device=device)

        for t in range(T):
            obs_t = np.asarray(list_of_seq[b][t], dtype=np.float32)   # 确保 numpy
            radar = obs_t[state_dim:].reshape(-1, radar_token_dim)  # (n, d)
            if isinstance(radar, np.ndarray):
                tok = torch.from_numpy(radar).float()
            else:                         # 已经是 Tensor
                tok = radar.float()     # 保证 dtype 是 float32
            imask  = torch.ones(tok.size(0), dtype=torch.bool)
            seq_pad.append(tok)                          # 真实 tensor
            seq_mask.append(imask)
        # 对当前 batch-element 的 T 个 tensor 做 pad → (T, max_n, d)
        seq_pad = pad_sequence(seq_pad, batch_first=True).to(device)   # (T, max_n, d)
        seq_mask = pad_sequence(seq_mask, batch_first=True, padding_value=False).to(device)
        # 再统一 pad 到全局 max_radar
        pad_n = max_radar - seq_pad.size(1)
        if pad_n > 0:
            seq_pad = torch.cat([seq_pad, torch.zeros(T, pad_n, d,
                                         dtype=seq_pad.dtype,
                                         device=seq_pad.device)], dim=1).to(device)
            seq_mask = torch.cat([seq_mask, torch.zeros(T, pad_n, dtype=seq_mask.dtype, device=seq_mask.device)], dim=1).to(device)
        seq_pad = seq_pad.view(T, max_radar*radar_token_dim).to(device)  # 展平为 (T, max_radar*d)
        seq_pad = torch.cat([state, seq_pad], dim=1)        
        if pad_t>0:
            zero_pad = torch.zeros(pad_t, max_radar*d+state_dim, device=device)
            zero_msk = torch.zeros(pad_t, max_radar, dtype=torch.bool, device=device)
            seq_pad = torch.cat([seq_pad,zero_pad], dim=0)
            seq_mask =torch.cat([seq_mask, zero_msk], dim=0)
        x_pad.append(seq_pad)
        mask.append(seq_mask)
    x = torch.stack(x_pad, dim=0)      # (B, T, max_radar, d)
    mask = torch.stack(mask, dim=0)    # (B, T, max_radar)
    return x, mask,time_mask


def is_seq(obs):
    inner = obs[0]
    if isinstance(inner, (list, np.ndarray, torch.Tensor)):
        if isinstance(inner[0], (list, np.ndarray, torch.Tensor)):  # 一维向量 → 单步                        # 二维矩阵 → 序列
            return len(obs), len(inner), 3      # (B, L, F)
    else:                                        # 标量 → 单步
        return 1, len(obs), 1

# 轻量 GRU，隐藏 64，batch_first=True
class GRUMemory(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers,
                          batch_first=True, bidirectional=False)

    # 统一接口：支持长度掩码 + done 就地重置
    def forward(self, x, h=None, lengths=None, done=None, return_h=False):
        """
        x:       (B, L, input_dim)
        h:       (num_layers, B, hidden)
        lengths: (B,)  真实长度，None=整序列
        done:    (B, L)  0=继续 1=逻辑截断（就地重置 h）
        """
        B, L, _ = x.shape
        device = x.device
        if lengths is not None:
            lengths = lengths.to(device)
        # flatten_parameters：权重非连续时 cuDNN 每次调用都重排内存；
        # .to(device)/load_state_dict 后可能重新散列，放在 forward 里调用最稳妥
        self.gru.flatten_parameters()
        # 1. 长度 mask：把 padding 步的 x 直接置 0（done 也同步置 0）
        if lengths is not None:
            len_mask = (torch.arange(L, device=device).unsqueeze(0) < lengths.unsqueeze(1))  # (B,L)
            x = x * len_mask.unsqueeze(-1)          # padding 帧输入=0
            if done is not None:
                done = done * len_mask.float()      # padding 位置 done 也失效

        # 2. done 重置：把 x 中 done=1 的位置直接置 0（等价于 h 清零）
        if done is not None:
            x = x * (1 - done.unsqueeze(-1))        # done 位置输入=0 → h 自然被清零

        # 3. 一次性 pack + GRU（padding 帧已被置 0，不会参与计算）
        if lengths is not None:
            x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            pack_mode = True
        else:
            pack_mode = False

        if h is None:
            h = torch.zeros(self.num_layers, B, self.hidden_dim, device=device)

        if pack_mode:
            out, h_n = self.gru(x, h)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=L)
        else:
            out, h_n = self.gru(x, h)

        if return_h:
            return out, h_n
        return out


class CrossAttnEncoder(nn.Module):
    """
    将变长雷达 token 聚合到状态向量：state(query) attend to radar(key/value)
    输入:
        radar: [B, T, N, radar_token_dim]  or [B, N, radar_token_dim]  (N<=max_radar)
        state: [B, T, state_dim]           or [B, state_dim]
        mask : [B, T, N]  or [B, N]        True=real radar
    返回:
        enhanced_state: [B, T, token_dim]  or [B, token_dim]
        attn_weights:   [B, T, N]         or [B, N]  (可选)
    """
    def __init__(self, radar_token_dim=5, state_dim=10, token_dim=128, heads=2, max_radar=64):
        super().__init__()
        self.token_dim = token_dim
        self.heads = heads
        self.head_dim = token_dim // heads
        assert self.head_dim * heads == token_dim, "token_dim must be divisible by heads"

        # 独立投影层（Q 来自 state，K/V 来自 radar）
        self.q_proj = nn.Linear(state_dim, token_dim)
        self.k_proj = nn.Linear(radar_token_dim, token_dim)
        self.v_proj = nn.Linear(radar_token_dim, token_dim)
        self.out_proj = nn.Linear(token_dim, token_dim)
        self.register_buffer('virtual_radar', torch.zeros(radar_token_dim))   # 初始 0
        # 输出 MLP + 残差
        self.fc_out = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        self.ln = nn.LayerNorm(token_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        # 更保守的初始化
        gain = 0.1
        for proj in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(proj.weight, gain=gain)
            if proj.bias is not None:
                nn.init.constant_(proj.bias, 0.0)

    def forward(self, radar, state, mask=None, return_attn=False):
        ndim = radar.dim()
        if ndim == 3:  # 单帧 B×N×D
            radar = radar.unsqueeze(1)    # B×1×N×D
            state = state.unsqueeze(1)    # B×1×D
            mask = mask.unsqueeze(1) if mask is not None else None

        if radar is None or state is None:
            raise ValueError("radar/state is None - check dataloader/collation")

        B, T, N, _ = radar.shape
        virtual_token = self.virtual_radar.view(1, 1, 1, -1)  # [1,1,1,D]
        virtual_token = virtual_token.expand(B, T, 1, -1)  # [B, T, 1, D]
        radar_ext = torch.cat([radar, virtual_token], dim=2)
        # 扩展 mask
        if mask is not None:
            virtual_mask = torch.ones(B, T, 1, dtype=torch.bool, device=mask.device)
            mask_ext = torch.cat([mask, virtual_mask], dim=2)  # [B, T, N+1]
        else:
            mask_ext = None
        # 投影
        q = self.q_proj(state)            # [B, T, token_dim]
        k = self.k_proj(radar_ext)            # [B, T, N, token_dim]
        v = self.v_proj(radar_ext)            # [B, T, N, token_dim]

        # reshape for multi-head: [B*T, ..., token_dim] → [B*T, ..., H, d] → [B*T, H, ..., d]
        q = q.view(B * T, 1, self.token_dim)
        k = k.view(B * T, N+1, self.token_dim)
        v = v.view(B * T, N+1, self.token_dim)

        # split heads
        q = q.view(B * T, 1, self.heads, self.head_dim).transpose(1, 2)  # (BT, H, 1, d)
        k = k.view(B * T, N+1, self.heads, self.head_dim).transpose(1, 2)  # (BT, H, N, d)
        v = v.view(B * T, N+1, self.heads, self.head_dim).transpose(1, 2)  # (BT, H, N, d)

        # L2 归一化 Q/K 以稳定 softmax
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # compute attention logits: (BT, H, 1, N)
        attn_logits = torch.matmul(q, k.transpose(-2, -1))  # no scaling needed after normalize

        # apply mask
        if mask_ext is not None:
            mask_flat = mask_ext.view(B * T, N+1)  # (BT, N)
            # mask: True = real, so invalid positions are ～mask
            attn_logits = attn_logits.masked_fill(
                (~mask_flat).unsqueeze(1).unsqueeze(1), float('-inf')
            )

        # softmax
        attn_weights = F.softmax(attn_logits, dim=-1)  # (BT, H, 1, N)

        # weighted sum
        out = torch.matmul(attn_weights, v)  # (BT, H, 1, d)
        out = out.transpose(1, 2).contiguous().view(B * T, 1, self.token_dim)  # (BT, 1, D)
        out = out.squeeze(1)  # (BT, D)

        # output projection
        out = self.out_proj(out)

        # residual + MLP + LN
        out = self.fc_out(out) + out
        out = self.ln(out).view(B, T, self.token_dim)

        # reshape attn for return
        attn_weights = attn_weights.squeeze(2)          # (BT, H, N)
        attn_weights = attn_weights.mean(dim=1)         # (BT, N)
        attn_weights = attn_weights.view(B, T, N+1)       # (B, T, N)

        if ndim == 3:
            out = out.squeeze(1)
            attn_weights = attn_weights.squeeze(1)

        if return_attn:
            return out, attn_weights
        return out

class Actor(nn.Module):
    def __init__(self, obs_dim, state_encoder, action_dim=1, hidden_dim=128,
                 state_dim=10, radar_token_dim=4, num_radars=32,max_lenth=32,
                 network_arch='HPE', use_global=False,
                 use_att=True, use_gru=True):
        super().__init__()
        self.state_dim      = state_dim
        self.radar_token_dim= radar_token_dim
        self.num_radars     = num_radars
        self.action_dim     = action_dim
        self.hidden_dim     = hidden_dim
        self.device         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.max_lenth = max_lenth
        # 1. 雷达编码：交叉注意力（默认）或 均值池化（消融 --no-att）
        self.use_att = use_att
        if use_att:
            self.cross_attn = CrossAttnEncoder(radar_token_dim, state_dim, token_dim=hidden_dim).to(self.device)
        else:
            self.radar_pool = nn.Sequential(
                nn.Linear(radar_token_dim, hidden_dim), nn.ReLU(),
            ).to(self.device)
        self.state_encoder = state_encoder

        # 2. 融合
        fusion_dim = hidden_dim + state_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
        ).to(self.device)

        # 3. GRU 记忆（消融 --no-gru 时退化为逐帧无记忆）
        self.use_gru = use_gru
        if use_gru:
            self.memory = GRUMemory(hidden_dim, 128).to(self.device)
            mem_dim = 128
        else:
            self.memory = None
            mem_dim = hidden_dim

        # 4. 策略头：GRU 记忆通路 + 末帧状态直连（reactive 通路）
        #    直连让"sin(舷角)→转向"这类单帧线性可解的映射不必穿过 32 步递归
        self.mu     = nn.Linear(mem_dim + state_dim, action_dim).to(self.device)
        self.log_std= nn.Linear(mem_dim + state_dim, action_dim).to(self.device)
        # 残差式零初始化：GRU 通路权重置零 → 初始策略 = 纯 reactive（等价 MLP），
        # 记忆贡献由梯度从零按需生长，保证起步学习速度 ≥ MLP
        if use_gru:
            nn.init.zeros_(self.mu.weight[:, :mem_dim])
            nn.init.zeros_(self.log_std.weight[:, :mem_dim])
    # -------------------- 前向：单步 / 序列 + done 掩码 --------------------
    def forward(self, obs, h=None, lengths=None, done=None, return_h=False):
        # 维度统一与掩码
        B,L,dim = is_seq(obs)

        squeeze_back = (dim==3)
         # 变长：靠掩码          # [B, L, -1]
        obs,mask,time_mask = pack_radar_batch(obs, max_lenth=self.max_lenth, max_radar=32, state_dim=self.state_dim)   # [B,L,N,D]
        lengths = time_mask.sum(1).cpu()           # [B]  真实步数
        mask = mask.to(self.device)
        base  = obs[...,:self.state_dim].to(self.device)                # [B*L, S]
        radar = obs[..., self.state_dim:].view(B, self.max_lenth, self.num_radars, self.radar_token_dim).to(self.device)
        # 回合开头 -1 填充帧整帧归零：真实帧状态不可能全 ≤-0.999（sin/cos
        # 同角至多一个 -1）；雷达归零→槽位 mask 自动屏蔽，状态归零→GRU 空转
        pad_frame = (base <= -0.999).all(dim=-1)                    # [B,L] True=填充帧
        keep = (~pad_frame).to(radar.dtype)
        # 广播维度显式：radar 4 维用 [B,L,1,1]、base 3 维用 [B,L,1]
        # （B≠32 时 [B,L,1] 会把 batch 维错配到槽位维）
        radar = radar * keep.unsqueeze(-1).unsqueeze(-1)             # [B,L,1,1] → N,D
        base  = base  * keep.unsqueeze(-1)                           # [B,L,1]  → S
        # 零填充槽位 → 真实 mask：补零雷达被当真 token 会稀释注意力
        mask = (radar.abs().sum(dim=-1) > 0)       # [B,L,N] True=有真实信号
        if self.use_att:
            radar_feat = self.cross_attn(radar, base, mask=mask)      # [B,L, H]
        else:
            # 消融：均值池化替代注意力（掩码感知；全槽位掩码下等价于普通均值）
            if mask is not None:
                m = mask.unsqueeze(-1).to(radar.dtype)                       # [B,L,N,1]
                pooled = (radar * m).sum(2) / m.sum(2).clamp(min=1.0)        # [B,L,D]
            else:
                pooled = radar.mean(2)
            radar_feat = self.radar_pool(pooled)                             # [B,L,H]
        x = torch.cat([radar_feat, base], -1)          # [B,L, H+S]]
        x = self.fusion(x)                             # [B,L, H]
        # GRU 前向（消融 --no-gru：逐帧直通）
        if self.use_gru:
            out, h_n = self.memory(x, h,lengths=lengths, done=done, return_h=True)  # out:[B,L,H]  h_n:[1,B,H]
        else:
            out, h_n = x, None

        # 策略头（GRU 记忆 + 末帧 reactive 直连）
        head_in = torch.cat([out, base], -1)              # [B,L, H+S]
        mu      = torch.tanh(self.mu(head_in))            # [B,L,1]
        log_std = torch.clamp(self.log_std(head_in), -20, 2)
        std     = log_std.exp()

        if squeeze_back:            # 单步调用去掉 L=1
            mu, std = mu.squeeze(1), std.squeeze(1)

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
                 state_dim=10, radar_token_dim=4, num_radars=32,max_lenth=32, use_global=False,
                 use_att=True, use_gru=True):
        super().__init__()
        self.state_dim      = state_dim
        self.radar_token_dim= radar_token_dim
        self.num_radars     = num_radars
        self.action_dim     = action_dim
        self.hidden_dim     = hidden_dim
        self.device         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.max_lenth = max_lenth
        # 1. 雷达编码：交叉注意力（默认）或 均值池化（消融 --no-att）
        self.use_att = use_att
        if use_att:
            self.cross_attn = CrossAttnEncoder(radar_token_dim, state_dim, token_dim=hidden_dim).to(self.device)
        else:
            self.radar_pool = nn.Sequential(
                nn.Linear(radar_token_dim, hidden_dim), nn.ReLU(),
            ).to(self.device)
        self.state_encoder = state_encoder

        # 2. 融合：雷达特征 + 状态（动作不进序列，只在决策帧注入）
        fusion_dim = hidden_dim + state_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
        ).to(self.device)

        # 3. GRU 记忆（消融 --no-gru 时退化为逐帧无记忆）
        self.use_gru = use_gru
        if use_gru:
            self.memory = GRUMemory(hidden_dim, 128).to(self.device)
            mem_dim = 128
        else:
            self.memory = None
            mem_dim = hidden_dim

        # 4. Q 值输出：双线性交互头 q = W1·f + W2·(f·a) + W3·a。
        #    f = [GRU末帧 ⊕ 末帧状态直连]。交互项 f·a 使 ∂Q/∂a = W2·f 依赖状态——
        #    否则 ∂Q/∂a 退化为全局标量，actor 梯度一致推饱和 → 策略塌缩成恒定转圈
        f_dim = mem_dim + state_dim
        self.q_head = nn.Linear(f_dim + action_dim + f_dim, 1).to(self.device)
        # 残差式零初始化（与 Actor 对称）：GRU 通路权重置零 → 初始 Q = 纯
        # reactive+动作 估值，记忆贡献由梯度从零按需生长。
        # 布局 [f | a | f·a]：f 块与 f·a 块的 GRU 列都要置零
        if use_gru:
            nn.init.zeros_(self.q_head.weight[:, :mem_dim])
            nn.init.zeros_(self.q_head.weight[:, f_dim + action_dim: f_dim + action_dim + mem_dim])

    # -------------------- 前向：单步 / 序列 双模式 --------------------
    def forward(self, obs, action, h=None, lengths=None, done=None, return_h=False):
        """
        obs   : [B, F] or [B, L, F]
        action: [B, 1] or [B, L, 1]
        h     : None 或外部隐状态（在线滚动用）
        done  : [B, L] 训练时传入，用于逐帧清零
        return_h: 是否把最后一帧/最后一步隐状态返回（在线用）
        """
        # --- 维度统一 ---
        B,L,dim = is_seq(obs)

        squeeze_back = (dim==3)

        obs,mask,time_mask = pack_radar_batch(obs, max_lenth=self.max_lenth, max_radar=32, state_dim=self.state_dim)   # [B,L,N,D]
        lengths = time_mask.sum(1).cpu()           # [B]  真实步数
        mask = mask.to(self.device)
        base  = obs[...,:self.state_dim].to(self.device)                # [B*L, S]
        radar = obs[..., self.state_dim:].view(B, self.max_lenth, self.num_radars, self.radar_token_dim).to(self.device)
        # -1 填充帧整帧归零（同 Actor；critic 早期序列同样含 -1 前缀）
        pad_frame = (base <= -0.999).all(dim=-1)                    # [B,L] True=填充帧
        keep = (~pad_frame).to(radar.dtype)
        # 广播维度显式化（同 Actor：B≠32 时 [B,L,1] 对 4 维 radar 会错配）
        radar = radar * keep.unsqueeze(-1).unsqueeze(-1)             # [B,L,1,1]
        base  = base  * keep.unsqueeze(-1)                           # [B,L,1]
        # 零填充槽位 → 真实 mask（同 Actor）
        mask = (radar.abs().sum(dim=-1) > 0)       # [B,L,N]
        if self.use_att:
            radar_feat = self.cross_attn(radar, base, mask=mask)      # [B,L, H]
        else:
            # 消融：均值池化替代注意力
            if mask is not None:
                m = mask.unsqueeze(-1).to(radar.dtype)
                pooled = (radar * m).sum(2) / m.sum(2).clamp(min=1.0)        # [B,L,D]
            else:
                pooled = radar.mean(2)
            radar_feat = self.radar_pool(pooled)                             # [B,L,H]
        # 一次前向（动作不进序列，只在决策帧注入）
        x = torch.cat([radar_feat, base], -1)                        # [B,L, H+S]
        x = self.fusion(x)                                           # [B,L, H]

        # --- 时序记忆（带 done 重置；消融 --no-gru：逐帧直通）---
        if self.use_gru:
            out, h_n = self.memory(x, h,lengths=lengths, done=done, return_h=True)  # out:[B,L,H]  h_n:[1,B,H]
        else:
            out, h_n = x, None
        # Q 值：双线性交互头 q = W1·f + W2·(f·a) + W3·a
        # 交互项 f·a 使 ∂Q/∂a = W2·f 依赖状态（标量梯度会把 actor 推饱和塌缩）
        a_flat = action.reshape(action.size(0), -1)                  # [B, A]
        f = torch.cat([out[:, -1, :], base[:, -1, :]], -1)          # [B, F]
        q_in = torch.cat([f, a_flat, f * a_flat], -1)               # [B, F+A+F]
        q = self.q_head(q_in)                                        # [B, 1]

        return (q, h_n) if return_h else q


class TD3:
    """
    TD3 implementation (deterministic policy gradient):
    - Deterministic Actor (use `Actor`'s mu output)
    - Twin Q critics (`QNet`) with target networks
    - Target policy smoothing + delayed policy updates
    - Soft updates for both actor and critic targets
    """
    def __init__(self, config, env):
        self.device = config.device
        obs_dim = env.observation_space.shape[0]
        self.action_dim = 1                         # 连续 1-D
        hidden_dim = config.sac_params['hidden_dim']
        # 环境动作最大值（物理尺度），用于 scale <-> unscale
        self.max_action = float(env.action_space.high[0]) if hasattr(env, 'action_space') else 35.0
        state_encoder = StateNormalizer()
        self.lenth = config.train_params['WINDOW_LEN']
        # 结构消融开关（--no-att / --no-gru，默认全开）
        _use_att = getattr(config, 'use_att', True)
        _use_gru = getattr(config, 'use_gru', True)
        # Actor and target
        # max_lenth 显式传 WINDOW_LEN：两者不一致时 forward 的 view(B, max_lenth, ...) 与实际 L 错配
        self.actor = Actor(obs_dim,state_encoder, action_dim=1, hidden_dim=hidden_dim,
                           state_dim=13, radar_token_dim=4, num_radars=32,
                           max_lenth=self.lenth,
                           use_att=_use_att, use_gru=_use_gru).to(self.device)
        self.actor_target = deepcopy(self.actor)

        # Critic (twin Q) and targets
        self.q1 = QNet(obs_dim,state_encoder, action_dim=1, hidden_dim=hidden_dim,
                      state_dim=13, radar_token_dim=4, num_radars=32,
                      max_lenth=self.lenth,
                      use_att=_use_att, use_gru=_use_gru).to(self.device)
        self.q2 = QNet(obs_dim,state_encoder, action_dim=1, hidden_dim=hidden_dim,
                      state_dim=13, radar_token_dim=4, num_radars=32,
                      max_lenth=self.lenth,
                      use_att=_use_att, use_gru=_use_gru).to(self.device)
        self.q1_target = deepcopy(self.q1)
        self.q2_target = deepcopy(self.q2)
        self.policy_noise = config.sac_params['policy_noise']
        self.noise_clip = config.sac_params['noise_clip']
        self.bc_lambda = float(config.sac_params.get('bc_lambda', 0.5))       # BC 起始权重
        self.bc_lambda_min = float(config.sac_params.get('bc_lambda_min', 0.1))  # 退火下限
        # 课程感知退火：课程期（stage<终档）λ 冻结在初始值——每档入场都是新难度；
        # 终档入场时 trainer 调 set_bc_curriculum 重置锚点后慢慢退火
        self.bc_anneal_steps = float(config.sac_params.get('bc_anneal_steps', 12000))
        self.bc_freeze = True
        self.bc_anneal_anchor = float(config.sac_params.get('actor_delay_steps', 5000))
        # Freeze targets
        for p in list(self.actor_target.parameters()) + list(self.q1_target.parameters()) + list(self.q2_target.parameters()):
            p.requires_grad = False
        min_a_lr = config.sac_params.get('min_a_lr', 1e-5)
        min_c_lr = config.sac_params.get('min_c_lr', 1e-4)
        # 课程学习下 lr 恒定：课程难度随训练递增，cosine 退火与之相悖；
        # 稳定性代价由 twin-Q/延迟更新/目标平滑承担
        def a_lr_lambda(step):
            return 1.0
        def c_lr_lambda(step):
            return 1.0
        # Optimizers
        a_lr = config.sac_params['a_learning_rate']
        c_lr = config.sac_params['c_learning_rate']
        self.decay_steps = config.sac_params.get('epsilon_decay_steps', 50000)
        self.noise_steps = config.sac_params.get('start_steps', 20000)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=a_lr)
        self.q1_optimizer = torch.optim.Adam(self.q1.parameters(), lr=c_lr)
        self.q2_optimizer = torch.optim.Adam(self.q2.parameters(), lr=c_lr)
        self.q1_scheduler = torch.optim.lr_scheduler.LambdaLR(self.q1_optimizer, lr_lambda=c_lr_lambda)
        self.q2_scheduler = torch.optim.lr_scheduler.LambdaLR(self.q2_optimizer, lr_lambda=c_lr_lambda)
        self.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(self.actor_optimizer, lr_lambda=a_lr_lambda)
        self.ou_noise = OUNoise(dim=1, theta=0.15, sigma=0.2)
        # Replay & hyperparams
        self.memory = PrioritizedLatestReplayBuffer(capacity=config.sac_params['buffer_size'],latest=config.latest_lenth,seed=config.seed, device=self.device)
        # PER β 退火参数（Schaul et al. 2016）：0.4 → 1.0，随更新次数推进
        self.per_beta0 = config.sac_params.get('per_beta_initial', 0.4)
        self.per_beta_steps = config.sac_params.get('per_beta_steps', 60000)
        self.gamma = config.sac_params['gamma']
        self.tau = config.sac_params['tau']
        self.batch_size = config.sac_params['batch_size']
        self.policy_delay = config.sac_params['policy_delay']
        # actor 延迟启动（与 SAC 同款保护）：critic 先在探索数据上学 5000 次，
        # 避免 actor 追逐未成形 critic 的梯度（策略塌缩的另一半保险）
        self.actor_delay_steps = config.sac_params.get('actor_delay_steps', 5000)
        self.total_steps = 0
        self._h_actor  = None
        self._h_critic = None
        # AMP 关闭：小模型发射瓶颈下 autocast 逐算子 dtype 转换开销大于 kernel 加速
        self.use_amp = False
        try:
            self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

    def reset_hidden(self):
        self._h_actor  = None
        self._h_critic = None
        self._cache_age = 0

    def set_bc_curriculum(self, final_stage):
        """课程晋级时由 trainer 调用：课程期（stage<终档）冻结 λ；进入终档解冻并重置退火锚点。"""
        if final_stage:
            self.bc_freeze = False
            self.bc_anneal_anchor = float(self.total_steps)
        else:
            self.bc_freeze = True


    # -------------------- 序列训练入口 --------------------
    def update_parameters_sequence(self, batch):
        """
        batch 必须来自 PrioritizedLatestReplayBuffer.sample_sequence()
        所有字段形状 [B, L, *]
        """
        if batch is None:
            return None
        obs   = batch['seq_obs']     # [B, L, 48]
        act   = batch['seq_act'].unsqueeze(-1).to(self.device)      # [B, L, 1]
        rew   = batch['seq_rew'].unsqueeze(-1).to(self.device)      # [B, L, 1]
        nxt   = batch['seq_next']     # [B, L, 48]
        done  = batch['seq_done'].unsqueeze(-1).to(self.device)     # [B, L]
        # PER IS 权重（Schaul et al. 2016）：[B] → [B,1] 对齐 q_pred
        is_w = batch.get('is_weight', None)
        if is_w is not None:
            is_w = is_w.to(self.device).view(-1, 1)

        B,L,dim = is_seq(obs)
        policy_noise = self.policy_noise   # TD3 标准：目标平滑噪声固定，不随探索退火

        # 1. TD target（no_grad + AMP 前向加速）
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=getattr(self, 'use_amp', False)):
            h_a_tgt = None
            a_next,_, h_a_tgt = self.actor_target(nxt, h=h_a_tgt, lengths=None, return_h=True, done=None)
            a_next = a_next[:, -1, :]  # [B, 1]
            noise = torch.randn_like(a_next) * policy_noise
            noise = torch.clamp(noise, -self.noise_clip, self.noise_clip)
            a_next = torch.clamp(a_next + noise, -1., 1.)
            h_c_tgt = None
            q1_next,_ = self.q1_target(nxt, a_next, h=h_c_tgt, lengths=None, return_h=True, done=None)
            q2_next,_ = self.q2_target(nxt, a_next, h=h_c_tgt, lengths=None, return_h=True, done=None)
            q_next  = torch.min(q1_next, q2_next)
            d = done.float()             # [B, 1]
            target  = rew + (1 - d) * self.gamma * q_next # [B, L]
            # TD 目标夹紧：奖励量级下 |Q|≤~3k，不夹则 PER 采样+自举构成发散正反馈
            target  = torch.clamp(target, -8000.0, 8000.0)

        # 2. Critic loss（AMP：前向 fp16 加速，超参不变）
        h_c = None
        with torch.amp.autocast('cuda', enabled=getattr(self, 'use_amp', False)):
            q1_pred = self.q1(obs, act, h=h_c, lengths=None, done=None)
            q2_pred = self.q2(obs, act, h=h_c, lengths=None, done=None)
            if is_w is not None:
                # Huber/smooth-L1：重尾奖励下 MSE 平方梯度与 PER 采样构成
                # 发散正反馈；|e|>1 线性截断，|e|<1 保持平方灵敏度
                q1_loss = (is_w * F.smooth_l1_loss(q1_pred, target, reduction='none')).mean()
                q2_loss = (is_w * F.smooth_l1_loss(q2_pred, target, reduction='none')).mean()
            else:
                q1_loss = F.smooth_l1_loss(q1_pred, target)
                q2_loss = F.smooth_l1_loss(q2_pred, target)
        td_error = (torch.min(q1_pred, q2_pred) - target).abs()
        # 优先级消毒：inf/NaN 的 td_error 夹回有限域，防 sum-tree 采样中毒
        priority = np.clip(np.nan_to_num(td_error.detach().cpu().numpy(),
                                         nan=1.0, posinf=1e3, neginf=1.0), 0.0, 1e3)
        self.memory.update_priorities(batch['indices'], priority)

        critic_loss = q1_loss + q2_loss
        # 非有限损失守门：inf/NaN 走 backward 会永久污染权重，清梯度跳过本步
        if not torch.isfinite(critic_loss):
            self.q1_optimizer.zero_grad()
            self.q2_optimizer.zero_grad()
            return {'q_loss': float(critic_loss), 'skipped': True}
        self.q1_optimizer.zero_grad()
        self.q2_optimizer.zero_grad()
        # 梯度裁剪：发散 runaway 时熔断；AMP 下需先 unscale 再裁剪
        if getattr(self, 'use_amp', False):
            self.scaler.scale(critic_loss).backward()
            self.scaler.unscale_(self.q1_optimizer)
            self.scaler.unscale_(self.q2_optimizer)
            torch.nn.utils.clip_grad_norm_(self.q1.parameters(), 10.0)
            torch.nn.utils.clip_grad_norm_(self.q2.parameters(), 10.0)
            self.scaler.step(self.q1_optimizer)
            self.scaler.step(self.q2_optimizer)
        else:
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q1.parameters(), 10.0)
            torch.nn.utils.clip_grad_norm_(self.q2.parameters(), 10.0)
            self.q1_optimizer.step()
            self.q2_optimizer.step()

        # 3. Actor delay update（AMP；含延迟启动保护）
        actor_loss = 0.0
        actor_updated = False
        bc_log = None          # BC 分量单独记录
        lam_now = None
        if self.total_steps % self.policy_delay == 0 and \
           self.total_steps > self.actor_delay_steps:
            # λ 退火（课程感知）：课程期冻结在初始值；终档内从锚点退火
            if self.bc_lambda > 0:
                if self.bc_freeze:
                    lam_now = self.bc_lambda
                else:
                    lam_now = max(self.bc_lambda_min,
                                  self.bc_lambda * (1.0 - (self.total_steps - self.bc_anneal_anchor)
                                                    / self.bc_anneal_steps))
            else:
                lam_now = 0.0
            h_a = None
            with torch.amp.autocast('cuda', enabled=getattr(self, 'use_amp', False)):
                a_curr, _,_ = self.actor(obs, h=h_a, lengths=None, return_h=True,done=None)
                a_curr = a_curr[:, -1, :]
                q_val,_ = self.q1(obs, a_curr, h=None, lengths=None, return_h=True,done=None)
                actor_loss = -q_val.mean()
                # BC 辅助损失（DQfD 式）：演示帧上策略输出对齐演示动作；
                # λ 小，只固化宏观选口行为，微姿态由机头对准奖励教
                demo_mask = batch.get('demo_mask', None)
                if lam_now > 0 and demo_mask is not None and bool(demo_mask.any()):
                    m = demo_mask.to(self.device).float()
                    a_demo = batch['seq_act'].to(self.device).view(-1, 1)   # [B]→[B,1]
                    bc = (a_curr - a_demo).pow(2).squeeze(-1)
                    bc_item = (bc * m).sum() / m.sum().clamp(min=1.0)
                    actor_loss = actor_loss + lam_now * bc_item
                    bc_log = float(bc_item.detach())

            self.actor_optimizer.zero_grad()
            if getattr(self, 'use_amp', False):
                self.scaler.scale(actor_loss).backward()
                self.scaler.unscale_(self.actor_optimizer)
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
                self.scaler.step(self.actor_optimizer)
            else:
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
                self.actor_optimizer.step()
            actor_loss=actor_loss.item()
            actor_updated = True

            # soft-update target
            self._soft_update(self.actor_target, self.actor)
            self._soft_update(self.q1_target, self.q1)
            self._soft_update(self.q2_target, self.q2)

        if getattr(self, 'use_amp', False):
            self.scaler.update()

        # 4. scheduler 只对实际 step 过的 optimizer 调用，否则吃掉首值并触发警告
        self.q1_scheduler.step()
        self.q2_scheduler.step()
        if actor_updated:
            self.actor_scheduler.step()
        self.total_steps += 1

        # 5. PER β 退火：0.4 → 1.0（作用于后续采样的 IS 权重）
        if hasattr(self.memory, 'beta'):
            self.memory.beta = min(getattr(self, "_beta_max", 0.6), self.per_beta0 +
                                   (1.0 - self.per_beta0) * self.total_steps /
                                   max(1, self.per_beta_steps))

        out = {'q_loss': (q1_loss + q2_loss).item() / 2}
        if actor_updated:   # 只在真实 actor 更新时记录，避免占位 0 稀释 pi_loss 读数
            out['pi_loss'] = actor_loss
            if bc_log is not None:          # BC 分量与当前 λ 单独入 TB
                out['bc_loss'] = bc_log
                out['bc_lambda'] = float(lam_now)
        return out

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

    # -------------------- 在线单步推理（状态滚动）--------------------
    def select_action(self, state, noise_scale=0.0, use_cache=False):
        """
        每步处理完整窗口、从 h=0 起算——与训练逐位一致。
        use_cache 参数仅为接口兼容。
        """
        with torch.no_grad():
            mu, _, _ = self.actor(state, h=None, return_h=True)
            mu = mu[:, -1, :].squeeze(0)
            mu_np = mu.cpu().numpy()
            noise_scale = self.current_noise_scale(noise_scale)
            if noise_scale > 0:
                # 与 DDPG 一致的高斯探索（公平比较：同骨干同探索，只差更新规则）
                mu_np += np.random.normal(0.0, noise_scale, size=mu_np.shape)
            mu_np = np.clip(mu_np, -1.0, 1.0)
            return mu_np, None

    # -------------------- 其余公用函数 --------------------
    def _soft_update(self, target, source):
        tparams = list(target.parameters())
        sparams = list(source.parameters())
        with torch.no_grad():
            torch._foreach_mul_(tparams, 1.0 - self.tau)
            torch._foreach_add_(tparams, sparams, alpha=self.tau)

    def eval(self):
        self.actor.eval(); self.q1.eval(); self.q2.eval()

    def train(self, mode=True):
        self.actor.train(mode); self.q1.train(mode); self.q2.train(mode)


    def current_noise_scale(self, noise_scale):
        """固定探索噪声 σ=0.1，全程不退火（TD3 原版口径）；评估路径恒 0。"""
        if noise_scale <= 0:
            return 0.0
        return 0.1


class OUNoise:
    def __init__(self, dim, mu=0., theta=0.15, sigma=0.2):
        self.dim   = dim
        self.mu    = np.ones(dim) * mu
        self.theta = theta
        self.sigma = sigma
        self.x     = np.zeros(dim)

    def reset(self):
        self.x = np.zeros(self.dim)

    def sample(self):
        dx = self.theta * (self.mu - self.x) + self.sigma * np.random.randn(self.dim)
        self.x += dx
        return self.x