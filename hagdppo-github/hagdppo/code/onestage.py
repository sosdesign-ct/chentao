import torch
import random
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch, HeteroData
import numpy as np
from collections import defaultdict
import math
import time

 
class GCCEncoder(nn.Module):
    def __init__(self,
                 uav_dim=16,
                 task_dim=20,
                 hidden_dim=256,
                 num_layers=3,        # 移除了 num_heads，因为 GCC 不需要多头注意力
                 pos_dim=16):
        super().__init__()
        self.pos_dim    = pos_dim
        self.hidden_dim = hidden_dim

        # ── UAV 特征投影（结构保持完全相同）──────────────
        uav_attr_dim = uav_dim - 2          # 去掉 x,y 坐标，单独做 pos embed
        self.uav_attr_mlp = nn.Sequential(
            nn.Linear(uav_attr_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim)
        )
        self.uav_pos_proj = nn.Sequential(
            nn.Linear(pos_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

        # ── Task 特征投影（结构保持完全相同）─────────────
        task_attr_dim = task_dim - 2
        self.task_attr_mlp = nn.Sequential(
            nn.Linear(task_attr_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim)
        )
        self.task_pos_proj = nn.Sequential(
            nn.Linear(pos_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # ── 节点类型嵌入（UAV=0, Task=1）─────────────────────
        # 同构图中需要告诉 当前节点是 UAV 还是 Task
        self.type_embed = nn.Embedding(2, hidden_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    heads=4,
                    concat=False,
                    edge_dim=8,
                    add_self_loops=False
                ))
            self.norms.append(nn.LayerNorm(hidden_dim))

    # ── 2D sin-cos 位置编码（保持完全相同）────────────
    def _get_2d_sincos_pos_embed(self, embed_dim, pos_x, pos_y, device):
        assert embed_dim % 4 == 0
        omega   = torch.arange(embed_dim // 4, dtype=torch.float32, device=device)
        omega   = 1.0 / (10000.0 ** (omega / (embed_dim // 4)))
        out_x   = pos_x.unsqueeze(-1) * omega.unsqueeze(0)
        emb_x   = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1)
        out_y   = pos_y.unsqueeze(-1) * omega.unsqueeze(0)
        emb_y   = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1)
        return torch.cat([emb_x, emb_y], dim=-1)

    def forward(self, data):
        # device 直接从输入张量取，避免权重推断歧义
        uav_x  = data['uav'].x.to(self.device)
        task_x = data['task'].x.to(self.device)
        device = uav_x.device
        Nu, Nt = uav_x.size(0), task_x.size(0)

        # ── 1. 特征嵌入（保持完全相同）───────────────
        uav_pos_emb  = self._get_2d_sincos_pos_embed(self.pos_dim, uav_x[:,0], uav_x[:,1], device)
        task_pos_emb = self._get_2d_sincos_pos_embed(self.pos_dim, task_x[:,0], task_x[:,1], device)
        uav_h  = self.uav_attr_mlp(uav_x[:,2:])   + self.uav_pos_proj(uav_pos_emb)
        task_h = self.task_attr_mlp(task_x[:,2:]) + self.task_pos_proj(task_pos_emb)

        # ── 2. 节点类型嵌入（保持完全相同）
        uav_h  = uav_h  + self.type_embed.weight[0].unsqueeze(0)
        task_h = task_h + self.type_embed.weight[1].unsqueeze(0)

        # ── 3. 合并为同构图节点特征 [Nu+Nt, H] ──────────────
        x = torch.cat([uav_h, task_h], dim=0)

        # ── 4. 边索引重映射（保持完全相同）
        u2t_edge = data[('uav', 'to_task', 'task')].edge_index
        t2u_edge = data[('task', 'to_uav',  'uav')].edge_index
        u2t_edge_attr = data[('uav', 'to_task', 'task')].edge_attr  # 需要在构图时存进去
        t2u_edge_attr = data[('task', 'to_uav', 'uav')].edge_attr
        # uav→task：Task dst += Nu
        if u2t_edge.numel() > 0:
            u2t_global = torch.stack([u2t_edge[0], u2t_edge[1] + Nu], dim=0)
        else:
            u2t_global = u2t_edge.new_empty((2, 0))

        # task→uav：Task src += Nu
        if t2u_edge.numel() > 0:
            t2u_global = torch.stack([t2u_edge[0] + Nu, t2u_edge[1]], dim=0)
        else:
            t2u_global = t2u_edge.new_empty((2, 0))

        edge_index = torch.cat([u2t_global, t2u_global], dim=1)
        edge_attr = torch.cat([u2t_edge_attr, t2u_edge_attr], dim=0)  # (n_edges, 3)
        # ── 5. GCC 消息传递（残差 + LayerNorm）──────────────
        for conv, norm in zip(self.convs, self.norms):
            x = norm(x + conv(x, edge_index, edge_attr=edge_attr))

        # ── 6. 拆回 UAV / Task 嵌入（接口完全一致）──
        return x[:Nu], x[Nu:]
    
    
class AutoregressiveActor(nn.Module):
    def __init__(self, dim, max_resource_levels=11, use_resource_head=True):
        super().__init__()
        self.max_resource_levels = max_resource_levels
        self.use_resource_head = use_resource_head
        self.pair_scorer = nn.Sequential(
            nn.Linear(dim * 6, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, 1)
        )
        self.task_scorer = nn.Sequential(
            nn.Linear(dim * 6, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, 1)
        )
        # 注：task 分支 logits 实际复用 pair_scorer 的对应行（见 forward_batch / forward_single），
        # task_scorer 不参与前向，仅为兼容旧 checkpoint 的 state_dict/optimizer 参数组而保留
        # use_resource_head=False（架构级消融 w/o Res）：不创建学习的资源头，
        # 资源量在执行时由启发式 min(μ_{u,t}, Δ_{i,t}) 给出（取资源掩码允许的最大档位）
        if use_resource_head:
            self.resource_scorer = nn.Sequential(
                nn.Linear(dim * 6, dim * 2),
                nn.LayerNorm(dim * 2),
                nn.ReLU(),
                nn.Linear(dim * 2, dim),
                nn.LayerNorm(dim),
                nn.ReLU(),
                nn.Linear(dim, self.max_resource_levels)
            )

    # ------------------------------------------------------------------ #
    #  单样本推理（act 调用，保持不变）                                      #
    # ------------------------------------------------------------------ #
    def forward_single(self, u_emb, t_emb, global_context, valid_mask,
                       resource_mask, action=None, deterministic=False):
        """原始单样本逻辑，act() 专用，不做任何修改"""
        Nu, Nt = u_emb.size(0), t_emb.size(0)
        device = u_emb.device

        # Step1: UAV, with each UAV scored through its legal UAV-task pairs.
        u_pair = u_emb[:, None, :].expand(Nu, Nt, -1)
        t_pair = t_emb[None, :, :].expand(Nu, Nt, -1)
        ctx_pair = global_context.view(1, 1, -1).expand(Nu, Nt, -1)
        pair_logits = self.pair_scorer(torch.cat([u_pair, t_pair, ctx_pair], dim=-1)).squeeze(-1)
        pair_logits = pair_logits.masked_fill(~valid_mask, -1e9)
        u_logits = torch.logsumexp(pair_logits, dim=1)
        u_logits = u_logits.masked_fill(~valid_mask.any(dim=1), -1e9)
        u_dist   = Categorical(logits=u_logits)
        if action is not None:
            u_action = torch.tensor(action[0], device=device)
        else:
            u_action = u_logits.argmax() if deterministic else u_dist.sample()

        # Step2: Task
        selected_u_emb = u_emb[u_action]
        t_logits = pair_logits[u_action]
        t_logits = t_logits.masked_fill(~valid_mask[u_action], -1e9)
        t_dist   = Categorical(logits=t_logits)
        if action is not None:
            t_action = torch.tensor(action[1], device=device)
        else:
            t_action = t_logits.argmax() if deterministic else t_dist.sample()

        # Step3: Resource（学习的资源头，或架构级消融的启发式规则）
        selected_t_emb = t_emb[t_action]
        specific_r_mask = resource_mask[u_action, t_action]
        if self.use_resource_head:
            resource_query = torch.cat([
                selected_u_emb, selected_t_emb, global_context
            ], dim=-1)
            r_logits = self.resource_scorer(resource_query)
            r_logits = r_logits.masked_fill(~specific_r_mask, -1e9)
            r_dist   = Categorical(logits=r_logits)
            if action is not None:
                r_action = torch.tensor(action[2], device=device)
            else:
                r_action = r_logits.argmax() if deterministic else r_dist.sample()
            is_real_decision = specific_r_mask.sum() > 1
            if is_real_decision:
                r_logp = r_dist.log_prob(r_action)
                r_ent  = r_dist.entropy()
            else:
                r_logp = torch.tensor(0.0, device=device)
                r_ent  = torch.tensor(0.0, device=device)
        else:
            # w/o Res 消融：资源量 = 掩码最大合法档位 = min(μ_{u,t}, Δ_{i,t})
            # 注意：delivery 任务掩码中档位 0 不合法（sum=max 而非 max+1），
            # 所以 r = sum - mask[0]（非delivery: sum=1,mask[0]=1→r=0; delivery: sum=max,mask[0]=0→r=max）
            r_action = torch.tensor(
                int(specific_r_mask.sum().item()) - int(specific_r_mask[0].item()),
                device=device)
            r_logp = torch.tensor(0.0, device=device)
            r_ent  = torch.tensor(0.0, device=device)

        logp_ut = u_dist.log_prob(u_action) + t_dist.log_prob(t_action)

        u_ent = u_dist.entropy()
        t_ent = t_dist.entropy()

        if action is None:
            return (u_action.item(), t_action.item(), r_action.item(),
                    logp_ut, r_logp, u_ent + t_ent + r_ent)
        else:
            return u_action, t_action, r_action, logp_ut, r_logp, u_ent, t_ent, r_ent

    # ------------------------------------------------------------------ #
    #  Batch 推理（act_batch / evaluate_actions_batch 调用）               #
    # ------------------------------------------------------------------ #
    def forward_batch(self, u_padded, t_padded, global_context_batch,
                      p_mask_batch, r_mask_batch,
                      u_lens, t_lens,
                      action=None, deterministic=False):
        """
        u_padded:             [B, max_u, D]
        t_padded:             [B, max_t, D]
        global_context_batch: [B, D*4]
        p_mask_batch:         [B, max_u, max_t]  True=屏蔽（含pad区域）
        r_mask_batch:         [B, max_resource_levels]
        u_lens / t_lens:      list[int]，各样本真实长度（entropy屏蔽pad用）
        action:               None | list of (u_idx, t_idx, r_idx)
        """
        B, max_u, D = u_padded.shape
        max_t = t_padded.shape[1]
        device = u_padded.device

        # ══════════════════════════════════════════════════════════════
        # Step 1: UAV 评分  [B, max_u]
        # ══════════════════════════════════════════════════════════════
        # global_context_batch: [B, D*4] → expand → [B, max_u, D*4]
        u_pair = u_padded.unsqueeze(2).expand(-1, -1, max_t, -1)
        t_pair = t_padded.unsqueeze(1).expand(-1, max_u, -1, -1)
        ctx_pair = global_context_batch.view(B, 1, 1, -1).expand(-1, max_u, max_t, -1)
        # print(f"u_pair shape: {u_pair.shape}")
        # print(f"t_pair shape: {t_pair.shape}")
        # print(f"ctx_pair shape: {ctx_pair.shape}")
        # inp = torch.cat([u_pair, t_pair, ctx_pair], dim=-1)
        # print(f"input shape: {inp.shape}")

        pair_logits = self.pair_scorer(
            torch.cat([u_pair, t_pair, ctx_pair], dim=-1)
        ).squeeze(-1)
        pair_logits = pair_logits.masked_fill(~p_mask_batch, -1e9)
        u_logits = torch.logsumexp(pair_logits, dim=2)

        # pad 位 & 该 UAV 无任何合法 task → 屏蔽
        # p_mask_batch: True=屏蔽；any(dim=2) True=该UAV所有task都屏蔽
        u_invalid = (~p_mask_batch).all(dim=2)  # [B, max_u]                            # [B, max_u]
        u_logits  = u_logits.masked_fill(u_invalid, -1e9)
        u_dist    = Categorical(logits=u_logits)

        if action is not None:
            u_action = torch.tensor([a[0] for a in action], device=device)  # [B]
        else:
            u_action = u_logits.argmax(dim=1) if deterministic else u_dist.sample()  # [B]

        # ══════════════════════════════════════════════════════════════
        # Step 2: Task 评分  [B, max_t]
        # ══════════════════════════════════════════════════════════════
        # 取选中 UAV 的 embedding: [B, D]
        u_idx_exp      = u_action.view(B, 1, 1).expand(-1, 1, D)
        selected_u_emb = u_padded.gather(1, u_idx_exp).squeeze(1)     # [B, D]

        # 取该 UAV 对应的 task mask 行: p_mask_batch[b, u_action[b], :]
        # （task 分支 logits 直接复用 pair_logits 的对应行，无需再过 task_scorer）
        u_idx_t = u_action.view(B, 1, 1).expand(-1, 1, max_t)
        t_mask  = p_mask_batch.gather(1, u_idx_t).squeeze(1)          # [B, max_t]
        t_logits = pair_logits.gather(1, u_idx_t).squeeze(1)          # [B, max_t]
        t_logits = t_logits.masked_fill(~t_mask, -1e9)
        t_dist   = Categorical(logits=t_logits)

        if action is not None:
            t_action = torch.tensor([a[1] for a in action], device=device)  # [B]
        else:
            t_action = t_logits.argmax(dim=1) if deterministic else t_dist.sample()

        # ══════════════════════════════════════════════════════════════
        # Step 3: Resource 评分（学习的资源头，或架构级消融的启发式规则）
        # ══════════════════════════════════════════════════════════════
        # 取选中 Task 的 embedding: [B, D]
        B_dim, _, _, max_r = r_mask_batch.shape
        t_idx_exp      = t_action.view(B, 1, 1).expand(-1, 1, D)
        selected_t_emb = t_padded.gather(1, t_idx_exp).squeeze(1)     # [B, D]

        u_idx_r = u_action.view(B, 1, 1, 1).expand(-1, 1, max_t, max_r)
        r_mask_u_selected = r_mask_batch.gather(1, u_idx_r).squeeze(1)

        # 2. 再根据 t_action 提取 -> [B, max_r]
        t_idx_r = t_action.view(B, 1, 1).expand(-1, 1, max_r)
        current_r_mask = r_mask_u_selected.gather(1, t_idx_r).squeeze(1)

        if self.use_resource_head:
            resource_query = torch.cat([
                selected_u_emb,
                selected_t_emb,
                global_context_batch
            ], dim=-1)                                                 # [B, D*6]
            r_logits = self.resource_scorer(resource_query)            # [B, max_resource_levels]
            # 使用提取出的 current_r_mask 进行屏蔽
            r_logits = r_logits.masked_fill(~current_r_mask, -1e9)
            r_dist   = Categorical(logits=r_logits)

            if action is not None:
                r_action = torch.tensor([a[2] for a in action], device=device)
            else:
                r_action = r_logits.argmax(dim=1) if deterministic else r_dist.sample()
        else:
            # w/o Res 消融：资源量 = 掩码最大合法档位
            # delivery 任务 mask[0]=False（sum=max），非 delivery mask[0]=True（sum=1）
            r_action = current_r_mask.sum(dim=1).long() - current_r_mask[:, 0].long()

        # ══════════════════════════════════════════════════════════════
        # 概率 & Entropy
        # ══════════════════════════════════════════════════════════════
        logp_ut = u_dist.log_prob(u_action) + t_dist.log_prob(t_action)  # [B]

        # entropy：pad 位已被 -inf，softmax 后概率为 0，但需显式清零 nan
        u_ent = u_dist.entropy()   # [B]  Categorical 自动忽略 -inf 位
        t_ent = t_dist.entropy()   # [B]

        if self.use_resource_head:
            r_logp  = r_dist.log_prob(r_action)                           # [B]
            r_ent   = r_dist.entropy()   # [B]
            # resource 只有 1 个合法档位时不参与训练 → 置零
            real_r_decision = current_r_mask.sum(dim=1) > 1                 # [B]
            r_logp = torch.where(real_r_decision, r_logp, torch.zeros_like(r_logp))
            r_ent  = torch.where(real_r_decision, r_ent,  torch.zeros_like(r_ent))
        else:
            r_logp = torch.zeros(B, device=device)
            r_ent  = torch.zeros(B, device=device)

        if action is None:
            # 采样模式：u/t/r_action 是 [B] tensor，调用方再拆
            entropy = u_ent + t_ent + r_ent
            return u_action, t_action, r_action, logp_ut, r_logp, entropy
        else:
            return u_action, t_action, r_action, logp_ut, r_logp, u_ent, t_ent, r_ent

    # ------------------------------------------------------------------ #
    #  统一入口（兼容旧调用）                                               #
    # ------------------------------------------------------------------ #
    def forward(self, u_emb, t_emb, global_context, valid_mask, resource_mask,
                action=None, deterministic=False, u_lens=None, t_lens=None):
        """
        有 u_lens/t_lens → batch 模式
        否则             → 单样本模式（act 调用）
        """
        if u_lens is not None:
            return self.forward_batch(
                u_emb, t_emb, global_context, valid_mask, resource_mask,
                u_lens, t_lens, action=action, deterministic=deterministic
            )
        else:
            return self.forward_single(
                u_emb, t_emb, global_context, valid_mask, resource_mask,
                action=action, deterministic=deterministic
            )
        

class GlobalCritic(nn.Module):
    """🚀 升级版 CTDE 架构: 深层多层感知机，专治非线性价值曲面"""
    def __init__(self, dim):
        super().__init__()
        
        # 输入维度: dim * 4 (假设 u_mean, u_max, t_mean, t_max 拼接，共 512)
        input_dim = dim * 4
        
        self.net = nn.Sequential(
            # 第一层：保持容量不压缩，充分交叉混合特征
            nn.Linear(input_dim, input_dim), 
            nn.LayerNorm(input_dim),
            nn.ReLU(),
            
            # 第二层：平滑降维到 256
            nn.Linear(input_dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.ReLU(),
            
            # 第三层：进一步提取高级标量特征到 128
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            
            # 输出层：输出单一的 Value
            nn.Linear(dim, 1)
        )

    def forward(self, u_pool, t_pool):
        # combined 维度: (batch_size, dim * 4)
        combined = torch.cat([u_pool, t_pool], dim=-1)
        return self.net(combined).squeeze(-1)


# ==========================================
# 2. 调度器主类 (极简版 Actor-Critic)
# ==========================================

class DispatcherActorCritic(nn.Module):
    def __init__(self, uav_dim, task_dim, hidden_dim,num_resource=11,
                 use_resource_head=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_resource = num_resource

        self.encoder = GCCEncoder(uav_dim, task_dim, hidden_dim)
        # 🚀 替换为自回归 Actor（use_resource_head=False 为架构级 w/o Res 消融）
        self.actor = AutoregressiveActor(hidden_dim,
                                         max_resource_levels=self.num_resource,
                                         use_resource_head=use_resource_head)
        self.critic = GlobalCritic(hidden_dim)

    def get_masked_global_pool(self, u_emb, t_emb, u_batch, t_batch, t_active_mask, batch_size):
        device = t_emb.device
        
        # 1. 无人机(UAV)永远都在，进行常规池化 (强制指定 size 防止丢维度)
        u_m = global_mean_pool(u_emb, u_batch, size=batch_size)
        u_mx = global_max_pool(u_emb, u_batch, size=batch_size)

        # 2. 从图中物理剔除已完成的任务节点
        active_t_emb = t_emb[t_active_mask]
        active_t_batch = t_batch[t_active_mask]

        # 3. 动态计算任务池化
        if active_t_emb.size(0) > 0:
            # size=batch_size 是灵魂！如果某一张图所有任务都打完了，PyG会自动补全0向量
            t_m = global_mean_pool(active_t_emb, active_t_batch, size=batch_size)
            t_mx = global_max_pool(active_t_emb, active_t_batch, size=batch_size)
        else:
            # 极端兜底：整个 Batch 里所有的图，任务全部打完了
            hidden_dim = t_emb.size(1)
            t_m = torch.zeros((batch_size, hidden_dim), device=device)
            t_mx = torch.zeros((batch_size, hidden_dim), device=device)

        return u_m, u_mx, t_m, t_mx
    def _build_padded_pair_mask(self, gpu_masks, u_ptr, t_ptr, batch_size, device):
        """
        将变长 pair_mask [u_i, t_i] pad 成 [B, max_u, max_t]
        保持原始语义：True = 合法/可用，False = 不合法/屏蔽
        """
        u_lens = [u_ptr[i+1] - u_ptr[i] for i in range(batch_size)]
        t_lens = [t_ptr[i+1] - t_ptr[i] for i in range(batch_size)]
        max_u  = max(u_lens)
        max_t  = max(t_lens)

        # 全部初始化为 False（屏蔽），有效区域写入原始 mask
        p_mask_batch = torch.zeros(batch_size, max_u, max_t, dtype=torch.bool, device=device)
        for i in range(batch_size):
            u_i, t_i = u_lens[i], t_lens[i]
            p_mask_batch[i, :u_i, :t_i] = gpu_masks[i]["pair"]

        return p_mask_batch, u_lens, t_lens, max_u, max_t

    def _build_padded_resource_mask(self, gpu_masks, u_ptr, t_ptr, batch_size, device, max_r):
        """
        将变长 resource_mask [u_i, t_i, max_r] pad 成 [B, max_u, max_t, max_r]
        保持原始语义：True = 合法/可用，False = 不合法/屏蔽
        """
        # 1. 获取每个样本在 UAV 和 Task 维度的真实长度
        u_lens = [u_ptr[i+1] - u_ptr[i] for i in range(batch_size)]
        t_lens = [t_ptr[i+1] - t_ptr[i] for i in range(batch_size)]
        
        max_u = max(u_lens)
        max_t = max(t_lens)
        # max_r 由外部传入的固定值决定

        # 2. 初始化全为 False 的大张量 (False 表示默认屏蔽/不合法)
        r_mask_batch = torch.zeros(batch_size, max_u, max_t, max_r, dtype=torch.bool, device=device)
        
        # 3. 循环将每个样本的真实 mask 填入对应的位置
        for i in range(batch_size):
            u_i, t_i = u_lens[i], t_lens[i]
            # 提取当前样本的真实 resource mask
            original_r_mask = gpu_masks[i]["resource"] 
            # 填入大张量的左上角有效区域（最后一维 max_r 是固定的，直接全部写入）
            r_mask_batch[i, :u_i, :t_i, :] = original_r_mask

        return r_mask_batch
    def _batch_actor_forward(self, u_emb_all, t_emb_all, u_ptr, t_ptr,
                            global_context_batch, p_mask_batch, r_mask_batch,
                            u_lens, t_lens, device,
                            actions=None, deterministic=False):
        """
        消除 actor 推理的 for 循环，统一供 act_batch / evaluate_actions_batch 调用
        
        actions=None  → 采样模式 (act_batch)
        actions=list  → 评估模式 (evaluate_actions_batch)
        """
        from torch.nn.utils.rnn import pad_sequence
        batch_size = len(u_lens)

        # ── 1. embedding pad ──────────────────────────────────────────────
        u_slices = [u_emb_all[u_ptr[i]:u_ptr[i+1]] for i in range(batch_size)]
        t_slices = [t_emb_all[t_ptr[i]:t_ptr[i+1]] for i in range(batch_size)]

        u_padded = pad_sequence(u_slices, batch_first=True)  # [B, max_u, D]
        t_padded = pad_sequence(t_slices, batch_first=True)  # [B, max_t, D]

        # ── 2. 空样本 mask（pair/resource mask 已由调用方预填充传入）──────
        valid = torch.tensor(
            [u > 0 and t > 0 for u, t in zip(u_lens, t_lens)],
            dtype=torch.bool, device=device
        )  # [B]

        # ── 3. 一次 batch forward ─────────────────────────────────────────
        results = self.actor(
            u_padded, t_padded, global_context_batch,
            p_mask_batch, r_mask_batch,
            action=actions,
            deterministic=deterministic,
            u_lens=u_lens, t_lens=t_lens,   # actor 内部用于屏蔽 pad 位
        )

        # ── 5. 空样本置零（保持梯度图完整）──────────────────────────────
        def zero_invalid(t):
            # t: [B] 标量 tensor
            return torch.where(valid, t, torch.zeros_like(t))

        if actions is None:
            # 采样模式：results = (u_idx, t_idx, r_idx, logp_ut, r_logp, entropy)
            u_idx, t_idx, r_idx, logp_ut, r_logp, entropy = results
            logp_ut = zero_invalid(logp_ut)
            r_logp  = zero_invalid(r_logp)
            entropy = zero_invalid(entropy)
            # 拆回 per-sample actions（给 buffer 存储）
            # 三个 tolist() 只触发一次 D2H 同步，替代逐样本 3 次 .item()
            action_list = list(zip(u_idx.tolist(), t_idx.tolist(), r_idx.tolist()))
            return action_list, logp_ut, r_logp, entropy
        else:
            # 评估模式：results = (_, _, _, logp_ut, r_logp, u_ent, t_ent, r_ent)
            _, _, _, logp_ut, r_logp, u_ent, t_ent, r_ent = results
            logp_ut = zero_invalid(logp_ut)
            r_logp  = zero_invalid(r_logp)
            u_ent   = zero_invalid(u_ent)
            t_ent   = zero_invalid(t_ent)
            r_ent   = zero_invalid(r_ent)
            return logp_ut, r_logp, u_ent, t_ent, r_ent
    # =====================================================================
    # 🚀 2. 单步推理层：环境交互阶段
    # =====================================================================
    def act(self, obs, masks, deterministic=False):
        device = next(self.parameters()).device
        obs = obs.to(device)
        u_emb, t_emb = self.encoder(obs)

        u_batch = torch.zeros(u_emb.size(0), dtype=torch.long, device=device)
        t_batch = torch.zeros(t_emb.size(0), dtype=torch.long, device=device)

        p_mask = torch.as_tensor(masks["pair"],     device=device).bool()
        r_mask = torch.as_tensor(masks["resource"], device=device).bool()

        t_active_mask = p_mask.any(dim=0)
        u_m, u_mx, t_m, t_mx = self.get_masked_global_pool(
            u_emb, t_emb, u_batch, t_batch, t_active_mask, batch_size=1
        )
        u_pool = torch.cat([u_m, u_mx], dim=-1).squeeze(0)
        t_pool = torch.cat([t_m, t_mx], dim=-1).squeeze(0)
        global_context = torch.cat([u_pool, t_pool], dim=-1)

        # ★ 接收拆分后的 logp_ut 和 r_logp
        u_idx, t_idx, r_idx, logp_ut, r_logp, entropy = self.actor(
            u_emb, t_emb, global_context, p_mask, r_mask,
            action=None, deterministic=deterministic
        )

        val = self.critic(u_pool, t_pool)
        # ★ 同时返回两个logp供buffer存储
        return (u_idx, t_idx, r_idx), logp_ut, r_logp, entropy, val

    # =====================================================================
    # 🚀 补充：批量推理层（多进程训练提速加速组件）
    # =====================================================================
    def act_batch(self, batch_obs, masks_list, deterministic=False):
        device = next(self.parameters()).device
        gpu_masks = [
            {
                "pair":     torch.as_tensor(m["pair"],     device=device, dtype=torch.bool),
                "resource": torch.as_tensor(m["resource"], device=device, dtype=torch.bool),
            }
            for m in masks_list
        ]

        u_emb_all, t_emb_all = self.encoder(batch_obs)
        u_ptr, t_ptr = batch_obs['uav'].ptr, batch_obs['task'].ptr
        batch_size = len(u_ptr) - 1

        # ── 全局特征（已并行，不变）────────────────────────────────────────
        t_active_mask_list = [gpu_masks[i]["pair"].any(dim=0) for i in range(batch_size)]
        batched_t_active_mask = torch.cat(t_active_mask_list)
        u_m, u_mx, t_m, t_mx = self.get_masked_global_pool(
            u_emb_all, t_emb_all,
            batch_obs['uav'].batch, batch_obs['task'].batch,
            batched_t_active_mask, batch_size
        )
        u_pool_batch = torch.cat([u_m, u_mx], dim=-1)
        t_pool_batch = torch.cat([t_m, t_mx], dim=-1)
        val_batch            = self.critic(u_pool_batch, t_pool_batch)
        global_context_batch = torch.cat([u_pool_batch, t_pool_batch], dim=-1)

        # ── mask 预填充（rollout 阶段 B=num_envs，规模小，逐样本填充即可）──
        p_mask_batch, u_lens, t_lens, _, _ = self._build_padded_pair_mask(
            gpu_masks, u_ptr, t_ptr, batch_size, device
        )
        r_mask_batch = self._build_padded_resource_mask(
            gpu_masks, u_ptr, t_ptr, batch_size, device, max_r=self.num_resource
        )

        # ── actor 推理：无 for 循环 ────────────────────────────────────────
        action_list, logps_ut, r_logps, entropies = self._batch_actor_forward(
            u_emb_all, t_emb_all, u_ptr, t_ptr,
            global_context_batch, p_mask_batch, r_mask_batch,
            u_lens, t_lens, device,
            actions=None, deterministic=deterministic
        )
        # 每个张量一次 D2H 同步整批传回 CPU，替代调用方逐样本 .cpu() 的 B 次同步
        return (
            action_list,
            list(logps_ut.detach().cpu()),
            list(r_logps.detach().cpu()),
            list(entropies.detach().cpu()),
            list(val_batch.detach().cpu())
        )
    # =====================================================================
    # 🚀 3. PPO 批量更新层：训练阶段
    # =====================================================================
    def evaluate_actions_batch(self, batch_obs, actions, p_mask_batch, r_mask_batch,
                               u_lens, t_lens):
        """
        mask 由 PPO.update 预先填充并整批上传 GPU（p_pad/r_pad 切片），
        避免每个 minibatch 逐样本 as_tensor 传输 + Python 循环填充
        """
        device = next(self.parameters()).device

        u_emb_all, t_emb_all = self.encoder(batch_obs)
        u_ptr, t_ptr = batch_obs['uav'].ptr, batch_obs['task'].ptr
        batch_size = len(u_ptr) - 1

        # ── 全局特征 ─────────────────────────────────────────────────────
        # 与旧版「逐样本 pair.any(dim=0) 再 cat」等价：pad 列恒为 False，按行取前 t_len 个
        t_active_rows = p_mask_batch.any(dim=1)                    # [B, max_t]
        max_t = p_mask_batch.size(2)
        t_lens_t = torch.as_tensor(t_lens, dtype=torch.long, device=device)
        real_t = torch.arange(max_t, device=device)[None, :] < t_lens_t[:, None]
        batched_t_active_mask = t_active_rows[real_t]              # 1-D，长度=真实任务节点数

        u_m, u_mx, t_m, t_mx = self.get_masked_global_pool(
            u_emb_all, t_emb_all,
            batch_obs['uav'].batch, batch_obs['task'].batch,
            batched_t_active_mask, batch_size
        )
        u_pool_batch = torch.cat([u_m, u_mx], dim=-1)
        t_pool_batch = torch.cat([t_m, t_mx], dim=-1)
        val_batch            = self.critic(u_pool_batch, t_pool_batch)
        global_context_batch = torch.cat([u_pool_batch, t_pool_batch], dim=-1)

        # ── actor 评估：无 for 循环 ────────────────────────────────────────
        logps_ut, r_logps, u_ents, t_ents, r_ents = self._batch_actor_forward(
            u_emb_all, t_emb_all, u_ptr, t_ptr,
            global_context_batch, p_mask_batch, r_mask_batch,
            u_lens, t_lens, device, actions=actions
        )

        return logps_ut, r_logps, u_ents, t_ents, r_ents, val_batch


# ================= 极简 Rollout Buffer =================
class RolloutBuffer:
    def reset(self):
        self.obs      = []
        self.masks    = []
        self.actions  = []
        self.rewards  = []
        self.dones    = []
        self.logps    = []      # UAV+Task的logp
        self.r_logps  = []      # ★ 新增：资源独立logp
        self.values   = []
        self.returns  = []
        self.advs     = []

    def __init__(self):
        self.reset()

    def add(self, obs, mask, action, reward, done, logp_ut, r_logp, val):
        # obs 进来就是 dict，直接转成 HeteroData 存好，训练时无需重复构建
        data = HeteroData()
        data['uav'].x = torch.as_tensor(obs['uav_x'], dtype=torch.float32)
        data['task'].x = torch.as_tensor(obs['task_x'], dtype=torch.float32)
        data['uav', 'to_task', 'task'].edge_index = torch.as_tensor(obs['u2t_edges'], dtype=torch.long)
        data['uav', 'to_task', 'task'].edge_attr  = torch.as_tensor(obs['edge_attrs'], dtype=torch.float32)
        data['task', 'to_uav', 'uav'].edge_index  = torch.as_tensor(obs['t2u_edges'], dtype=torch.long)
        data['task', 'to_uav', 'uav'].edge_attr   = torch.as_tensor(obs['edge_attrs'], dtype=torch.float32)
        self.obs.append(data)

        # mask 不变
        if isinstance(mask, dict):
            self.masks.append({
                'pair':     torch.as_tensor(mask['pair'],     dtype=torch.bool),
                'resource': torch.as_tensor(mask['resource'], dtype=torch.bool),
            })

        self.actions.append(action)
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.logps.append(logp_ut)
        self.r_logps.append(r_logp)
        self.values.append(float(val))
    def compute_returns_adv(self, last_val, gamma=0.995, lam=0.95):
        returns = [0] * len(self.rewards)
        advs    = [0] * len(self.rewards)
        gae = 0.0
        next_value = float(last_val)

        for step in reversed(range(len(self.rewards))):
            mask  = 1.0 - float(self.dones[step])
            delta = self.rewards[step] + gamma * next_value * mask - self.values[step]
            gae   = delta + gamma * lam * mask * gae
            advs[step]    = gae
            returns[step] = gae + self.values[step]
            next_value    = self.values[step]

        self.advs    = torch.tensor(advs,    dtype=torch.float32)
        self.returns = torch.tensor(returns, dtype=torch.float32)
        self.advs    = (self.advs - self.advs.mean()) / (self.advs.std() + 1e-8)
        self.logps   = torch.stack(self.logps)
        self.r_logps = torch.stack(self.r_logps)  # ★ 新增：资源logp也存储为张量


# ================= 极简 PPO Trainer =================
class PPO:
    def __init__(self, model, lr=1e-4, clip=0.2, vf_coef=0.5, ent_coef=0.05):
        self.model = model
        self.device = next(model.parameters()).device
        self.clip = clip
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        
        self.max_iters = 1500  # 预设一个迭代上限，用于调度器的线性衰减计算
        
        # 分组 LR
        encoder_lr = 1e-4
        actor_lr = 1e-4
        critic_lr = 5e-4  
        
        # 按实际存在的子模块构建参数组（NAR actor 无 task_scorer/resource_scorer）
        param_groups = [
            {'params': self.model.encoder.parameters(), 'lr': encoder_lr},
            {'params': self.model.actor.pair_scorer.parameters(), 'lr': actor_lr},
        ]
        if getattr(self.model.actor, 'task_scorer', None) is not None:
            param_groups.append(
                {'params': self.model.actor.task_scorer.parameters(), 'lr': actor_lr})
        if getattr(self.model.actor, 'resource_scorer', None) is not None:
            param_groups.append(
                {'params': self.model.actor.resource_scorer.parameters(), 'lr': actor_lr})
        param_groups.append(
            {'params': self.model.critic.parameters(), 'lr': critic_lr})

        self.opt = torch.optim.Adam(param_groups)
        self.base_lrs = [g['lr'] for g in self.opt.param_groups]

    def update_scheduler(self, total_prog):
        """
        全局无缝余弦衰减调度器 (完全抛弃分段课程控制)
        :param total_prog: 整个训练生命周期的总进度百分比 (0.0 到 1.0)
                           例如：current_total_it / max_total_it
        """
        # 限制范围，防止溢出
        total_prog = min(max(total_prog, 0.0), 1.0)
        
        # ★ 核心魔术：标准余弦退火公式 (从 1.0 平滑滑落到 0.0)
        effective_decay = 0.5 * (1.0 + math.cos(math.pi * total_prog))
        
        # 1. 更新熵系数 (最高 0.05，最低 0.001 留微弱噪声底噪)
        self.ent_coef = 0.02 + (0.05 - 0.02) * effective_decay
        
        # 2. 更新优化器的学习率 (从基础 lr 平滑衰减到 10% 的基础 lr)
        for i, g in enumerate(self.opt.param_groups):
            base_lr = self.base_lrs[i]
            min_lr  = base_lr * 0.1
            g["lr"] = min_lr + (base_lr - min_lr) * effective_decay


    def prepare_batch_on_device(self,obs_list, device):
        """批量将观察数据移到设备上"""
        return Batch.from_data_list(obs_list).to(device)

    def update(self, buffer, stage, stage_prog, epochs=4, batch_size=32):
        """
        GPU优化版本的更新方法，修复混合精度问题
        """
        # print(f"GPU内存: {torch.cuda.memory_allocated()/1024**3:.2f}GB / {torch.cuda.memory_reserved()/1024**3:.2f}GB")
        self.update_scheduler(total_prog=stage_prog)


        def _calc_val_loss(v_pred, v_target, v_old):
            v_loss_unclipped = (v_pred - v_target) ** 2
            v_clipped = v_old + torch.clamp(v_pred - v_old, -self.clip, self.clip)
            v_loss_clipped = (v_clipped - v_target) ** 2
            return 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

        target_kl = 0.03
        continue_training = True
        metrics = defaultdict(list)
        update_count = 0
        # ★ 标量数据整批预上传 GPU：替代每个 minibatch 的逐样本 torch.stack + H2D
        #   （logps/r_logps/returns/advs 在 buffer 里已是整条张量，直接搬；values 是 float 列表）
        logps_gpu   = torch.as_tensor(buffer.logps,   dtype=torch.float32, device=self.device)
        rlogps_gpu  = torch.as_tensor(buffer.r_logps, dtype=torch.float32, device=self.device)
        returns_gpu = torch.as_tensor(buffer.returns, dtype=torch.float32, device=self.device)
        advs_gpu    = torch.as_tensor(buffer.advs,    dtype=torch.float32, device=self.device)
        values_gpu  = torch.as_tensor(buffer.values,  dtype=torch.float32, device=self.device)
        # ★ 一次性把全部 mask 预填充成统一形状并整批上传 GPU，
        #   替代原先每个 minibatch 内逐样本 as_tensor(H2D) + Python 循环填充
        masks_all = buffer.masks
        n_samples = len(masks_all)
        u_lens_all = torch.tensor([m["pair"].shape[0] for m in masks_all], dtype=torch.long)
        t_lens_all = torch.tensor([m["pair"].shape[1] for m in masks_all], dtype=torch.long)
        max_u = int(u_lens_all.max()) if n_samples > 0 else 1
        max_t = int(t_lens_all.max()) if n_samples > 0 else 1
        max_r = masks_all[0]["resource"].shape[2] if n_samples > 0 else self.model.num_resource

        p_pad = torch.zeros(n_samples, max_u, max_t, dtype=torch.bool)
        r_pad = torch.zeros(n_samples, max_u, max_t, max_r, dtype=torch.bool)
        for i, m in enumerate(masks_all):
            u_i, t_i = int(u_lens_all[i]), int(t_lens_all[i])
            p_pad[i, :u_i, :t_i] = m["pair"]
            r_pad[i, :u_i, :t_i, :] = m["resource"]
        p_pad = p_pad.to(self.device)
        r_pad = r_pad.to(self.device)

        dataset = list(zip(
            range(n_samples),   # 样本索引：minibatch 从预上传张量按索引切片
            buffer.obs, buffer.actions
        ))
        # 在 update 方法的最外层定义参数
        accumulation_steps = 8  # 128 * 4 = 512 的等效 Batch Size
        mega_batch_size = batch_size * accumulation_steps
        for epoch in range(epochs):
            if not continue_training: break
            
            # 1. 首先进行全局的纯随机打乱（保证大池子里的数据是完全随机分布的）
            random.shuffle(dataset)
            mini_batches = []
            
            # 2. 构建 Smart Batching (Mega-Batching)
            for i in range(0, len(dataset), mega_batch_size):
                mega_batch = dataset[i : i + mega_batch_size]
                
                # 仅在这个大池子内部进行图规模排序 (UAV数 * Task数)
                mega_batch.sort(key=lambda x: x[1]['uav'].x.shape[0] * x[1]['task'].x.shape[0])
                
                # 从排序好的大池子中，切分出真正的 mini_batch
                for j in range(0, len(mega_batch), batch_size):
                    mini_batches.append(mega_batch[j : j + batch_size])
            
            # 3. 最后，打乱这些 mini_batch 的喂入顺序
            random.shuffle(mini_batches)

            # ★ 梯度累加开始前，清空历史梯度
            self.opt.zero_grad()
            
            # --- KL 累加器：GPU 张量累加，同步推迟到累加检查点（每 8 个 minibatch 一次）---
            accumulated_kl = torch.zeros((), device=self.device)
            accumulated_samples = 0

            # 4. 遍历组装好的 mini_batches
            for idx, mini_batch in enumerate(mini_batches):
                if not mini_batch: continue

                mb_idx = torch.tensor([b[0] for b in mini_batch], dtype=torch.long, device=self.device)
                u_lens = u_lens_all[[b[0] for b in mini_batch]].tolist()
                t_lens = t_lens_all[[b[0] for b in mini_batch]].tolist()
                # 切到本 minibatch 的最大尺寸，与 pad_sequence 后的 embedding 维度对齐
                p_mask_batch = p_pad[mb_idx][:, :max(u_lens), :max(t_lens)]
                r_mask_batch = r_pad[mb_idx][:, :max(u_lens), :max(t_lens), :]

                hetero_list = [b[1] for b in mini_batch]
                batch_obs = Batch.from_data_list(hetero_list).to(self.device)

                actions    = [b[2] for b in mini_batch]

                # 全部为 GPU 索引切片：无逐样本 stack、无小张量 H2D
                old_logps_ut = logps_gpu[mb_idx]
                old_r_logps  = rlogps_gpu[mb_idx]
                ret          = returns_gpu[mb_idx]
                adv          = advs_gpu[mb_idx]
                old_val      = values_gpu[mb_idx]
                
                logp_ut, r_logp, u_ent, t_ent, r_ent, val_batch = \
                    self.model.evaluate_actions_batch(
                        batch_obs, actions, p_mask_batch, r_mask_batch, u_lens, t_lens
                    )

                # ── 微批次 KL（张量累加，不做 .item() 同步）──────────
                with torch.no_grad():
                    log_ratio = logp_ut - old_logps_ut
                    batch_kl = torch.mean((torch.exp(log_ratio) - 1) - log_ratio)

                # ★ 将微批次的 KL 累加，但不马上做判断
                accumulated_kl = accumulated_kl + batch_kl * len(mini_batch)
                accumulated_samples += len(mini_batch)
                
                update_count += 1
                
                # ── 主策略 loss（UAV + Task）─────────────────
                ratio_ut = torch.exp(logp_ut - old_logps_ut)
                surr1 = ratio_ut * adv
                surr2 = torch.clamp(ratio_ut, 1 - self.clip, 1 + self.clip) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # ── 资源策略 loss（独立）──────────────────────
                # 无分支写法：空 mask 时分子 sum=0、分母 clamp 为 1，结果恰为 0，
                # 与原 if/else 等值，且避免 .any() 触发的每 minibatch GPU 同步
                ratio_r = torch.exp(r_logp - old_r_logps)
                r_surr1 = ratio_r * adv
                r_surr2 = torch.clamp(ratio_r, 1 - self.clip, 1 + self.clip) * adv
                real_r = (old_r_logps != 0).to(torch.float32)
                resource_loss = (-torch.min(r_surr1, r_surr2) * real_r).sum() / real_r.sum().clamp(min=1.0)

                # ── 价值 loss ────────────────────────────────
                value_loss = _calc_val_loss(val_batch, ret, old_val)

                # ── 熵（UAV+Task 主策略熵，资源熵独立加权）───
                main_entropy     = u_ent + t_ent
                resource_entropy = r_ent

                # ★ Loss 除以累加步数
                loss = (
                    policy_loss
                    + 0.5 * resource_loss
                    + self.vf_coef * value_loss
                    - self.ent_coef * main_entropy.mean()
                    - self.ent_coef * 0.5 * resource_entropy.mean()
                ) / accumulation_steps  

                loss.backward()

                # ★ 核心修改 2：只有满足累加步数，准备更新参数时，才统一检查等效 KL
                if (idx + 1) % accumulation_steps == 0 or idx == len(mini_batches) - 1:

                    # 算出这 512 个样本的真实平均 KL（此处才做一次 .item() 同步）
                    effective_kl = (accumulated_kl / accumulated_samples).item()
                    
                    if effective_kl > 1.5 * target_kl:
                        continue_training = False
                        print(f"⚠️ [PPO Early Stop] Epoch {epoch}: Effective KL Divergence {effective_kl:.4f} exceeded threshold. Halting.")
                        self.opt.zero_grad()  # 熔断时必须清空残留的梯度
                        break
                    
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                    self.opt.step()
                    self.opt.zero_grad()
                    
                    # 更新完毕，重置 KL 累加器迎接下一个 512
                    accumulated_kl = torch.zeros((), device=self.device)
                    accumulated_samples = 0
                    # print(f"build: {t1-t0:.2f}, eval: {t2-t1:.2f}, loss: {t3-t2:.2f}, backward: {t4-t3:.2f}, step: {t5-t4:.2f} (Updated!)")
                # else:
                #     print(f"build: {t1-t0:.2f}, eval: {t2-t1:.2f}, loss: {t3-t2:.2f}, backward: {t4-t3:.2f} (Accumulated)")

                # 记录指标：暂存 detached 标量张量，update 全部结束后统一同步一次，
                # 替代原先每个 minibatch 6 次 .item()（256 minibatch ≈ 1500+ 次强制同步）
                metrics["policy_loss"].append(policy_loss.detach())
                metrics["resource_loss"].append(resource_loss.detach())
                metrics["value_loss"].append(value_loss.detach())
                metrics["entropy_uav"].append(u_ent.mean().detach())
                metrics["entropy_task"].append(t_ent.mean().detach())
                metrics["entropy_resource"].append(r_ent.mean().detach())
                metrics['update_count'].append(update_count)

                # 显式释放内存防爆显存
                del batch_obs, actions, p_mask_batch, r_mask_batch, old_logps_ut, old_r_logps, ret, adv, old_val
                del logp_ut, r_logp, val_batch, policy_loss, resource_loss, value_loss, loss

        # 统一收尾：张量类指标一次性 stack + 单次同步取回
        out = {}
        for k, v in metrics.items():
            if len(v) and torch.is_tensor(v[0]):
                out[k] = torch.stack(v).mean().item()
            else:
                out[k] = float(np.mean(v)) if len(v) else 0.0
        return out



    def save_checkpoint(self, path, current_iter, extra=None):
        checkpoint = {
            'iter': current_iter,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.opt.state_dict()
        }
        if extra is not None:
            checkpoint['extra'] = extra
        torch.save(checkpoint, path)
        print(f"💾 [Checkpoint] 模型已安全存档至 Iteration {current_iter} -> {path}")

    def load_checkpoint(self, path, fallback_iter=0, return_extra=False):
        print(f"🔄 [Checkpoint] 正在从 {path} 唤醒模型...")
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:  # 旧版 torch 无 weights_only 参数
            checkpoint = torch.load(path, map_location=self.device)

        recovered_iter = fallback_iter
        extra = None
        if 'model_state_dict' in checkpoint:
            print("📦 检测到标准 Checkpoint 存档，执行全面恢复...")
            self.model.load_state_dict(checkpoint['model_state_dict'])
            recovered_iter = checkpoint['iter']
            try:
                self.opt.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception:
                print(f"⚠️ 优化器动量恢复跳过 (这是安全的)。")
            extra = checkpoint.get('extra', None)
        else:
            print("⚠️ 检测到纯模型权重文件 (无进度和优化器信息)，执行纯净加载...")
            self.model.load_state_dict(checkpoint)

        print(f"✅ [Checkpoint] 唤醒成功！准备从 Iteration {recovered_iter} 继续征途。")
        if return_extra:
            return recovered_iter, extra
        return recovered_iter


# ============================================================
#  架构级消融变体：w/o Res（去掉学习的资源分配头）
# ============================================================
class GCCNoResDispatcher(DispatcherActorCritic):
    """
    w/o Res 架构级消融：不创建学习的资源分配头，策略只输出 (UAV, task)，
    资源量在执行时由启发式规则 min(μ_{u,t}, Δ_{i,t}) 给出
    （实现上取资源掩码允许的最大档位，二者等价）。
    训练入口：python train.py --encoder gcc_nores
    """

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256, num_resource=11):
        super().__init__(uav_dim, task_dim, hidden_dim, num_resource,
                         use_resource_head=False)
        self.encoder_type = "gcc_nores"
