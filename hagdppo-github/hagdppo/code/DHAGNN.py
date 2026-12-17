# DHAGNN.py —— DHA-GNN 学习基线（独立文件，与主方法 / AM 并列对比）
# ============================================================
#  模型类：DHAGNNDispatcher
#  训练入口：python train.py --encoder dhagnn
#
#  结构：
#    底层 = 标准 GCN 消息传递（只利用图拓扑，不消费任何边特征），
#           不复用主方法的 GCC 编码器/GATv2 算子 —— DHAGNN 是外部方法的独立移植；
#    顶层 = 分层注意力：跨类型交叉注意力(UAV<->Task) -> 类内自注意力，
#           各带残差 + LayerNorm。
#
#  与主方法保持一致的部分（受控对照的前提）：
#   - 输入投影完全相同：属性 MLP + 2D sincos 位置编码 + UAV/Task 类型嵌入，
#     三个方法（gcc/dhagnn/am）的节点级输入信息对齐；
#   - Actor / Critic / PPO / 课程 / 奖励全部复用主方法管线（从 onestage.py 导入）。
#
#  与主方法的差异（论文中解释性能差距的依据）：
#   1) 消息传递不消费 8 维边特征（dist / ETA / wait_ready / slack 等
#      成对时序-几何信息），只看可行交互的拓扑结构；
#   2) 顶层为全局分层注意力，同样无法消费边信息。
#   三个方法构成消解阶梯：gcc(边条件化稀疏消息传递)
#   -> dhagnn(结构-only GNN + 分层注意力) -> am(完全无结构)。
#
#  防泄漏保证：所有序列注意力按环境样本分段（ptr 切分 +
#  key_padding_mask），训练 batch 内不同环境之间零注意力泄漏，
#  train/eval 行为一致。
# ============================================================
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.nn import GCNConv

from onestage import (AutoregressiveActor, GlobalCritic,
                      DispatcherActorCritic, RolloutBuffer, PPO)

__all__ = ["PlainGNNBottom", "DHAGNNEncoder", "DHAGNNDispatcher",
           "AutoregressiveActor", "GlobalCritic",
           "DispatcherActorCritic", "RolloutBuffer", "PPO"]


def _get_2d_sincos_pos_embed(embed_dim, pos_x, pos_y, device):
    """2D sin-cos 位置编码（与主方法 GCCEncoder 内的实现一致）。"""
    assert embed_dim % 4 == 0
    omega = torch.arange(embed_dim // 4, dtype=torch.float32, device=device)
    omega = 1.0 / (10000.0 ** (omega / (embed_dim // 4)))
    out_x = pos_x.unsqueeze(-1) * omega.unsqueeze(0)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1)
    out_y = pos_y.unsqueeze(-1) * omega.unsqueeze(0)
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1)
    return torch.cat([emb_x, emb_y], dim=-1)


# ---------------- 序列分段工具（按环境样本隔离注意力） ----------------
def split_by_ptr(emb, ptr):
    """按 PyG 的 ptr 把拼接后的节点嵌入切回逐样本变长序列。"""
    return [emb[ptr[i]:ptr[i + 1]] for i in range(len(ptr) - 1)]


def key_padding(padded, seqs):
    """生成 key_padding_mask：True = pad 位（作为注意力 key 时被忽略）。"""
    lengths = torch.tensor([s.size(0) for s in seqs], device=padded.device)
    return torch.arange(padded.size(1), device=padded.device)[None, :] >= lengths[:, None]


def unpad_to_concat(padded, seqs):
    """[B, Nmax, D] -> 按样本原顺序拼接的 [N, D]，与编码器输入顺序一致。"""
    return torch.cat([padded[i, :s.size(0)] for i, s in enumerate(seqs)], dim=0)


# ============================================================
#  底层：标准 GNN（只用拓扑，不消费边特征）
# ============================================================
class PlainGNNBottom(nn.Module):
    """
    标准图神经网络底座：GCN 消息传递（Kipf & Welling），仅利用
    UAV-Task 可行交互的拓扑结构（edge_index），不消费任何边特征
    （edge_attr），也不使用注意力算子。
    前端输入投影与主方法一致，保证节点级输入信息对齐。

    如需对照原论文换成 GraphSAGE/GIN 等底座，
    把 GCNConv 换成对应 Conv 类即可（一行改动）。
    """

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256,
                 num_layers=3, pos_dim=16):
        super().__init__()
        self.pos_dim = pos_dim
        self.hidden_dim = hidden_dim

        uav_attr_dim = uav_dim - 2
        self.uav_attr_mlp = nn.Sequential(
            nn.Linear(uav_attr_dim, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, hidden_dim))
        self.uav_pos_proj = nn.Sequential(
            nn.Linear(pos_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        task_attr_dim = task_dim - 2
        self.task_attr_mlp = nn.Sequential(
            nn.Linear(task_attr_dim, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, hidden_dim))
        self.task_pos_proj = nn.Sequential(
            nn.Linear(pos_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.type_embed = nn.Embedding(2, hidden_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(
                in_channels=hidden_dim, out_channels=hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, data):
        uav_x = data['uav'].x.to(self.device)
        task_x = data['task'].x.to(self.device)
        device = uav_x.device
        Nu, Nt = uav_x.size(0), task_x.size(0)

        uav_h = self.uav_attr_mlp(uav_x[:, 2:]) + self.uav_pos_proj(
            _get_2d_sincos_pos_embed(self.pos_dim, uav_x[:, 0], uav_x[:, 1], device))
        task_h = self.task_attr_mlp(task_x[:, 2:]) + self.task_pos_proj(
            _get_2d_sincos_pos_embed(self.pos_dim, task_x[:, 0], task_x[:, 1], device))
        uav_h = uav_h + self.type_embed.weight[0].unsqueeze(0)
        task_h = task_h + self.type_embed.weight[1].unsqueeze(0)

        x = torch.cat([uav_h, task_h], dim=0)

        # 异构双向边重映射到同构图全局索引（与主方法相同的构图方式）
        u2t_edge = data[('uav', 'to_task', 'task')].edge_index
        t2u_edge = data[('task', 'to_uav', 'uav')].edge_index
        if u2t_edge.numel() > 0:
            u2t_global = torch.stack([u2t_edge[0], u2t_edge[1] + Nu], dim=0)
        else:
            u2t_global = u2t_edge.new_empty((2, 0))
        if t2u_edge.numel() > 0:
            t2u_global = torch.stack([t2u_edge[0] + Nu, t2u_edge[1]], dim=0)
        else:
            t2u_global = t2u_edge.new_empty((2, 0))
        edge_index = torch.cat([u2t_global, t2u_global], dim=1)

        # ★ 只传 edge_index，边特征不进入消息传递
        for conv, norm in zip(self.convs, self.norms):
            x = norm(x + conv(x, edge_index))

        return x[:Nu], x[Nu:]


# ============================================================
#  DHAGNN 编码器：标准 GNN 底座 + 分层注意力顶层
# ============================================================
class DHAGNNEncoder(nn.Module):
    """
    DHA-GNN 风格基线编码器（独立移植版，不含主方法的 GCC 编码器）。

    - 底层：PlainGNNBottom（标准 GCN，拓扑-only，无边特征、无注意力）；
    - 顶层：跨类型交叉注意力（UAV 查 Task / Task 查 UAV，共享投影权重）
      -> 类内自注意力；
    - 注意力按环境样本分段 + padding mask，无跨环境泄漏。
    """

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256,
                 num_layers=3, num_heads=4, pos_dim=16, dropout=0.1):
        super().__init__()
        self.gnn = PlainGNNBottom(uav_dim=uav_dim, task_dim=task_dim,
                                  hidden_dim=hidden_dim, num_layers=num_layers,
                                  pos_dim=pos_dim)

        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads,
                                                dropout=dropout, batch_first=True)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads,
                                               dropout=dropout, batch_first=True)
        self.cross_norm_u = nn.LayerNorm(hidden_dim)
        self.cross_norm_t = nn.LayerNorm(hidden_dim)
        self.self_norm_u = nn.LayerNorm(hidden_dim)
        self.self_norm_t = nn.LayerNorm(hidden_dim)
        self.out_proj_u = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj_t = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def _hierarchical_block(self, u, t, u_key_pad, t_key_pad):
        # 1) 跨类型交叉注意力：两个方向都基于原始 (u, t) 并行更新，共享投影权重
        ua, _ = self.cross_attn(u, t, t, key_padding_mask=t_key_pad)
        ta, _ = self.cross_attn(t, u, u, key_padding_mask=u_key_pad)
        u = self.cross_norm_u(u + self.dropout(ua))
        t = self.cross_norm_t(t + self.dropout(ta))

        # 2) 类内自注意力
        us, _ = self.self_attn(u, u, u, key_padding_mask=u_key_pad)
        ts, _ = self.self_attn(t, t, t, key_padding_mask=t_key_pad)
        u = self.out_proj_u(self.self_norm_u(u + self.dropout(us)))
        t = self.out_proj_t(self.self_norm_t(t + self.dropout(ts)))
        return u, t

    def forward(self, data):
        u_emb, t_emb = self.gnn(data)
        u_ptr = getattr(data['uav'], 'ptr', None)

        if u_ptr is None:  # 单样本推理（act 路径，非 Batch）
            u, t = self._hierarchical_block(u_emb.unsqueeze(0),
                                            t_emb.unsqueeze(0), None, None)
            return u.squeeze(0), t.squeeze(0)

        t_ptr = data['task'].ptr
        u_seqs = split_by_ptr(u_emb, u_ptr)
        t_seqs = split_by_ptr(t_emb, t_ptr)
        u_pad = pad_sequence(u_seqs, batch_first=True)          # [B, Nu_max, D]
        t_pad = pad_sequence(t_seqs, batch_first=True)          # [B, Nt_max, D]

        u_out, t_out = self._hierarchical_block(
            u_pad, t_pad, key_padding(u_pad, u_seqs), key_padding(t_pad, t_seqs))

        return unpad_to_concat(u_out, u_seqs), unpad_to_concat(t_out, t_seqs)


# ============================================================
#  DHAGNN 完整模型（共用主方法管线，仅替换编码器）
# ============================================================
class DHAGNNDispatcher(DispatcherActorCritic):
    """
    DHAGNN 基线完整模型：复用主方法的 Actor / Critic / PPO 管线，
    仅将编码器替换为 DHAGNNEncoder（encoder_kwargs 可覆盖层数/头数/dropout）。
    """

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256,
                 num_resource=11, **encoder_kwargs):
        super().__init__(uav_dim, task_dim, hidden_dim, num_resource)
        self.encoder_type = "dhagnn"
        self.encoder = DHAGNNEncoder(uav_dim, task_dim, hidden_dim, **encoder_kwargs)
