# AM.py —— Attention Model (AM) 风格纯注意力基线（独立文件，与主方法 / DHAGNN 并列对比）
# ============================================================
#  模型类：AMDispatcher（编码器 AMEncoder，别名 TransformerEncoder）
#  训练入口：python train.py --encoder am
#
#  结构：把 UAV / Task 当作节点 token，前端使用与主方法相同的特征投影
#        （属性 MLP + 2D sincos 位置编码 + 类型嵌入），之后过标准
#        TransformerEncoder；不使用图结构，也不消费边特征
#        （Kool et al., 2019 一脉 attention model 的常见做法）。
#
#  公平性设计（论文对照依据）：
#   1) Actor / Critic / PPO / 课程 / 奖励全部复用主方法管线
#      （从 onestage.py 导入），对照只差在编码器结构上；
#   2) 序列严格按环境样本分段（ptr 切分 + key_padding_mask），
#      训练 batch 内不同环境之间零注意力泄漏，train/eval 行为一致；
#   3) 参数量与主方法同量级（约 1.63M vs 1.65M）。
#
#  论文中的定位：与 DHAGNN 构成两级消解阶梯——
#    gcc(边条件化稀疏消息传递) -> dhagnn(同底层+分层注意力，顶层无法
#    消费边特征) -> am(完全无结构、无边信息)，逐级剥离图结构与边特征，
#    支撑“决定性状态在 UAV-Task 边上”的核心论点。
# ============================================================
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from onestage import (AutoregressiveActor, GlobalCritic,
                      DispatcherActorCritic, RolloutBuffer, PPO)

__all__ = ["AMEncoder", "TransformerEncoder", "AMDispatcher",
           "AutoregressiveActor", "GlobalCritic",
           "DispatcherActorCritic", "RolloutBuffer", "PPO"]


# ---------------- 序列分段工具（按环境样本隔离注意力） ----------------
def split_by_ptr(emb, ptr):
    """按 PyG 的 ptr 把拼接后的节点嵌入切回逐样本变长序列。"""
    return [emb[ptr[i]:ptr[i + 1]] for i in range(len(ptr) - 1)]


def key_padding(padded, seqs):
    """生成 key_padding_mask：True = pad 位（作为注意力 key 时被忽略）。"""
    lengths = torch.tensor([s.size(0) for s in seqs], device=padded.device)
    return torch.arange(padded.size(1), device=padded.device)[None, :] >= lengths[:, None]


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


# ============================================================
#  AM 编码器
# ============================================================
class AMEncoder(nn.Module):
    """
    AM 风格纯注意力编码器：节点 token + 2D sincos 位置编码 -> Transformer，
    不使用图结构，也不消费边特征。序列按环境样本分段 + padding mask。
    """

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256,
                 num_layers=3, num_heads=4, pos_dim=16, dropout=0.1,
                 ff_mult=2):
        super().__init__()
        self.pos_dim = pos_dim
        self.hidden_dim = hidden_dim

        self.uav_attr_mlp = nn.Sequential(
            nn.Linear(uav_dim - 2, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, hidden_dim))
        self.uav_pos_proj = nn.Sequential(
            nn.Linear(pos_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.task_attr_mlp = nn.Sequential(
            nn.Linear(task_dim - 2, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, hidden_dim))
        self.task_pos_proj = nn.Sequential(
            nn.Linear(pos_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.type_embed = nn.Embedding(2, hidden_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * ff_mult, dropout=dropout,
            activation="gelu", batch_first=True)
        try:
            self.transformer = nn.TransformerEncoder(
                enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        except TypeError:  # 兼容无 enable_nested_tensor 参数的旧版 torch
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(hidden_dim)

    def _project(self, uav_x, task_x):
        device = uav_x.device
        uav_h = self.uav_attr_mlp(uav_x[:, 2:]) + self.uav_pos_proj(
            _get_2d_sincos_pos_embed(self.pos_dim, uav_x[:, 0], uav_x[:, 1], device))
        task_h = self.task_attr_mlp(task_x[:, 2:]) + self.task_pos_proj(
            _get_2d_sincos_pos_embed(self.pos_dim, task_x[:, 0], task_x[:, 1], device))
        uav_h = uav_h + self.type_embed.weight[0].unsqueeze(0)
        task_h = task_h + self.type_embed.weight[1].unsqueeze(0)
        return uav_h, task_h

    def forward(self, data):
        uav_x = data['uav'].x.to(self.device)
        task_x = data['task'].x.to(self.device)
        uav_h, task_h = self._project(uav_x, task_x)
        Nu = uav_h.size(0)

        u_ptr = getattr(data['uav'], 'ptr', None)
        if u_ptr is None:  # 单样本推理（act 路径，非 Batch）
            x = torch.cat([uav_h, task_h], dim=0).unsqueeze(0)
            x = self.final_norm(self.transformer(x)).squeeze(0)
            return x[:Nu], x[Nu:]

        t_ptr = data['task'].ptr
        u_seqs = split_by_ptr(uav_h, u_ptr)
        t_seqs = split_by_ptr(task_h, t_ptr)
        seqs = [torch.cat([u, t], dim=0) for u, t in zip(u_seqs, t_seqs)]
        padded = pad_sequence(seqs, batch_first=True)

        out = self.final_norm(
            self.transformer(padded, src_key_padding_mask=key_padding(padded, seqs)))

        # 还原为按样本原顺序拼接的 (u_emb, t_emb)；任务段必须切到该样本
        # 真实序列末尾 seqs[i].size(0)，不能切到 padded 宽度（否则混入 pad 位）
        u_emb = torch.cat([out[i, :u_seqs[i].size(0)] for i in range(len(seqs))], dim=0)
        t_emb = torch.cat(
            [out[i, u_seqs[i].size(0):seqs[i].size(0)] for i in range(len(seqs))], dim=0)
        return u_emb, t_emb


# 兼容别名：如果旧脚本引用了 TransformerEncoder 这个名字
TransformerEncoder = AMEncoder


# ============================================================
#  AM 完整模型（共用主方法管线，仅替换编码器）
# ============================================================
class AMDispatcher(DispatcherActorCritic):
    """
    AM 基线完整模型：复用主方法的 Actor / Critic / PPO 管线，
    仅将编码器替换为 AMEncoder（encoder_kwargs 可覆盖层数/头数/dropout）。
    """

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256,
                 num_resource=11, **encoder_kwargs):
        super().__init__(uav_dim, task_dim, hidden_dim, num_resource)
        self.encoder_type = "am"
        self.encoder = AMEncoder(uav_dim, task_dim, hidden_dim, **encoder_kwargs)
