# gcc_attn.py —— 主方法候选增强：边条件化消息传递 + 分层注意力
# ============================================================
# 动机：若 DHAGNN(GCN+分层注意力) 跑赢主方法(GCC)，最可能原因是
# 顶层全局注意力带来的全局协调视野——稀疏可行边上的消息传递只让
# 节点看到邻居，而调度决策需要“其他无人机/其他任务”的全局态势。
#
# 本文件 = 主方法编码器(GCCEncoder, GATv2+边特征)
#        + 与 DHAGNN 完全相同的分层注意力顶层。
# 与 DHAGNN 的唯一差异是底层消息传递：
#   gcc_attn: 边条件化 GATv2（消费 8 维边特征）
#   dhagnn  : 拓扑-only GCN
# 因此 gcc_attn vs dhagnn 严格隔离“边条件化”的贡献。
#
# 四格消解（每格都有干净位置）：
#   gcc_attn = MP(边条件化) + 分层注意力   ← 若胜出，论文方法 = 此
#   gcc      = MP(边条件化)               ← 隔离注意力贡献
#   dhagnn   = MP(GCN) + 分层注意力       ← 隔离边特征贡献
#   am       = 无图结构纯注意力           ← 隔离消息传递贡献
#
# 训练入口：python train.py --encoder gcc_attn
# ============================================================
from onestage import (GCCEncoder, AutoregressiveActor, GlobalCritic,
                      DispatcherActorCritic, RolloutBuffer, PPO)
from DHAGNN import DHAGNNEncoder

__all__ = ["GCCAttnEncoder", "GCCAttnDispatcher",
           "AutoregressiveActor", "GlobalCritic",
           "DispatcherActorCritic", "RolloutBuffer", "PPO"]


class GCCAttnEncoder(DHAGNNEncoder):
    """
    DHAGNNEncoder 的底层替换版：把拓扑-only GCN 底座换成主方法的
    GCCEncoder（GATv2 + 8 维边特征），注意力顶层与 DHAGNN 逐参数同构
    （继承 DHAGNNEncoder，self.gnn 属性名沿用，内容为主方法编码器）。
    """

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256,
                 num_layers=3, num_heads=4, pos_dim=16, dropout=0.1):
        super().__init__(uav_dim=uav_dim, task_dim=task_dim,
                         hidden_dim=hidden_dim, num_layers=num_layers,
                         num_heads=num_heads, pos_dim=pos_dim, dropout=dropout)
        # ★ 唯一改动：底层换成边条件化的主方法编码器
        self.gnn = GCCEncoder(uav_dim=uav_dim, task_dim=task_dim,
                              hidden_dim=hidden_dim, num_layers=num_layers,
                              pos_dim=pos_dim)


class GCCAttnDispatcher(DispatcherActorCritic):
    """
    主方法增强候选的完整模型：共用主方法 Actor/Critic/PPO 管线，
    编码器为 GCCAttnEncoder（encoder_kwargs 可覆盖层数/头数/dropout）。
    """

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256,
                 num_resource=11, **encoder_kwargs):
        super().__init__(uav_dim, task_dim, hidden_dim, num_resource)
        self.encoder_type = "gcc_attn"
        self.encoder = GCCAttnEncoder(uav_dim, task_dim, hidden_dim, **encoder_kwargs)
