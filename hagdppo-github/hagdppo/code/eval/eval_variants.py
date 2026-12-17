# eval_variants.py — 三个旧消融 checkpoint + 新旧完整模型，统一协议评估 + 参数量
# 变体（键名已与 checkpoint 核对）：
#   gatnores  = GAT+AR w/o Res  -> GCCNoResDispatcher（已有）
#   gcc_abl   = GCC(GCN)编码器 + AR + Res -> AblationGCNDispatcher（本文件）
#   nar       = GATv2编码器 + 非自回归actor + 启发式资源 -> NARDispatcher（本文件）
# 协议：TestEnv(max_resource=10), seeds 10000+, 100 eps, 确定性策略
#      （另含四布局强制评估，用于 makespan_all 对齐）
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch_geometric.nn import GCNConv

from onestage import (DispatcherActorCritic, GCCNoResDispatcher, GCCEncoder,
                      GlobalCritic)
from benchmark import DEVICE, EVAL_SCALES, load_ckpt, run_quality
from train import numpy_dict_to_heterodata_cpu
# layout_eval 仅评估时需要，训练时跳过（服务器上可能没有此文件）
try:
    from layout_eval import ForcedStyleEnv
except ImportError:
    ForcedStyleEnv = None

OLD = r"C:\Users\admin\Desktop\paper2\0516"
EPISODES = 100


# ============================================================
#  GCC 消融编码器（照 ARGCN/ARGCN.py 移植：GCN×3, 无边特征, add_self_loops=False）
# ============================================================
class AblationGCNEncoder(GCCEncoder):
    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256,
                 num_layers=3, pos_dim=16):
        super().__init__(uav_dim, task_dim, hidden_dim,
                         num_layers=num_layers, pos_dim=pos_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim,
                                      add_self_loops=False, normalize=True))
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, data):
        uav_x = data['uav'].x.to(self.device)
        task_x = data['task'].x.to(self.device)
        device = uav_x.device
        Nu = uav_x.size(0)

        uav_h = self.uav_attr_mlp(uav_x[:, 2:]) + self.uav_pos_proj(
            self._get_2d_sincos_pos_embed(self.pos_dim, uav_x[:, 0], uav_x[:, 1], device))
        task_h = self.task_attr_mlp(task_x[:, 2:]) + self.task_pos_proj(
            self._get_2d_sincos_pos_embed(self.pos_dim, task_x[:, 0], task_x[:, 1], device))
        uav_h = uav_h + self.type_embed.weight[0].unsqueeze(0)
        task_h = task_h + self.type_embed.weight[1].unsqueeze(0)
        x = torch.cat([uav_h, task_h], dim=0)

        u2t = data[('uav', 'to_task', 'task')].edge_index
        t2u = data[('task', 'to_uav', 'uav')].edge_index
        u2t_g = (torch.stack([u2t[0], u2t[1] + Nu], dim=0)
                 if u2t.numel() > 0 else u2t.new_empty((2, 0)))
        t2u_g = (torch.stack([t2u[0] + Nu, t2u[1]], dim=0)
                 if t2u.numel() > 0 else t2u.new_empty((2, 0)))
        edge_index = torch.cat([u2t_g, t2u_g], dim=1)

        for conv, norm in zip(self.convs, self.norms):
            x = norm(x + conv(x, edge_index))          # 不消费边特征
        return x[:Nu], x[Nu:]


class AblationGCNDispatcher(DispatcherActorCritic):
    """GCC 消融（ARGCN 版）：GCN 编码器 + 完整 AR actor（含资源头）。"""

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256, num_resource=11):
        super().__init__(uav_dim, task_dim, hidden_dim, num_resource)
        self.encoder_type = "gcc_abl"
        self.encoder = AblationGCNEncoder(uav_dim, task_dim, hidden_dim)


# ============================================================
#  非自回归 Actor（照 NAGAT/gatnores.py 移植；接口适配 AR 调用签名；含 batch 训练支持）
# ============================================================
class NARActor(nn.Module):
    """对所有 (u,t) 对联合打分一步采样；资源量取掩码最大档位（w/o Res）。
    支持 forward_single（推理）和 forward_batch（训练），接口与 AutoregressiveActor 兼容。"""

    def __init__(self, dim, max_resource_levels=11):
        super().__init__()
        self.max_resource_levels = max_resource_levels
        self.pair_scorer = nn.Sequential(
            nn.Linear(dim * 6, dim * 2), nn.LayerNorm(dim * 2), nn.ReLU(),
            nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.ReLU(),
            nn.Linear(dim, 1))

    # ------------------------------------------------------------------ #
    #  单样本推理（act 调用）                                              #
    # ------------------------------------------------------------------ #
    def forward_single(self, u_emb, t_emb, global_context, valid_mask,
                       resource_mask, action=None, deterministic=False):
        Nu, Nt = u_emb.size(0), t_emb.size(0)
        device = u_emb.device
        u_pair = u_emb[:, None, :].expand(Nu, Nt, -1)
        t_pair = t_emb[None, :, :].expand(Nu, Nt, -1)
        ctx_pair = global_context.view(1, 1, -1).expand(Nu, Nt, -1)
        pair_logits = self.pair_scorer(
            torch.cat([u_pair, t_pair, ctx_pair], dim=-1)).squeeze(-1)
        pair_logits = pair_logits.masked_fill(~valid_mask, -1e9)
        flat_logits = pair_logits.view(-1)
        dist = Categorical(logits=flat_logits)

        if action is not None:
            u_action = torch.tensor(action[0], device=device)
            t_action = torch.tensor(action[1], device=device)
            flat_action = u_action * Nt + t_action
            r_action = torch.tensor(action[2], device=device)
        else:
            flat_action = flat_logits.argmax() if deterministic else dist.sample()
            u_action = flat_action // Nt
            t_action = flat_action % Nt
        spec_mask = resource_mask[u_action, t_action]
        # delivery: mask[0]=False, sum=max → r=max; non-delivery: mask[0]=True, sum=1 → r=0
        r_action = torch.tensor(
            int(spec_mask.sum().item()) - int(spec_mask[0].item()), device=device)

        logp = dist.log_prob(flat_action)
        ent = dist.entropy()
        r_logp = torch.tensor(0.0, device=device)
        r_ent = torch.tensor(0.0, device=device)

        if action is None:
            return (int(u_action.item()), int(t_action.item()), int(r_action.item()),
                    logp, r_logp, ent)
        else:
            return u_action, t_action, r_action, logp, r_logp, ent, \
                torch.tensor(0.0, device=device), r_ent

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
        p_mask_batch:         [B, max_u, max_t]  True=合法
        r_mask_batch:         [B, max_u, max_t, max_r]
        """
        B, max_u, D = u_padded.shape
        max_t = t_padded.shape[1]
        device = u_padded.device

        # 联合打分所有 (u, t) 对
        u_pair = u_padded.unsqueeze(2).expand(-1, -1, max_t, -1)
        t_pair = t_padded.unsqueeze(1).expand(-1, max_u, -1, -1)
        ctx_pair = global_context_batch.view(B, 1, 1, -1).expand(-1, max_u, max_t, -1)

        pair_logits = self.pair_scorer(
            torch.cat([u_pair, t_pair, ctx_pair], dim=-1)).squeeze(-1)  # [B, max_u, max_t]
        pair_logits = pair_logits.masked_fill(~p_mask_batch, -1e9)
        flat_logits = pair_logits.view(B, -1)  # [B, max_u * max_t]
        dist = Categorical(logits=flat_logits)

        # 采样或评估
        if action is not None:
            u_action = torch.tensor([a[0] for a in action], device=device)
            t_action = torch.tensor([a[1] for a in action], device=device)
            flat_action = u_action * max_t + t_action
        else:
            flat_action = flat_logits.argmax(dim=1) if deterministic else dist.sample()
            u_action = flat_action // max_t
            t_action = flat_action % max_t

        logp = dist.log_prob(flat_action)  # [B]
        ent = dist.entropy()  # [B]

        # 启发式资源量 = 掩码最大合法档位
        max_r = r_mask_batch.size(-1)
        u_idx_r = u_action.view(B, 1, 1, 1).expand(-1, 1, max_t, max_r)
        r_mask_u_selected = r_mask_batch.gather(1, u_idx_r).squeeze(1)
        t_idx_r = t_action.view(B, 1, 1).expand(-1, 1, max_r)
        current_r_mask = r_mask_u_selected.gather(1, t_idx_r).squeeze(1)  # [B, max_r]

        if action is not None:
            r_action = torch.tensor([a[2] for a in action], device=device)
        else:
            # w/o Res: r = sum - mask[:,0]（同 onestage.py 修复）
            r_action = current_r_mask.sum(dim=1).long() - current_r_mask[:, 0].long()

        r_logp = torch.zeros(B, device=device)
        r_ent = torch.zeros(B, device=device)

        # 接口兼容：u_ent = 总熵, t_ent = 0（NAR 无分解）
        u_ent = ent
        t_ent = torch.zeros(B, device=device)

        if action is None:
            return u_action, t_action, r_action, logp, r_logp, ent
        else:
            return u_action, t_action, r_action, logp, r_logp, u_ent, t_ent, r_ent

    def forward(self, u_emb, t_emb, global_context, valid_mask, resource_mask,
                action=None, deterministic=False, u_lens=None, t_lens=None):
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


class NARDispatcher(DispatcherActorCritic):
    """GAT+NAR 消融：GATv2 编码器 + 非自回归 actor + 启发式资源。"""

    def __init__(self, uav_dim=16, task_dim=20, hidden_dim=256, num_resource=11):
        super().__init__(uav_dim, task_dim, hidden_dim, num_resource)
        self.encoder_type = "nar"
        self.actor = NARActor(hidden_dim, max_resource_levels=num_resource)


# ============================================================
#  评估
# ============================================================
VARIANTS = [
    ("new_full42", "Ours-new (GCC,seed42)", DispatcherActorCritic,
     "eval_cache/final_ckpts/gcc_predictive_seed42.pth"),
    ("old_full", "Ours-old (gnnrs)", DispatcherActorCritic,
     OLD + r"\full\model\gnnrs.pth"),
    ("gatnores", "GAT+AR (w/o Res)", GCCNoResDispatcher,
     OLD + r"\ablation_gat_nores\model\gatnores.pth"),
    ("gcc_abl", "GCC+AR+Res", AblationGCNDispatcher,
     OLD + r"\ablation_gcc\model\ppo_gnn_final.pth"),
    ("nar", "GAT+NAR (w/o Res)", NARDispatcher,
     OLD + r"\ablation_nagat_nores\model\gatnores.pth"),
]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def eval_forced(model, style, nu, nt):
    env = ForcedStyleEnv(style, n_uav=nu, n_task=nt, max_resource=10,
                         world_size=50, max_steps=2000, mask_mode="predictive")
    mk = []
    with torch.no_grad():
        for ep in range(EPISODES):
            obs, _ = env.reset(seed=10000 + ep)
            done, info, steps = False, {}, 0
            while not done and steps < 3000:
                mask = env.get_action_mask()
                po = numpy_dict_to_heterodata_cpu(obs).to(DEVICE)
                a = model.act(po, mask, deterministic=True)[0]
                obs, _, done, info = env.step(a, 0)
                steps += 1
            mk.append(float(info.get("makespan", 8000)))
    del env
    return float(np.mean(mk))


def main():
    print("== 参数量 ==", flush=True)
    models = {}
    for key, label, cls, ck in VARIANTS:
        m = cls(16, 20, 256, 11).to(DEVICE).eval()
        load_ckpt(m, ck)
        models[key] = (m, label, ck)
        print(f"  {label:24s} total={n_params(m)/1e6:5.2f}M "
              f"encoder={n_params(m.encoder)/1e6:5.2f}M", flush=True)

    out = {"params": {}, "main": {}, "layout": {}}
    for key, (m, label, ck) in models.items():
        out["params"][key] = {"total": n_params(m), "encoder": n_params(m.encoder)}

    # ── 1) 主协议（自然布局混合，同主表口径）──
    print("\n== 主协议评估 ==", flush=True)
    for key, (m, label, ck) in models.items():
        rows = run_quality(m, EPISODES, "predictive")
        out["main"][key] = {r["scale"]: round(r["makespan_mean"], 1) for r in rows}
        print(f"  [{label}] " + str(out["main"][key]), flush=True)
        with open("variant_results.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    # ── 2) 四布局强制评估（对齐 makespan_all）──
    print("\n== 四布局评估 ==", flush=True)
    for key, (m, label, ck) in models.items():
        out["layout"][key] = {}
        for style in ("uniform", "all_close", "all_far", "clustered"):
            out["layout"][key][style] = {}
            for nu, nt in EVAL_SCALES:
                v = eval_forced(m, style, nu, nt)
                out["layout"][key][style][f"{nu}U{nt}T"] = round(v, 1)
                print(f"  [{label}|{style:9s}] {nu}U{nt}T: {v}", flush=True)
        with open("variant_results.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done] variant_results.json", flush=True)


if __name__ == "__main__":
    main()
