# layout_eval.py — seed-42 主模型在四个空间分布上分别评估（对齐 makespan_all 口径）
# 做法：强制 _generate_positions 使用指定布局（其余随机性完全不变，同 seeds 10000+），
#       每布局 × 每规模 100 回合，确定性策略。
# 输出：layout_eval.json + layout_eval.md（5 规模 × 4 布局的 makespan 表）
import json

import numpy as np
import torch

from benchmark import MODELS, DEVICE, EVAL_SCALES, load_ckpt
from test_env import TestEnv
from train import numpy_dict_to_heterodata_cpu

CKPT = "eval_cache/final_ckpts/gcc_predictive_seed42.pth"
STYLES = [("uniform", "Uniform"), ("all_close", "All Close"),
          ("all_far", "All Far"), ("clustered", "Clustered")]
EPISODES = 100


class ForcedStyleEnv(TestEnv):
    """强制实例布局的评估环境：忽略随机抽取的 style，固定用指定布局生成任务位置。"""

    def __init__(self, style, **kw):
        super().__init__(**kw)
        self._forced_style = style

    def _generate_positions(self, style):
        return super()._generate_positions(self._forced_style)


def eval_layout(model, style, nu, nt):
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
    return round(float(np.mean(mk)), 1), round(float(np.std(mk)), 1)


def main():
    model = MODELS["gcc"](16, 20, 256, 11).to(DEVICE).eval()
    load_ckpt(model, CKPT)
    print(f"[model] gcc full, seed42 <- {CKPT}", flush=True)

    results = {}
    for style, label in STYLES:
        results[style] = {}
        for nu, nt in EVAL_SCALES:
            mean, std = eval_layout(model, style, nu, nt)
            results[style][f"{nu}U{nt}T"] = {"mean": mean, "std": std}
            print(f"[{label:10s}] {nu}U{nt}T: {mean}±{std}", flush=True)

    with open("layout_eval.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    lines = ["## Ours (GCC, seed42) per-layout makespan (100 episodes, deterministic)",
             "", "| Scale | Uniform | All Close | All Far | Clustered | Avg |",
             "|---|---|---|---|---|---|"]
    for nu, nt in EVAL_SCALES:
        key = f"{nu}U{nt}T"
        vals = [results[s][key]["mean"] for s, _ in STYLES]
        lines.append(f"| {key} | " + " | ".join(f"{v}" for v in vals)
                     + f" | {np.mean(vals):.1f} |")
    with open("layout_eval.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("[done] layout_eval.json / layout_eval.md", flush=True)


if __name__ == "__main__":
    main()
