import json
import os
import time

import numpy as np
import torch

from benchmark import DEVICE, load_ckpt, run_quality
from onestage import GCCNoResDispatcher
from eval_variants import AblationGCNDispatcher

EP = 100
NORES = r"C:\Users\admin\Desktop\paper2\0516\gcc-nores"
ABL = r"C:\Users\admin\Desktop\paper2\0516\gcc-abl"

TASKS = [
    ("gcc_nores_43", "gcc_nores", os.path.join(NORES, "model_gcc_nores_mask-predictive_seed43", "final_gcc_nores_mask-predictive_seed43.pth")),
    ("gcc_nores_123", "gcc_nores", os.path.join(NORES, "model_gcc_nores_mask-predictive_seed123", "final_gcc_nores_mask-predictive_seed123.pth")),
    ("gcc_abl_43", "gcc_abl", os.path.join(ABL, "model_gcc_abl_mask-predictive_seed43", "final_gcc_abl_mask-predictive_seed43.pth")),
    ("gcc_abl_123", "gcc_abl", os.path.join(ABL, "model_gcc_abl_mask-predictive_seed123", "final_gcc_abl_mask-predictive_seed123.pth")),
]

results = {}
for tag, enc_type, ckpt in TASKS:
    if not os.path.exists(ckpt):
        ckpts = sorted([f for f in os.listdir(os.path.dirname(ckpt)) if f.startswith("ckpt_")])
        if ckpts:
            ckpt = os.path.join(os.path.dirname(ckpt), ckpts[-1])
            print(f"[{tag}] final 不存在，用最新 ckpt: {os.path.basename(ckpt)}")
        else:
            print(f"[{tag}] 跳过（无 checkpoint）")
            continue

    if enc_type == "gcc_nores":
        m = GCCNoResDispatcher(16, 20, 256, 11).to(DEVICE).eval()
    else:
        m = AblationGCNDispatcher(16, 20, 256, 11).to(DEVICE).eval()

    load_ckpt(m, ckpt)
    rows = run_quality(m, EP, "predictive")
    results[tag] = {
        "scales": {r["scale"]: round(r["makespan_seed_mean"], 1) for r in rows},
        "layouts": {r["scale"]: {s: round(v, 1) if v else None for s, v in r["layouts"].items()} for r in rows},
    }
    print(f"[{tag}] {results[tag]['scales']}", flush=True)
    with open("new_abl_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

print("\n[done] new_abl_results.json")
