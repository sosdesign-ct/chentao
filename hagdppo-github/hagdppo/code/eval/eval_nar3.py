import json
import os

import torch

from benchmark import DEVICE, load_ckpt, run_quality
from eval_variants import AblationGCNDispatcher, NARDispatcher

EP = 100
BASE = r"C:\Users\admin\Desktop\paper2\0516"

TASKS = [
    ("nar_43", "nar", os.path.join(BASE, r"nar\model_nar_mask-predictive_seed43\final_nar_mask-predictive_seed43.pth")),
    ("nar_123", "nar", os.path.join(BASE, r"nar\model_nar_mask-predictive_seed123\final_nar_mask-predictive_seed123.pth")),
    ("gcc_abl_123", "gcc_abl", os.path.join(BASE, r"gcc-abl\model_gcc_abl_mask-predictive_seed123\ckpt_gcc_abl_seed123_iter_1950.pth")),
]

results = {}
for tag, enc_type, ckpt in TASKS:
    assert os.path.exists(ckpt), ckpt

    if enc_type == "nar":
        m = NARDispatcher(16, 20, 256, 11).to(DEVICE).eval()
    else:
        m = AblationGCNDispatcher(16, 20, 256, 11).to(DEVICE).eval()

    load_ckpt(m, ckpt)
    rows = run_quality(m, EP, "predictive")
    results[tag] = {
        "scales": {r["scale"]: round(r["makespan_seed_mean"], 1) for r in rows},
        "layouts": {r["scale"]: {s: round(v, 1) if v else None for s, v in r["layouts"].items()} for r in rows},
        "feasible": {r["scale"]: round(r["feasible"], 3) for r in rows},
    }
    print(f"[{tag}] {results[tag]['scales']}", flush=True)
    print(f"        feas: {results[tag]['feasible']}", flush=True)
    with open("nar_abl123_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

print("\n[done] nar_abl123_results.json")
