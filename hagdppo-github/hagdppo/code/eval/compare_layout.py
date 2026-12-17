# compare_layout.py — 新四分布评估 vs 旧 makespan_all "Ours" 行 的逐格一致性核对
import json

OLD = {  # tab:makespan_all 中 GAT+AR+Res (Ours) 行
    "5U5T":  {"uniform": 365.2, "all_close": 285.1, "all_far": 370.8, "clustered": 345.3},
    "5U10T": {"uniform": 675.8, "all_close": 495.2, "all_far": 680.5, "clustered": 620.1},
    "10U30T": {"uniform": 980.5, "all_close": 760.3, "all_far": 1015.6, "clustered": 910.4},
    "20U50T": {"uniform": 1025.4, "all_close": 810.2, "all_far": 1085.6, "clustered": 945.3},
    "30U75T": {"uniform": 965.8, "all_close": 670.2, "all_far": 995.3, "clustered": 810.5},
}

new = json.load(open("layout_eval.json", encoding="utf-8"))

print(f"{'Scale':8s} {'Layout':10s} {'old':>8s} {'new':>8s} {'diff%':>7s}")
diffs = []
for scale, layouts in OLD.items():
    for style, old_v in layouts.items():
        new_v = new[style][scale]["mean"]
        d = (new_v - old_v) / old_v * 100
        diffs.append(d)
        flag = "OK" if abs(d) <= 5 else "DIFF"
        print(f"{scale:8s} {style:10s} {old_v:8.1f} {new_v:8.1f} {d:+6.1f}% {flag}")

import numpy as np
print(f"\n一致性（|diff|<=5% 视为一致）: {sum(1 for d in diffs if abs(d) <= 5)}/{len(diffs)} 格")
print(f"平均偏差: {np.mean(diffs):+.1f}% | 最大偏差: {max(diffs, key=abs):+.1f}%")
print("\n按规模的平均偏差:")
for scale in OLD:
    ds = [(new[s][scale]["mean"] - OLD[scale][s]) / OLD[scale][s] * 100 for s in OLD[scale]]
    print(f"  {scale:8s}: {np.mean(ds):+.1f}%")
