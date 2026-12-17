# benchmark.py — 三方法统一基准：参数量 / 推理时延 / 推理质量 (+训练时间汇总)
# ============================================================
# 支持多种子：自动发现 ./runs/model_{enc}_mask-{mm}_seed{sd} 目录，
# 质量与训练时间跨种子聚合为 mean±std。
#
# 用法：
#   python benchmark.py                        # 参数量 + 推理时延（无需任何 checkpoint）
#   python benchmark.py --eval --episodes 10   # 质量评估（逐种子 checkpoint 跑完后聚合）
#   python benchmark.py --encoders gcc am      # 只测部分方法
#
# 输出：控制台 markdown 表 + benchmark_results.{json,md}
# ============================================================
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from onestage import DispatcherActorCritic, GCCNoResDispatcher
from DHAGNN import DHAGNNDispatcher
from AM import AMDispatcher
from gcc_attn import GCCAttnDispatcher
from train import batch_obs_list_to_device, numpy_dict_to_heterodata_cpu

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS = {"gcc": DispatcherActorCritic, "gcc_nores": GCCNoResDispatcher,
          "gcc_attn": GCCAttnDispatcher,
          "dhagnn": DHAGNNDispatcher, "am": AMDispatcher}

TIMING_SCALES = [(5, 10), (10, 30), (20, 50), (30, 60)]            # (n_uav, n_task) 推理时延
EVAL_SCALES = [(5, 5), (5, 10), (10, 30), (20, 50), (30, 75)]      # 质量评估（与 train.py 一致）


def random_obs_dict(nu, nt):
    """构造与 env.get_obs() 同构的随机观测（仅用于时延测量）。"""
    E = nu * (nt + 1)
    src = np.arange(E) % nu
    dst = np.arange(E) % (nt + 1)
    return {
        "uav_x": np.random.randn(nu, 16).astype(np.float32),
        "task_x": np.random.randn(nt + 1, 20).astype(np.float32),
        "u2t_edges": np.vstack([src, dst]).astype(np.int64),
        "t2u_edges": np.vstack([dst, src]).astype(np.int64),
        "edge_attrs": np.random.randn(E, 8).astype(np.float32),
    }


def random_masks(nu, nt):
    pair = np.ones((nu, nt + 1), dtype=bool)
    resource = np.zeros((nu, nt + 1, 11), dtype=bool)
    resource[:, :, 0] = True
    resource[:, :, 1] = True
    return {"pair": pair, "resource": resource}


def time_ms(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.mean(ts)), float(np.std(ts))


def find_model_dirs(root, name):
    """发现某方法的所有 run 目录（多种子 + 兼容旧的 model_{name} 目录）。"""
    dirs = sorted(glob.glob(os.path.join(root, f"model_{name}_mask-*")))
    legacy = os.path.join(root, f"model_{name}")
    if os.path.isdir(legacy) and legacy not in dirs:
        dirs.append(legacy)
    return dirs


def find_ckpt(model_dir):
    """按 final > best > 最新 checkpoint 的优先级找权重文件。"""
    if not os.path.isdir(model_dir):
        return None
    finals = glob.glob(os.path.join(model_dir, "final_*.pth")) + \
             [os.path.join(model_dir, "ppo_gnn_final.pth")]
    finals = [f for f in finals if os.path.exists(f)]
    if finals:
        return finals[0]
    bests = sorted(glob.glob(os.path.join(model_dir, "best_model_mksp_*.pt")))
    if bests:
        return bests[-1]
    iters = glob.glob(os.path.join(model_dir, "ckpt_*_iter_*.pth")) + \
            glob.glob(os.path.join(model_dir, "checkpoint_iter_*.pth"))
    if iters:
        def iter_of(p):
            return int(p.rsplit("_", 1)[1].split(".")[0])
        return max(iters, key=iter_of)
    return None


def load_ckpt(model, path):
    try:
        sd = torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:  # 旧版 torch 无 weights_only 参数
        sd = torch.load(path, map_location=DEVICE)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd)


def run_quality(model, episodes, mask_mode):
    """确定性策略在 TestEnv 上跑完整回合（单 seed）。
    均衡协议（episode_count=ep）下同时按布局分桶：每 100 回合含四布局各 25 个。"""
    from test_env import TestEnv
    rows = []
    for nu, nt in EVAL_SCALES:
        env = TestEnv(n_uav=nu, n_task=nt, max_resource=10,
                      world_size=50, max_steps=2000, mask_mode=mask_mode)
        per_ep = {"makespan": [], "feasible": [], "timeout": [], "deadlock": [], "crash": []}
        per_style = {s: [] for s in ("uniform", "all_close", "all_far", "clustered")}
        for ep in range(episodes):
            # episode_count=ep：布局按 ep%4 轮换 -> 100 回合 = 四布局均衡 25/25/25/25
            obs, _ = env.reset(seed=10000 + ep, episode_count=ep)
            done, info, steps = False, {}, 0
            while not done and steps < 5000:
                mask = env.get_action_mask()
                pyg_obs = numpy_dict_to_heterodata_cpu(obs).to(DEVICE)
                action = model.act(pyg_obs, mask, deterministic=True)[0]
                obs, _, done, info = env.step(action, 0)
                steps += 1
            mk = float(info.get("makespan", 8000))
            per_ep["makespan"].append(mk)
            per_ep["feasible"].append(int(info.get("feasible", False)))
            per_ep["timeout"].append(int(info.get("timeout", False)))
            per_ep["deadlock"].append(int(info.get("deadlock", False)))
            per_ep["crash"].append(int(info.get("crash", False)))
            per_style[getattr(env, "current_style", "uniform")].append(mk)
        rows.append({
            "scale": f"{nu}U{nt}T",
            "makespan_seed_mean": float(np.mean(per_ep["makespan"])),
            "feasible": float(np.mean(per_ep["feasible"])),
            "timeout": float(np.mean(per_ep["timeout"])),
            "deadlock": float(np.mean(per_ep["deadlock"])),
            "crash": float(np.mean(per_ep["crash"])),
            "layouts": {s: (float(np.mean(v)) if v else None)
                        for s, v in per_style.items()},
        })
        del env
    return rows


def aggregate_quality(seed_rows):
    """跨种子聚合：makespan 报 seed 间 mean±std，比率类报均值。"""
    agg = []
    for i, scale in enumerate(EVAL_SCALES):
        label = f"{scale[0]}U{scale[1]}T"
        ms = [r[i]["makespan_seed_mean"] for r in seed_rows]
        agg.append({
            "scale": label,
            "makespan_mean": round(float(np.mean(ms)), 1),
            "makespan_std": round(float(np.std(ms)), 1),
            "feasible": round(float(np.mean([r[i]["feasible"] for r in seed_rows])), 2),
            "timeout": round(float(np.mean([r[i]["timeout"] for r in seed_rows])), 2),
            "deadlock": round(float(np.mean([r[i]["deadlock"] for r in seed_rows])), 2),
            "crash": round(float(np.mean([r[i]["crash"] for r in seed_rows])), 2),
        })
    return agg


def render_tables(results):
    lines = [f"# Benchmark（device: {results['device']}, torch {results['torch']}）", ""]

    timing_keys = []
    for m in results["methods"].values():
        for k in m.get("timing", {}):
            if k not in timing_keys:
                timing_keys.append(k)

    lines.append("## 效率对照（参数量 / 推理时延 / 训练时间）")
    lines.append("")
    header = ["method", "seeds", "enc params", "total params"] + \
             [k.replace("act_", "").replace("_ms", " (ms)") for k in timing_keys] + \
             ["train time"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for name, m in results["methods"].items():
        ts = m.get("train_summary_agg")
        if ts:
            train_t = (f"{ts['mean_total_h']:.2f}±{ts['std_total_h']:.2f}h "
                       f"({ts['n']} seeds, {ts['iters']} iters)")
        else:
            train_t = "-"
        cells = [name, str(m.get("n_seeds", 0)),
                 f"{m['encoder_params']/1e6:.2f}M", f"{m['total_params']/1e6:.2f}M"]
        cells += [f"{m['timing'][k]:.2f}" if k in m.get("timing", {}) else "-" for k in timing_keys]
        cells.append(train_t)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    if any("quality" in m for m in results["methods"].values()):
        lines.append("## 推理质量（确定性策略，完整回合，跨种子 mean±std）")
        lines.append("")
        lines.append("| method | scale | makespan | feasible | timeout | deadlock | crash |")
        lines.append("|-------|-------|----------|----------|---------|----------|-------|")
        for name, m in results["methods"].items():
            for q in m.get("quality", []):
                lines.append(
                    f"| {name} | {q['scale']} | {q['makespan_mean']:.1f}±{q['makespan_std']:.1f} "
                    f"| {q['feasible']:.2f} | {q['timeout']:.2f} | {q['deadlock']:.2f} | {q['crash']:.2f} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["gcc", "gcc_attn", "dhagnn", "am"],
                    choices=list(MODELS))
    ap.add_argument("--eval", action="store_true",
                    help="跑质量评估（逐种子 checkpoint，跨种子聚合；无目录则跳过）")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--ckpt_root", default="./0917")
    ap.add_argument("--mask_mode", default="predictive")
    ap.add_argument("--timing_iters", type=int, default=100)
    ap.add_argument("--out_prefix", default="benchmark_results")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    device_name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu"
    results = {"device": device_name, "torch": torch.__version__, "methods": {}}

    for name in args.encoders:
        model = MODELS[name](16, 20, 256, 11).to(DEVICE).eval()
        enc_p = sum(p.numel() for p in model.encoder.parameters())
        tot_p = sum(p.numel() for p in model.parameters())

        dirs = find_model_dirs(args.ckpt_root, name)
        row = {"encoder_params": enc_p, "total_params": tot_p,
               "n_seeds": len(dirs), "seed_dirs": [os.path.basename(d) for d in dirs],
               "timing": {}}

        # ── 推理时延（由架构决定，与权重/种子无关）──
        with torch.no_grad():
            for nu, nt in TIMING_SCALES:
                obs = numpy_dict_to_heterodata_cpu(random_obs_dict(nu, nt)).to(DEVICE)
                m = random_masks(nu, nt)
                mu, _ = time_ms(lambda: model.act(obs, m, deterministic=True),
                                warmup=10, iters=args.timing_iters)
                row["timing"][f"act_{nu}U{nt}T_ms"] = round(mu, 2)

            nu, nt = TIMING_SCALES[-1]
            batch_obs = batch_obs_list_to_device(
                [random_obs_dict(nu, nt) for _ in range(16)], DEVICE)
            masks = [random_masks(nu, nt) for _ in range(16)]
            mu, _ = time_ms(lambda: model.act_batch(batch_obs, masks, deterministic=False),
                            warmup=5, iters=max(args.timing_iters // 4, 10))
            row["timing"][f"act_batch16_{nu}U{nt}T_ms"] = round(mu, 2)

            # ── 质量：逐种子加载 checkpoint 跑评估，再跨种子聚合 ──
            if args.eval:
                seed_rows = []
                for d in dirs:
                    ckpt = find_ckpt(d)
                    if ckpt is None:
                        print(f"[skip] {name}/{os.path.basename(d)}: 无 checkpoint")
                        continue
                    load_ckpt(model, ckpt)
                    print(f"[eval] {name} <- {os.path.basename(ckpt)}")
                    seed_rows.append(run_quality(model, args.episodes, args.mask_mode))
                if seed_rows:
                    row["quality"] = aggregate_quality(seed_rows)
                elif dirs:
                    print(f"[skip] {name}: 所有目录均无可用 checkpoint")

        # ── 训练时间：汇总各种子 train_summary.json ──
        tss = []
        for d in dirs:
            ts_path = os.path.join(d, "train_summary.json")
            if os.path.exists(ts_path):
                with open(ts_path, encoding="utf-8") as f:
                    tss.append(json.load(f))
        if tss:
            hours = [t["total_train_time_s"] / 3600 for t in tss]
            row["train_summary_agg"] = {
                "n": len(tss),
                "mean_total_h": round(float(np.mean(hours)), 2),
                "std_total_h": round(float(np.std(hours)), 2),
                "iters": [t["iters_completed"] for t in tss],
            }

        results["methods"][name] = row
        print(f"[done] {name}")

    md = render_tables(results)
    print("\n" + md)
    with open(args.out_prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    with open(args.out_prefix + ".md", "w", encoding="utf-8") as f:
        f.write(md)
    print(f"结果已保存: {args.out_prefix}.md / {args.out_prefix}.json")


if __name__ == "__main__":
    main()
