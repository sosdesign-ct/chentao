# HAG-DPPO

Code and result data for:

> **Learning-Based Spatio-Temporal Scheduling for Heterogeneous Multi-UAV
> Swarms with Precedence-Constrained Tasks** (ESWA-D-26-34814)

HAG-DPPO couples a GATv2 graph encoder, an autoregressive actor
P(u) P(t|u) P(r|u,t) with a learned resource-utilization head, a centralized
critic, and PPO, for heterogeneous multi-UAV scheduling over
recon -> delivery -> assess precedence chains. Tasks are withdrawn by an
aggregate resource-pool mask whenever the fleet's remaining capacity falls
below the residual demand of the chain ahead.

## Layout
- `code/` — training, environment, MILP, and evaluation scripts
  - `env0312.py` — scheduling environment (recon/delivery/assess chains;
    mask modes: `none`, `immediate`, `predictive` (energy-guard on by
    default), `predictive_eg` (alias), `predictive_noguard` (legacy),
    `random_extra`, `random_fixed`)
  - `train.py` — PPO training (`--encoder`, `--mask_mode`, `--seed`,
    `--mixed_stage`)
  - `onestage.py` — GATv2 encoder, AR actor, centralized critic, PPO
  - `AM.py` / `DHAGNN.py` / `gcc_attn.py` — baseline encoders
  - `mixed_stage_env.py`, `chain_env.py` — declarative stage-chain
    extensibility wrappers (zero-shot chain re-composition)
  - `test_env.py` / `test_env_legacy.py` — evaluation-scale environments
  - `milp/` — Gurobi MILP: instance construction, solving, MILP-RL replay
  - `eval/` — scripts reproducing the paper's tables and figures
- `results/` — JSON data behind the paper's tables and figures

## Setup
```bash
pip install -r requirements.txt
```

## Reproduce
```bash
# train:     python code/train.py --encoder gcc --mask_mode predictive --seed 42
# evaluate:  python code/eval/mask_rates_seq.py     (mask ablation)
#            python code/eval/eval_nar3.py          (component ablation)
#            python code/eval/eval_fig8_eg.py       (Fig. 8, energy guard)
#            python code/eval/eval_chain_zeroshot.py (stage-chain zero-shot)
# MILP:      python code/milp/grb_solve.py          (needs a Gurobi license)
```

## Trained models
The 21 final checkpoints (~490 MB total, largest 63 MB) are distributed as a
companion archive attached to this repository's GitHub Release. Unzip it into
the repository root so that checkpoints appear under `models/`:

- `models/ours/` — HAG-DPPO (GATv2 + AR + learned resource head), seeds 42/123/43
- `models/baselines/` — AM and DAHGNN, seeds 42/123/43
- `models/mask_ablation/` — immediate-mask (3 seeds) and no-mask variants
- `models/component_ablation/` — GCC-encoder, w/o-Res, GAT+NAR variants
  (seeds 123/43; the seed-42 runs of GAT+NAR and w/o-Res use the legacy
  test environment, see the paper's table footnote)
- `models/random_control/` — random-placement control (Sec. 5.7), iter 1350
- `models/scalability_eval/` — checkpoint used for Fig. 8 (energy-guard)

Checkpoints load with `benchmark.load_ckpt(model, path)`.

## Citation
If you find this code useful, please cite the paper above.
