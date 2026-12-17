# Expert-Guided TD3 for UAV Stealth Penetration

Reinforcement learning framework for low-observable UAV penetration through a layered
radar air-defense network. The agent learns to exploit anisotropic RCS (flying nose-on
to fire-control radars), manage lock/unlock events, and reach the goal inside a dynamic
corridor — using only partial, onboard observations (13-dim ownstate + 32×4 RWR slots).

## Environment

`environment.py` implements the penetration scenario:

- **Layered IADS**: S/M/L radars with different waveforms and engagement envelopes
  (up to 45 radars in the full layout).
- **Anisotropic RCS**: ellipsoid scattering model with aspect/elevation/roll dependence;
  Swerling-I fluctuation on detection.
- **15-3 tracking probability chain**: single-frame detection probability is mapped to a
  lookahead tracking probability via a consecutive-miss-tolerance Markov chain
  (l = 3 misses, k = 15 lookahead steps).
- **Lock hysteresis state machine**: acquire at Pd ≥ 0.85, release after 3 frames below
  Pd < 0.60, engage after 40 locked frames.
- **Actuator lag**: first-order command filter (α = 0.4) to suppress bang-bang chattering.
- **IADS cross-layer guidance**: early-warning (L/M) layers enhance fire-control (S)
  tracking, which can be disabled for ablation.

## Method

`agent_td3.py` — TD3 with:

- **Dual-pathway actor**: reactive pathway ⊕ GRU memory pathway (128-dim, 8-frame RWR
  sliding window) fused through a zero-initialized residual gate.
- **Cross-attention radar encoder**: 32 RWR slots as key/value, ownstate as query,
  plus a virtual radar token.
- **Bilinear Q head**: q = W1·f + W2·(f⊙a) + W3·a.

Expert guidance in `train.py`:

- **Demo seeding** (DQfD-style): expert trajectories from an analytical teacher
  (rule-based, uses privileged global state) pre-fill the replay buffer.
- **Teacher mixing** (DAgger-style): a fraction of environment actions are replaced by
  teacher actions with probability annealed during training.
- **Behavior-cloning auxiliary loss** with a kickstart phase and curriculum-aware λ.
- **Curriculum** over radar layouts (2S → 3S → 4S → mixed L/M/S stages).

## Repository layout

| File | Description |
|---|---|
| `environment.py` | Penetration environment (RCS, detection, tracking chain, rewards) |
| `agent_td3.py` | TD3 agent: dual-pathway actor, cross-attention encoder, GRU memory |
| `train.py` | Training loop: curriculum, expert guidance, BC loss, fixed-seed eval |
| `agent_ddpg.py` / `agent_sac.py` / `agent_ppo.py` | DDPG / SAC / PPO baselines (same encoders) |
| `td3.py` | Plain MLP-TD3 baseline (no attention, no GRU) |
| `replay_buffers.py` | Uniform / PER replay buffers |
| `normalization.py` | State normalizers (piecewise-norm, corridor margins) |
| `logger.py` | SwanLab (optional) + TensorBoard logging |
| `run_everything.py` | Ablation matrix launcher (sequential/parallel subprocess runs) |
| `compare_runs.py` | Compare convergence curves across runs from TB event files |
| `evaluate.py` | Checkpoint evaluation: N seeds × 5 difficulties, auto architecture inference |

## Install

```bash
pip install -r requirements.txt
```

## Usage

Train the full method:

```bash
python train.py --algo TD3 --seed 42
```

Ablation flags:

```bash
python train.py --no-teacher        # disable all expert channels (demos + mixing + BC)
python train.py --no-bc             # disable only the BC auxiliary loss
python train.py --no-curriculum     # train on the mixed-layout stage from the start
python train.py --no-iads-kill      # disable IADS cross-layer guidance
python train.py --no-att            # remove cross-attention encoder
python train.py --no-gru            # remove GRU memory pathway
python train.py --algo SAC | DDPG | PPO | MLP   # switch base algorithm
```

Run the full ablation matrix (see `run_everything.py` for arm definitions):

```bash
python run_everything.py
```

Evaluate a checkpoint (architecture is inferred from the state dict):

```bash
python evaluate.py --ckpt results/run/models/best_model.pth --seeds 30 --out battery.json
```

Compare training curves:

```bash
python compare_runs.py --results-dir results
```

## Results

Success rate (%) over 5 seeds × 5 difficulties × 30 evaluation episodes per cell
(checkpoints selected by fixed-seed evaluation every 100k steps):

| Method | Overall | 2S | 3S | 4S | 1L1M4S | 2L2M4S |
|---|---|---|---|---|---|---|
| **TD3 (full)** | **95.6 ± 5.7** | 90.7 | 92.0 | 96.7 | 99.3 | 99.3 |
| – curriculum | 95.8 ± 4.0 | 91.7 | 100 | 99.2 | 95.8 | 92.5 |
| – attention | 89.9 ± 9.1 | 76.7 | 90.7 | 94.0 | 94.0 | 94.0 |
| – IADS guidance | 81.8 ± 7.1 | 83.3 | 92.5 | 90.0 | 65.8 | 77.5 |
| – GRU memory | 75.2 ± 16.5 | 72.0 | 86.0 | 81.3 | 58.7 | 78.0 |
| – BC loss | 73.7 ± 13.6 | 72.0 | 79.3 | 82.0 | 60.7 | 74.7 |
| – attention – GRU | 61.0 ± 17.0 | 36.7 | 66.7 | 71.7 | 73.3 | 56.7 |
| – teacher (all channels) | 34.5 ± 9.9 | 49.3 | 55.3 | 55.3 | 4.7 | 8.0 |
| SAC (same guidance) | 89.3 ± 8.0 | 80.0 | 99.2 | 94.2 | 83.3 | 90.0 |
| DDPG (same guidance) | 85.5 ± 14.7 | 72.5 | 78.3 | 90.0 | 91.7 | 95.0 |

Difficulty levels: `2S/3S/4S` = pure fire-control layer with 2/3/4 radars;
`1L1M4S`, `2L2M4S` = mixed early-warning + fire-control layouts.

## License

MIT — see [LICENSE](LICENSE).
