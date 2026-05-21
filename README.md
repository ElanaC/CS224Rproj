# Forced Grounding

**Diagnosing and repairing language neglect in imitation-learned robot policies via RL**

CS224R final project — Elana Chen, Hayden Kwan, William Rose

A simulated reach-over manipulation task where a Panda arm must pick up a **target block** identified by natural language (e.g. “pick up the red block”) while reaching past a **distractor block** placed closer to the robot. Vision-only policies fail by grabbing the near object; language-conditioned policies and SAC fine-tuning with compliance penalties are compared to test whether RL restores grounding.

See [Project_Proposal.md](Project_Proposal.md) for research questions, related work, and evaluation plan.

---

## Quick start

### 1. Environment

```bash
cd CS224R_Final_Proj
conda create -n cs224r-final-proj python=3.12 -y   # or use your existing env
conda activate cs224r-final-proj
pip install -r requirements.txt
```

### 2. Visualize the reach-over scene

Fastest option (no CLIP, MuJoCo viewer):

```bash
python scripts/view_env.py
```

**Watch BC policies A and B** (loads `checkpoints/cond_a_bc.pt` and `cond_b_bc.pt`):

```bash
python scripts/view_bc.py --condition both --delay 0.03
python scripts/view_bc.py --condition a   # vision-only
python scripts/view_bc.py --condition b   # vision+language
```

Full pipeline smoke test (CLIP embeddings + optional SAC rewards):

```bash
python test.py --render
python test.py --render --reward-mode none
```

### 3. Verify core environment setup

```bash
python scripts/verify_phase0.py
```

---

## Experimental conditions

| Condition | Input | Training | Role |
|-----------|--------|----------|------|
| **A** | 512-dim CLIP vision only | Behavior cloning (BC) | Vision-only baseline |
| **B** | 1024-dim vision + language | BC | Language-conditioned baseline |
| **C** | 1024-dim vision + language | SAC fine-tune from B | RL repair with +1 / −1 rewards |

**Rewards (Condition C):** +1.0 when the target is lifted; −1.0 when the distractor is lifted; episode terminates on either event.

---

## Training pipeline

Run from the **repository root** so imports resolve correctly.

### Collect expert demonstrations (scripted oracle)

```bash
python scripts/collect_demos.py --n-episodes 200 --out-dir data/expert_demos
```

Episodes are saved as HDF5 under `data/expert_demos/`. Splits and color pairs are defined in [configs/splits.yaml](configs/splits.yaml).

### Behavior cloning (Conditions A & B)

```bash
python train_bc.py --demo-dir data/expert_demos --out-dir checkpoints
```

Outputs: `checkpoints/cond_a_bc.pt`, `checkpoints/cond_b_bc.pt`

### SAC fine-tuning (Condition C)

```bash
python train_sac.py --bc-checkpoint checkpoints/cond_b_bc.pt --out-dir checkpoints/cond_c_sac
```

Checkpoints every 50k steps (configurable in [configs/default.yaml](configs/default.yaml)).

### Evaluation and analysis

```bash
python eval/rollout.py --condition all --n-episodes 50
python eval/rollout.py --condition all --novel          # held-out color pairs
python analysis/compare_ab.py --n-episodes 50
python analysis/cka_trajectory.py --sac-dir checkpoints/cond_c_sac
```

Results are written under `results/`.

---

## Rendering

| Script | Renders? | Notes |
|--------|----------|--------|
| `scripts/view_env.py` | Yes (default) | Raw robosuite env; use `--no-render` for headless |
| `test.py --render` | Yes | Uses `renderer="mujoco"` (works on macOS) |
| Training / eval scripts | No | Offscreen camera for CLIP only |

On macOS, prefer `mujoco` rendering over `mjviewer` (the factory sets this when `render=True`).

---

## Repository layout

```
CS224R_Final_Proj/
├── reach_over_env.py      # Robosuite reach-over task (color randomization, lift checks)
├── env_factory.py         # Central env builder (raw / vision / vision+lang / SAC reward)
├── clip_encoder.py        # Frozen CLIP ViT-B/32 encoders
├── env_utils.py           # Unwrap helpers for nested gym wrappers
├── wrappers/              # VisionOnly, VisionLanguage, SACReward
├── experts/               # Scripted oracle for demo collection
├── models/policy_mlp.py   # BC policy MLP (512→256→7)
├── policies/              # SB3 SAC policy init from BC
├── data/demo_dataset.py   # HDF5 → PyTorch dataset for BC
├── scripts/
│   ├── view_env.py        # Visualize simulation
│   ├── collect_demos.py   # Expert data collection
│   └── verify_phase0.py   # Env/wrapper sanity checks
├── train_bc.py
├── train_sac.py
├── eval/rollout.py
├── analysis/              # A vs B plots, CKA trajectory
├── configs/               # Hyperparameters and train/val/novel splits
└── Project_Proposal.md
```

---

## Technical summary

- **Simulator:** [robosuite](https://robosuite.ai/) (Panda, `agentview` camera, 256×256 RGB)
- **Perception:** Frozen OpenAI CLIP ViT-B/32 → 512-dim `z_vis` and `z_lang`
- **Policy:** MLP with hidden sizes 512 and 256, 7-dim actions (6 pose deltas + gripper)
- **Layout:** Distractor at `y ∈ [-0.15, -0.10]`, target at `y ∈ [-0.35, -0.30]` (reach-over)
- **RL:** [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) SAC, initialized from Condition B

---

## Configuration

- [configs/default.yaml](configs/default.yaml) — BC / SAC / eval hyperparameters  
- [configs/splits.yaml](configs/splits.yaml) — Train, validation, and novel color pairs  

---

## Team responsibilities

| Member | Focus |
|--------|--------|
| Elana Chen | Dataset collection, environment, Condition A BC |
| Hayden Kwan | Condition B BC, language compliance metric, A vs B analysis |
| William Rose | Condition C SAC, penalty rewards, CKA analysis |

---

## Troubleshooting

**`ModuleNotFoundError: env_factory`** — Run scripts from the repo root, or use the provided scripts under `scripts/` (they add the project root to `sys.path`).

**`ModuleNotFoundError: gym`** — `pip install "gym<0.26"` in your active conda env.

**Oracle / demo collection fails on gripper position** — Ensure you have the latest `reach_over_env.py` (`get_gripper_position` supports robosuite’s dict-style `eef_site_id`).

**Slow first run** — CLIP and MuJoCo load on first import; `view_env.py` skips CLIP for faster visualization.
