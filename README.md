# Forced Grounding

**Diagnosing and repairing language neglect in imitation-learned robot policies via RL**

CS224R final project — Elana Chen, Hayden Kwan, William Rose

A simulated reach-over manipulation task where a Panda arm must pick up a **target block** identified by natural language (e.g. “pick up the red block”) while reaching past a **distractor block** placed closer to the robot. Vision-only policies fail by grabbing the near object; language-conditioned policies and SAC fine-tuning with compliance penalties are compared to test whether RL restores grounding.

See [Project_Proposal.md](Project_Proposal.md) for research questions, related work, and evaluation plan.

---

## Setup

```bash
cd CS224R_Final_Proj
conda activate cs224r          # or your env with Python 3.10+
python -m pip install -r requirements.txt
```

Use `python -m pip` (not bare `pip`) so packages install into the active conda env.

---

## Repository layout

Run from the **repository root**. Stages are top-level folders in pipeline order:

| Step | Folder | Contents |
|------|--------|----------|
| 1 | `env/` | Robosuite task, CLIP, wrappers (`python -m env.verify`) |
| 2 | `data/` | Expert collection → `expert_demos/*.h5` (`python -m data.verify`) |
| 3 | `policy/` | MLP + BC training |
| 4 | `condition_a/` | Vision-only BC |
| 5 | `condition_b/` | Vision + language BC |
| 6 | `condition_c/` | SAC fine-tune |
| 7 | `eval/` | Rollouts, A vs B, CKA |

Shared config and outputs: `configs/`, `checkpoints/`, `results/`.

---

## Quick start (visualization)

```bash
# MuJoCo scene (random actions, no CLIP)
python -m env.view

# Expert oracle performing the task
python -m env.test_oracle --render --delay 0.03

# Saved expert demos (frame slideshow)
python -m data.view_demos --list
python -m data.view_demos --episode 0 --mode frames

# Live replay of a demo in sim
python -m data.view_demos --episode 0 --mode live

# Trained BC policies (needs CLIP + checkpoints)
python -m eval.view_policies --condition both --delay 0.03
```

---

## Full experiment pipeline

### 2 — Data collection (run once; do not re-collect)

Scripted oracle, ~200 episodes, saved to HDF5 under `data/expert_demos/`:

- **Per step:** `agentview` camera frame (256×256), 7-dim action  
- **Per episode:** instruction `"pick up the {color} block"` from scene metadata (`env/reach_over_env.py`)  
- **Do not re-run** `data.collect` after this — BC/SAC train from the frozen HDF5

```bash
# One-time collection (skip if data/expert_demos/ already has 200 episodes)
python -m data.collect --n-episodes 200 --out-dir data/expert_demos

python -m data.verify --skip-clip   # Step 2 sign-off (HDF5 only)
```

Color splits: [configs/splits.yaml](configs/splits.yaml). Episodes are ~130–140 steps each (~27k transitions total), not exactly 100.

### 1 — Environment & CLIP (already done if `env.verify` passes)

```bash
python -m env.verify
python -m env.smoke_test --render
```

### 3 — Policy: behavior cloning (A + B)

**Local (CPU/GPU):**

```bash
python -m policy.train_bc --demo-dir data/expert_demos --out-dir checkpoints --epochs 80
```

**Modal (80 epochs, A + B in parallel on two GPUs, live tqdm in terminal):**

```bash
pip install modal
modal setup   # once: browser auth + link workspace
modal run modal_train_bc.py
```

Checkpoints land in `checkpoints/` automatically. Detached run + tail logs: `modal run --detach modal_train_bc.py` then `modal app logs cs224r-bc-train`. Faster GPU: `MODAL_GPU=A10 modal run modal_train_bc.py`.

Writes `checkpoints/cond_a_bc.pt` and `checkpoints/cond_b_bc.pt`.

Or train separately:

```bash
python -m condition_a.train
python -m condition_b.train
```

### 4–6 — Conditions A / B / C

Conditions A and B are produced by `policy.train_bc` above. Condition C:

```bash
python -m condition_c.train --bc-checkpoint checkpoints/cond_b_bc.pt --out-dir checkpoints/cond_c_sac
```

SAC checkpoints every 50k steps ([configs/default.yaml](configs/default.yaml)). Quick smoke: `--config configs/quick.yaml`.

### 7 — Eval & analysis

```bash
python -m eval.rollout --condition all --n-episodes 50
python -m eval.rollout --condition all --novel
python -m eval.compare_ab --n-episodes 50
python -m eval.cka_trajectory --sac-dir checkpoints/cond_c_sac
```

Results go to `results/`.

---

## Experimental conditions

| Condition | Input | Training | Role |
|-----------|--------|----------|------|
| **A** | 512-dim CLIP vision only | BC | Vision-only baseline |
| **B** | 1024-dim vision + language | BC | Language-conditioned baseline |
| **C** | 1024-dim vision + language | SAC from B | RL repair (+1 target lift, −1 distractor lift) |

---

## Rendering

| Command | Renders? | Notes |
|---------|----------|--------|
| `python -m env.view` | Yes (default) | Raw robosuite; `--no-render` for headless |
| `python -m env.smoke_test --render` | Yes | CLIP + wrappers smoke test |
| `python -m eval.view_policies` | Yes | BC policies A / B |
| Training & eval | No | Offscreen camera for CLIP only |

On macOS, live viewing uses `renderer="mujoco"` (set in `env/factory.py` when `render=True`).

---

## Technical summary

- **Simulator:** [robosuite](https://robosuite.ai/) — Panda, `agentview` 256×256 RGB
- **Perception:** Frozen CLIP ViT-B/32 → 512-dim `z_vis`, 512-dim `z_lang`
- **Policy:** MLP 512→256→7 (6 pose deltas + gripper)
- **Layout:** Distractor `y ∈ [-0.15, -0.10]`, target `y ∈ [-0.35, -0.30]`
- **RL:** [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) SAC, actor init from Condition B

---

## Configuration

- [configs/default.yaml](configs/default.yaml) — BC / SAC / eval hyperparameters
- [configs/splits.yaml](configs/splits.yaml) — Train, val, and novel color pairs
- [configs/quick.yaml](configs/quick.yaml) — Short SAC/BC run for smoke tests

---

## Team responsibilities

| Member | Focus |
|--------|--------|
| Elana Chen | Dataset collection, environment, Condition A BC |
| Hayden Kwan | Condition B BC, language compliance metric, A vs B analysis |
| William Rose | Condition C SAC, penalty rewards, CKA analysis |

---

## Troubleshooting

**`ModuleNotFoundError`** — Run commands from the repo root with `python -m package.module`.

**`ModuleNotFoundError: gym`** — `python -m pip install "gym<0.26"`.

**`ModuleNotFoundError: clip`** — `python -m pip install git+https://github.com/openai/CLIP.git` (needed for BC, eval, and `env.verify`).

**Oracle / demo collection fails** — Check `env/reach_over_env.py` (`get_gripper_position` handles dict-style `eef_site_id`).

**Slow first run** — CLIP and MuJoCo load on first import; `env.view` and `data.view_demos --mode frames` avoid loading CLIP when possible.
