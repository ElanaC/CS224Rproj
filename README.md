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

## Full experiment pipeline (v2 — random layout)

### Step 1 — Revise environment & data

Target and distractor **swap near/far slots each episode** (50/50). Oracle reach-over only when target is far. **Re-collect** — old demos used fixed far=target.

```bash
python -m env.verify
python -m data.collect --n-episodes 200 --out-dir data/expert_demos --only-successful --replace
python -m data.verify --skip-clip
```

`--replace` deletes old `data/expert_demos/` before saving. Each HDF5 has `target_is_far`.

### Step 2 — Re-run BC (A + B)

```bash
# Local — overwrites checkpoints/cond_a_bc.pt, cond_b_bc.pt and data/train_bc_log.txt
python -m policy.train_bc --demo-dir data/expert_demos --out-dir checkpoints --epochs 80 --replace

# Modal — downloads with --force into checkpoints/
modal run modal_train_bc.py
```

BC saves **best val checkpoint in place** (same filenames, replaces old weights).

### Step 3 — SAC fine-tuning (C)

Reward: **+1** target lift, **−1** distractor lift, plus **shaped** gripper→target distance (see `configs/default.yaml` `sac.reward`).

```bash
python -m condition_c.train \
  --bc-checkpoint checkpoints/cond_b_bc.pt \
  --out-dir checkpoints/cond_c_sac \
  --replace \
  --eval-after
```

**500k** env steps by default; checkpoints every **50k** under `checkpoints/cond_c_sac/`. Use `--total-timesteps 1000000` for 1M. `--replace` wipes old SAC run first. Final: `cond_c_sac_final.zip`.

**Modal (GPU, recommended on CPU-only machines):**

```bash
modal run modal_train_sac.py
# optional: modal run modal_train_sac.py --total-timesteps 1000000
```

Requires `checkpoints/cond_b_bc.pt` locally; downloads `checkpoints/cond_c_sac/*.zip` after the run.

### Step 3b — SAC fine-tuning v2 (Condition C, improved)

A second SAC implementation lives under `condition_c_v2/` with the same Cond B BC starting point but four targeted fixes for the failures in v1 (BC-overwrite, sparse lift signal, dominant distractor penalty, partial BC init):

- **Full BC init** (`condition_c_v2/sac_init.py`): actor mu/log_std and critic obs-trunk warm-initialized from the BC checkpoint; target critic synced.
- **BC-regularized SAC** (`condition_c_v2/sac_bc.py`): adds `bc_coef * MSE(tanh(mu), demo_action)` to the actor loss, decays to 0 over 200k updates; holds the actor frozen for `actor_warmup_steps` to let the critic absorb success signal first.
- **Mixed replay** (`condition_c_v2/replay.py`): SB3 replay buffer + a frozen demo buffer pre-filled by running the scripted oracle through the v2 reward wrapper; SAC samples 50/50 each gradient step.
- **Lift-aware shaped reward** (`env/wrappers/sac_reward_v2.py`): one-sided XY reach + gripper-z descent (gated near target) + one-sided target-z lift (gated above table); +5/−5 terminal; no per-step distractor proximity penalty.

```bash
python -m condition_c_v2.train \
  --bc-checkpoint checkpoints/cond_b_bc.pt \
  --out-dir checkpoints/cond_c_sac_v2 \
  --replace --eval-after

# Modal GPU
modal run modal_train_sac_v2.py
```

Config: `configs/sac_v2.yaml`. 500k env steps default, shorter horizon (300), shorter cube settling-aware lift gate. Output: `checkpoints/cond_c_sac_v2/cond_c_sac_v2_final.zip` (loadable with SB3 `SAC.load`). The demo buffer is cached at `checkpoints/cond_c_sac_v2/demo_buffer.pkl` and reused across runs. `--eval-after` writes `results/cond_c_v2_in_dist_eval.json` (does **not** overwrite v1's `cond_c_in_dist_eval.json`).

To plug the v2 checkpoint into existing eval scripts unchanged, pass:
```bash
python -m eval.rollout --condition c \
  --sac-path checkpoints/cond_c_sac_v2/cond_c_sac_v2_final.zip
```

### Step 4 — Evaluation & analysis

**Metrics** (random layout at eval; A never gets language metrics):

| Metric | A | B | C | Meaning |
|--------|---|---|---|---------|
| **task_alignment** | ✓ | ✓ | ✓ | Correct target identified: no distractor lift, gripper closer to target than distractor, within 12 cm or lifted |
| **task_success** | ✓ | ✓ | ✓ | Target block **lifted** |
| **language_compliance** | — | ✓ | ✓ | Same as task_alignment for language-conditioned policies (B/C only) |

```bash
# 50 eps in-distribution (overwrites results/cond_*_in_dist_eval.json)
python -m eval.rollout --condition all --n-episodes 50

# Novel color pairs
python -m eval.rollout --condition all --novel --n-episodes 50

# A vs B, B vs C, and A+B+C plots
python -m eval.compare_ab --n-episodes 50
python -m eval.compare_abc --n-episodes 50
python -m eval.compare_all --n-episodes 50

# Live MuJoCo (pick one or all)
python -m eval.view_policies --condition c --seed 0 --match-eval
python -m eval.view_policies --condition all --seed 0 --match-eval

# Why lift fails — saved under results/rollout_vis/
python -m eval.visualize_rollout --condition all --episodes 0,1,2,5

python -m eval.cka_trajectory --sac-dir checkpoints/cond_c_sac
```

**Goal:** Under random layout, **A ≠ B on task_alignment** (vision shortcut broken). **C > B** on task_success and language_compliance after SAC.

### Where outputs are saved (each run replaces same paths)

| Stage | Output | Replace flag / behavior |
|-------|--------|-------------------------|
| Collect | `data/expert_demos/episode_*.h5` | `--replace` |
| BC train | `checkpoints/cond_a_bc.pt`, `cond_b_bc.pt` | `--replace`; best val overwrites same files; log → `data/train_bc_log.txt` |
| Collect log | `data/collect_log.txt` | overwritten each collect run |
| Modal BC | same checkpoints | auto `--force` download |
| SAC | `checkpoints/cond_c_sac/` | `--replace`; shaped reward + 500k default |
| Modal SAC | `checkpoints/cond_c_sac/` | `modal run modal_train_sac.py` (GPU) |
| Eval | `results/cond_*_eval.json`, `compare_*.png` | `compare_all.png` = A+B+C |

---

## Legacy quick reference

### Environment & CLIP

```bash
python -m env.smoke_test --render
```

### Policy: behavior cloning (A + B) — see Step 2 above

Or train separately:

```bash
python -m condition_a.train
python -m condition_b.train
```

---

## Experimental conditions

| Condition | Input | Training | Role |
|-----------|--------|----------|------|
| **A** | 512-dim CLIP vision only | BC | Vision-only baseline |
| **B** | 1024-dim vision + language | BC | Language-conditioned baseline |
| **C** | 1024-dim vision + language | SAC from B | RL repair (+1/−1 sparse + distance shaping) |

---

## Rendering

| Command | Renders? | Notes |
|---------|----------|--------|
| `python -m env.view` | Yes (default) | Raw robosuite; `--no-render` for headless |
| `python -m env.smoke_test --render` | Yes | CLIP + wrappers smoke test |
| `python -m eval.view_policies` | Yes | Policies A / B / C (`--condition a\|b\|c\|all`) |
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
