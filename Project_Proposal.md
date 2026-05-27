::: center
**Forced Grounding: Diagnosing and Repairing Language Neglect in
Imitation-Learned Robot Policies via RL**\
**Team Members:** Elana Chen, Hayden Kwan, William Rose\
**Emails:** elanac25@stanford.edu, haykwan@stanford.edu,
wrose03@stanford.edu\
:::

# Objective

The primary objective of this project is to diagnose and repair
\"language neglect\", a common failure mode in imitation learning
robotics where policies ignore language cues in favor of visual cues and
succeed at tasks for the wrong reasons. We aim to investigate whether
reinforcement learning, specifically Soft Actor-Critic (SAC), can be
used to force compliance by penalizing non-compliance with natural
language inputs. This research is important as we develop robotics for
general use cases that may rely on natural language instructions. Using
a reach-over layout in a simulated environment, we attempt to create a
task where language must be utilized to obtain the reinforcement
learning (RL) reward. Specifically, we will train a robotic arm to reach
past \"distractor\" objects and retrieve target objects. We broadly aim
to answer the following questions:

-   Does RL with a language-grounding reward signal force a policy to
    actually use natural language instructions?

-   Does a language-grounded RL policy outperform a vision-only policy
    trained with behavior cloning alone?

-   Does RL fine-tuning with explicit compliance rewards restore
    grounding and transfer to novel object attribute combinations?

# Related Work

RL fine-tuning with explicit repairs grounding failures inherent in
imitation learning is supported by [@Fuetal2019]. Instead of grounding
natural language commands as direct policies, we have them as reward
functions. Leveraging inverse RL to convert commands into rewards can
help the agent to plan and understand to help generalization. This
theoretically supports our approach that RL fine-tuning will outperform
the baseline BC models and connects the fact that policy-learning
approach to instruction following fals to generalize because it relies
on zero-shot transfer aligns with the investigation of language neglect
in BC policies.

[@Bahdanauetal2018] also explores this framework for mapping language to
rewards to handle underspecified instructions. They have
instruction-conditional reward models trained from expert examples of
completed tasks to avoid manual rewarding for each task. However, this
is limited to symbolic grid-world environments and formal languages
leaving a gap for real-world visuomotor control which we will delve
into. Moving this into high-dimensional space for continuous robot
manipulation and instead of expert exmaples to train a reward model,
using direct -1 penalty for distractor interactions, creates a similar
environment for the agent to learn.

[@Mahmoudiehetal2022] explores using the CLIP embedding dot product as a
task reward signal. They realized that vanilla dot products between CLIP
language and image features fails to distinguish spatial relationships
often. This issue is solved when they factor \"what\" and \"where\" by
spatially grounding noun phrases. While CLIP is frequently used for
high-level goal representation, there is a gap in understanding how RL
fine-tuning specifically corrects for the language-neglect bias often
found in frozen CLIP-based imitation learners. Our project will directly
look into reach-over tasks with a distractor, testing the paper's
identified \"spatial neglect\". CLIP was argued to be suboptimal for
robotics by [@Nguyenetal2024] because it is trained on static image-text
pairs, so utilizing Centered Kernel Alignment (CKA) to track embedding
changes, showing if the RL phase is fine-tuning the perception-to-action
mapping that CLIP doesn't possess.

More recently, the synergy between Large Language Models (LLMs) and RL
has been used to unlock offline learning for generalizable policies
[@Pouplinetal2024], while residual learning frameworks provide efficient
methods for finetuning behavior cloning policies [@Ankileetal2025].
Further efficiency in RL finetuning has been achieved through posterior
behavioral cloning [@Wagenmakeretal2025]. This prompts our strategy of
using SAC.

# Technical Outline

*Approach*\
We plan to use Robosuite to simulate a robotic arm picking up a target
object identified by a natural language instruction (e.g. 'pick up the
red block'), in a scene containing a single distractor. We will
implement a frozen CLIP ViT-B/32 visual encoder to produce a 512-dim
vector $z_{vis}$ for each 224x224 pixel camera frame. We then use
natural language instructions from a frozen CLIP text encoder to output
another 512-dim vector $z_{lang}$. We concatenate these two vectors into
a 1024-dim input vector to a small policy MLP (512 → 256 → 7-dim action
output). A small neural network with hidden layers of size 512 and 256
using ReLU activations will be used to produce an output in the standard
7-dim action vector for a robotic arm (6 joint velocities + 1 gripper
state).

We will test using a Reach-Over Layout. In this setup, a target object
is placed behind a distractor, forcing the robot arm to reach past a the
distractor object to reach the correct one based on the natural language
instruction. This layout eliminates proximity bias present in standard
side-by-side setups. A vision-only shortcut would consistently grab the
wrong object, making language compliance necessary.

The training methodology is divided into two phases. First, Behavior
Cloning (BC) is performed using 200 expert episodes to establish a
baseline and diagnose initial language neglect. We train two BC
conditions: a vision-only policy (Condition A, 512-dim input) and
vision+language policy (Condition B, 1024-dim input). Second, the policy
is fine-tuned using SAC (Condition C), initialized from the Condition B
BC checkpoint. The reward function for this phase includes a sparse +1.0
reward for successful completion and a -1.0 penalty for picking the
incorrect object.

*Novel Technical Contribution*\
The central contribution is directly detecting language neglect when a
policy is trained on images, language, and action with a controlled
comparison. We utilize a penalty-shaped RL reward (-1 for picking wrong
object that creates direct optimization pressure toward language
compliance) and introduce SAC to fill in the missing gradient signal for
language use because BC believes visual features are sufficient. This is
all done with a reach-over task layout, meant to physically have a
distractor between the robot and target to make language necessary. CKA
is then used to provide evidence that RL is inducing genuine multimodal
fusion between visual and language representations.

*Evaluation Plan*

-   Task success rate: whether the **target block was lifted** (all conditions).

-   Task alignment rate: correct target identified — gripper closer to target than
    distractor, no distractor lift, within distance threshold or lifted (A, B, C).

-   Language compliance rate: same behavioral test as task alignment, reported
    only for language-conditioned policies (B, C). Not reported for A.

-   Layout randomization: target block is placed in the near or far slot with
    equal probability so vision-only policies cannot use depth as a shortcut.

-   CKA trajectory: Condition C checkpoints are saved every 50k SAC
    steps. Compute CKA between z$\_$vis and z$\_$lang at each checkpoint,
    plotting multimodal fusion over training. We look to see if we get a
    monotonically rising curve, which shows that RL is aligning visual
    and language representation and not just improving the behavior
    randomly.

# Experiment runbook (v2)

Run from repo root. Use **`--replace`** when re-running a stage so old
artifacts are wiped before new ones are written.

### Step 1 — Revise environment & data

Random near/far layout is enabled. Oracle skips reach-over when target is
already near. **Old 200 demos are invalid** — re-collect before BC/SAC.

```bash
python -m env.verify
python -m data.collect --n-episodes 200 --out-dir data/expert_demos --only-successful --replace
python -m data.verify --skip-clip
```

### Step 2 — Re-run BC & confirm A ≠ B

```bash
python -m policy.train_bc --epochs 80 --replace
# or: modal run modal_train_bc.py   # re-uploads data/expert_demos each run
python -m eval.compare_ab --n-episodes 50
```

Expect **Condition A task_alignment < Condition B** under random layout
(vision-only cannot always pick the far block). Condition A has no
language_compliance metric.

Full SAC from B (500k steps default, up to 1M; checkpoints every 50k; shaped distance reward):

```bash
python -m condition_c.train --bc-checkpoint checkpoints/cond_b_bc.pt --out-dir checkpoints/cond_c_sac --replace --eval-after
# or: modal run modal_train_sac.py
```

Reward: +1 target lift, −1 distractor lift, plus per-step shaping toward target gripper distance
(`env/wrappers/sac_reward.py`, tuned in `configs/default.yaml`).

### Step 3 — Evaluation & analysis

50–100 episodes per condition; in-distribution and novel color pairs:

```bash
python -m eval.rollout --condition all --n-episodes 50
python -m eval.rollout --condition all --novel --n-episodes 50
python -m eval.compare_abc --n-episodes 50
python -m eval.compare_all --n-episodes 50
python -m eval.view_policies --condition all --seed 0 --match-eval
python -m eval.visualize_rollout --condition both --episodes 0,1,2,5
python -m eval.cka_trajectory --sac-dir checkpoints/cond_c_sac
```

Compare **task_success** (lift), **task_alignment** (correct block),
and **language_compliance** (B/C only). JSON/plots overwrite
`results/` on each run.

# Team Contributions

-   **Elana Chen**: Dataset collection, environment setup, Condition A
    (vision-only BC)

-   **Hayden Kwan**: Condition B (vision + language BC), language
    compliance metric, A vs. B analysis

-   **William Rose**: Condition C (SAC fine-tuning), penalty reward
    design, CKA analysis
