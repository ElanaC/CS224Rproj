"""Proprioception feature shared by demo collection, BC training, and the env wrappers.

The CLIP-only observation (semantic ViT-B/32 embedding) can ground/approach the right
block but lacks the metric gripper-to-cube geometry needed to close a grasp — every
condition (A, B, and even direct oracle imitation) gets 0% lift. Appending the gripper
end-effector position (table-relative) gives the policy precise knowledge of its own
hand, which is what grasping needs. This is proprioception only (robot state), so it
does NOT leak object identity/location — the policy still must use CLIP+language to know
WHICH block is the target, keeping the grounding experiment honest.

Both the offline BC path (stored eef_pos in the demos) and the online env wrappers build
the feature through this one function so the observation is identical across them.
"""

from __future__ import annotations

import numpy as np

# Table top is at world z = 0.8 (ReachOverEnv.table_offset). Centering on it keeps the
# proprio feature ~O(0.1-0.3 m) and reproducible offline and online.
_TABLE_OFFSET = np.array([0.0, 0.0, 0.8], dtype=np.float32)

PROPRIO_DIM = 3

# Object-pose feature: gripper (3) + two block positions (3+3), all table-relative.
# The two blocks are ordered by NEAR->FAR (descending y, i.e. nearer-to-robot first),
# which is color/target-agnostic, so the slots do NOT reveal which block is the target.
# The policy must still use CLIP + language to map "the <color> block" to a slot — this
# keeps the grounding test intact while handing the policy the metric geometry a grasp
# needs (gripper-relative-to-cube), which CLIP alone can't resolve.
OBJPOSE_DIM = 9


def proprio_from_eef(eef_pos) -> np.ndarray:
    """Table-relative end-effector position (3,), float32."""
    return (np.asarray(eef_pos, dtype=np.float32).reshape(3) - _TABLE_OFFSET)


def objpose_feature(eef_pos, target_pos, distractor_pos) -> np.ndarray:
    """Table-relative [gripper, near_block, far_block] (9,), float32.

    Blocks ordered near->far by y (nearer-to-robot = larger y) so the ordering carries
    no target/distractor identity (target_is_far is 50/50 vs which slot is near).
    """
    eef = np.asarray(eef_pos, dtype=np.float32).reshape(3) - _TABLE_OFFSET
    pt = np.asarray(target_pos, dtype=np.float32).reshape(3) - _TABLE_OFFSET
    pd = np.asarray(distractor_pos, dtype=np.float32).reshape(3) - _TABLE_OFFSET
    near, far = (pt, pd) if pt[1] >= pd[1] else (pd, pt)
    return np.concatenate([eef, near, far]).astype(np.float32)
