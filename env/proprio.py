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


def proprio_from_eef(eef_pos) -> np.ndarray:
    """Table-relative end-effector position (3,), float32."""
    return (np.asarray(eef_pos, dtype=np.float32).reshape(3) - _TABLE_OFFSET)
