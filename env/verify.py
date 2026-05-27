#!/usr/bin/env python3
"""Verify Phase 0: env, wrappers, 7-dim actions, color randomization, SAC rewards."""

from __future__ import annotations

import numpy as np



from env.factory import make_raw_env, make_reach_over_env
from env.utils import get_reach_over_env


def check_raw_env():
    env = make_raw_env(seed=0, randomize_colors=False, target_color="red", distractor_color="blue")
    env.reset()
    assert env.action_dim == 7, f"expected 7-dim actions, got {env.action_dim}"
    assert env.instruction == "pick up the red block"
    assert env.target_color_name == "red"
    assert env.distractor_color_name == "blue"
    assert not env._check_success()
    assert not env._check_distractor_success()
    env.close()
    print("raw env: OK")


def check_color_randomization():
    env = make_raw_env(seed=42, randomize_colors=True)
    colors = set()
    for _ in range(10):
        env.reset()
        colors.add((env.target_color_name, env.distractor_color_name))
        assert env.target_color_name != env.distractor_color_name
    env.close()
    assert len(colors) > 1, "expected multiple color pairs"
    print(f"color randomization: OK ({len(colors)} unique pairs in 10 resets)")


def check_wrappers():
    env_a = make_reach_over_env(obs_mode="vision", reward_mode="none", seed=0, randomize_colors=False,
                                target_color="red", distractor_color="blue")
    obs_a = env_a.reset()
    assert obs_a.shape == (512,)
    env_a.close()

    env_b = make_reach_over_env(obs_mode="vision_lang", reward_mode="none", seed=0,
                                randomize_colors=False, target_color="red", distractor_color="blue")
    obs_b = env_b.reset()
    assert obs_b.shape == (1024,)
    assert get_reach_over_env(env_b).instruction == "pick up the red block"
    env_b.close()

    reward_cfg = {
        "success_bonus": 1.0,
        "wrong_object_penalty": -1.0,
        "distance_scale": 2.0,
        "closer_to_distractor_penalty": 0.02,
    }
    env_c = make_reach_over_env(
        obs_mode="vision_lang",
        reward_mode="sac",
        seed=0,
        randomize_colors=False,
        target_color="red",
        distractor_color="blue",
        sac_reward=reward_cfg,
    )
    obs_c = env_c.reset()
    assert obs_c.shape == (1024,)
    _, reward, done, info = env_c.step(env_c.action_space.sample())
    assert np.isfinite(reward)
    assert "task_alignment" in info
    assert "gripper_target_dist_m" in info
    env_c.close()
    print("wrappers A/B/C: OK")


def check_sac_shaped_reward():
    env = make_reach_over_env(
        obs_mode="vision_lang",
        reward_mode="sac",
        seed=0,
        randomize_colors=False,
        target_color="red",
        distractor_color="blue",
        sac_reward={"distance_scale": 2.0, "closer_to_distractor_penalty": 0.02},
    )
    env.reset()
    rewards = []
    for _ in range(5):
        _, r, _, info = env.step(env.action_space.sample())
        rewards.append(r)
        assert "shaped_reward" in info
    env.close()
    assert any(abs(r) > 1e-6 for r in rewards), "expected non-zero shaped rewards over random steps"
    print("SAC shaped reward: OK")


def check_layout_randomization():
    far_flags = []
    for ep in range(30):
        env = make_raw_env(
            seed=ep,
            randomize_colors=False,
            target_color="red",
            distractor_color="blue",
            randomize_layout=True,
        )
        env.reset()
        far_flags.append(bool(env.target_is_far))
        env.close()
    assert any(far_flags) and not all(far_flags), "expected mix of near/far target layouts"
    print(f"layout randomization: OK ({sum(far_flags)}/30 target-is-far)")


def main():
    check_raw_env()
    check_color_randomization()
    check_layout_randomization()
    check_wrappers()
    check_sac_shaped_reward()
    print("\nPhase 0 verification passed.")


if __name__ == "__main__":
    main()
