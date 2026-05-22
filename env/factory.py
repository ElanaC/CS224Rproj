"""Central environment construction for collection, BC, SAC, and eval."""

from __future__ import annotations

from robosuite.controllers import load_composite_controller_config

from env.reach_over_env import ReachOverEnv

_CLIP_ENCODER = None


def get_clip_encoder():
    global _CLIP_ENCODER
    if _CLIP_ENCODER is None:
        from env.clip_encoder import CLIPEncoder

        _CLIP_ENCODER = CLIPEncoder()
    return _CLIP_ENCODER


def _controller_config():
    # Panda default: OSC_POSE (6D delta) + gripper (1D) => 7-dim action vector.
    # Use robot-specific config (not generic BASIC) to avoid warnings for left/torso/head/base/legs.
    return load_composite_controller_config(robot="Panda")


def make_raw_env(
    *,
    render: bool = False,
    seed: int | None = None,
    randomize_colors: bool = True,
    target_color: str | None = None,
    distractor_color: str | None = None,
    horizon: int = 1000,
):
    return ReachOverEnv(
        robots="Panda",
        controller_configs=_controller_config(),
        has_renderer=render,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="agentview",
        control_freq=20,
        renderer="mujoco" if render else "mjviewer",
        render_camera="agentview",
        seed=seed,
        randomize_colors=randomize_colors,
        target_color=target_color,
        distractor_color=distractor_color,
        horizon=horizon,
    )


def make_reach_over_env(
    *,
    render: bool = False,
    seed: int | None = None,
    instruction: str | None = None,
    obs_mode: str = "vision_lang",
    reward_mode: str = "none",
    randomize_colors: bool = True,
    target_color: str | None = None,
    distractor_color: str | None = None,
    horizon: int = 1000,
):
    """
    obs_mode: 'vision' (512-dim) | 'vision_lang' (1024-dim) | 'raw' (robosuite dict)
    reward_mode: 'none' | 'sac'
    """
    env = make_raw_env(
        render=render,
        seed=seed,
        randomize_colors=randomize_colors,
        target_color=target_color,
        distractor_color=distractor_color,
        horizon=horizon,
    )

    if obs_mode == "raw":
        wrapped = env
    elif obs_mode == "vision":
        from env.wrappers.vision_only import VisionOnlyWrapper

        wrapped = VisionOnlyWrapper(env, get_clip_encoder())
    elif obs_mode == "vision_lang":
        from env.wrappers.vision_language import VisionLanguageWrapper

        wrapped = VisionLanguageWrapper(env, get_clip_encoder(), instruction=instruction)
    else:
        raise ValueError(f"Unknown obs_mode: {obs_mode}")

    if reward_mode == "sac":
        from env.wrappers.sac_reward import SACRewardWrapper

        wrapped = SACRewardWrapper(wrapped)
    elif reward_mode != "none":
        raise ValueError(f"Unknown reward_mode: {reward_mode}")

    return wrapped
