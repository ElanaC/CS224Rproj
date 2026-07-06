"""Stage 2: robosuite environment, CLIP encoders, and wrappers."""

from __future__ import annotations

__all__ = [
    "ReachOverEnv",
    "make_raw_env",
    "make_reach_over_env",
    "get_clip_encoder",
    "get_reach_over_env",
]


def __getattr__(name: str):
    """Lazy imports so BC/CLIP code paths do not require robosuite at import time."""
    if name == "ReachOverEnv":
        from env.reach_over_env import ReachOverEnv

        return ReachOverEnv
    if name in ("make_raw_env", "make_reach_over_env", "get_clip_encoder"):
        from env import factory

        return getattr(factory, name)
    if name == "get_reach_over_env":
        from env.utils import get_reach_over_env

        return get_reach_over_env
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
