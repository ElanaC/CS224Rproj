"""Utilities for unwrapping nested gym/robosuite environments."""

from __future__ import annotations

from env.reach_over_env import ReachOverEnv


def get_reach_over_env(env) -> ReachOverEnv:
    """Return the underlying ReachOverEnv from a wrapper stack."""
    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ReachOverEnv):
            return current
        nxt = getattr(current, "env", None)
        if nxt is None or nxt is current:
            break
        current = nxt
    raise TypeError("ReachOverEnv not found in wrapper chain")
