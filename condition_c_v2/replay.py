"""
Mixed replay buffer + demo loader for Condition C v2.

This addresses two failure modes of v1:

  1. SAC starts with a random critic; the +1 success terminal is never observed
     during training (0 lifts in 500k steps), so Q values never learn to recognize
     success. Pre-filling a frozen demo buffer with scripted-expert episodes
     (under the v2 shaped reward) guarantees the critic sees the success signal
     from step 1.

  2. The actor drifts off the BC manifold quickly. Sampling a fraction of each
     SAC minibatch from the demo buffer (RLPD-style 50/50) keeps expert
     transitions in every gradient update, which both supports BC regularization
     downstream and stabilizes the critic.

The mixed buffer is a thin shim: it holds an *online* ReplayBuffer (created by
SB3) and a *frozen demo* ReplayBuffer, and overrides only `add()` (routes to
online) and `sample()` (concatenates online + demo samples in a fixed ratio).

The demo buffer is filled via `build_demo_buffer()`, which runs the scripted
oracle through the same wrapped env used for online training so observations,
actions, and shaped rewards are drawn from the *exact same distribution* SAC
will see at step 0.
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import torch
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples

from env.utils import get_reach_over_env


def _concat_samples(a: ReplayBufferSamples, b: ReplayBufferSamples) -> ReplayBufferSamples:
    """Concatenate two SB3 ReplayBufferSamples namedtuples along batch dim.

    Iterates over the namedtuple's declared fields so that future SB3 additions
    (e.g. n-step `discounts`) are handled automatically as long as both sides
    expose the same set of populated fields.
    """
    values = {}
    for name in ReplayBufferSamples._fields:
        av, bv = getattr(a, name), getattr(b, name)
        if av is None and bv is None:
            values[name] = None
        elif av is None or bv is None:
            raise ValueError(f"Inconsistent {name}: only one sample populates it")
        else:
            values[name] = torch.cat([av, bv], dim=0)
    return ReplayBufferSamples(**values)


class MixedReplayBuffer(ReplayBuffer):
    """Wraps an online ReplayBuffer and a frozen demo ReplayBuffer.

    SB3 only calls `add(...)` and `sample(batch_size, env=...)` plus reads a few
    attrs (`pos`, `full`, `buffer_size`, `dones`); all are routed to the online
    buffer so SB3's internal bookkeeping is preserved.

    Subclasses ReplayBuffer for the `isinstance` check SB3 uses on load, but skips
    the parent ctor entirely so no parallel storage arrays are allocated — the
    online buffer SB3 already built is reused via composition.
    """

    def __init__(
        self,
        online_buffer: ReplayBuffer,
        demo_buffer: ReplayBuffer | None,
        demo_fraction: float = 0.5,
    ):
        if not 0.0 <= demo_fraction <= 1.0:
            raise ValueError(f"demo_fraction must be in [0, 1]; got {demo_fraction}")
        # Intentionally skip ReplayBuffer.__init__: we delegate storage to `online`.
        self.online = online_buffer
        self.demo = demo_buffer
        self.demo_fraction = float(demo_fraction)

    # --- Attributes SB3 reads directly (route to online) ---

    @property
    def pos(self) -> int:
        return self.online.pos

    @pos.setter
    def pos(self, value: int) -> None:
        self.online.pos = value

    @property
    def full(self) -> bool:
        return self.online.full

    @full.setter
    def full(self, value: bool) -> None:
        self.online.full = value

    @property
    def buffer_size(self) -> int:
        return self.online.buffer_size

    @property
    def dones(self) -> np.ndarray:
        return self.online.dones

    @property
    def device(self):
        return self.online.device

    @device.setter
    def device(self, value) -> None:
        self.online.device = value
        if self.demo is not None:
            self.demo.device = value

    @property
    def handle_timeout_termination(self) -> bool:
        return self.online.handle_timeout_termination

    @property
    def timeouts(self) -> np.ndarray:
        return self.online.timeouts

    def size(self) -> int:
        d = self.demo.size() if self.demo is not None else 0
        return self.online.size() + d

    def __len__(self) -> int:
        return self.size()

    # --- Mutators ---

    def add(self, *args, **kwargs) -> None:
        self.online.add(*args, **kwargs)

    def reset(self) -> None:
        self.online.reset()

    # --- Sampling: split batch across online + demo ---

    def sample(self, batch_size: int, env=None) -> ReplayBufferSamples:
        if self.demo is None or self.demo.size() == 0:
            return self.online.sample(batch_size, env=env)
        if self.online.size() == 0:
            return self.demo.sample(batch_size, env=env)

        n_demo = int(round(batch_size * self.demo_fraction))
        # Always leave at least one slot for each side so we get a useful gradient signal
        n_demo = max(1, min(batch_size - 1, n_demo))
        n_online = batch_size - n_demo

        online_samples = self.online.sample(n_online, env=env)
        demo_samples = self.demo.sample(n_demo, env=env)
        return _concat_samples(online_samples, demo_samples)


def _trajectory_capacity(n_episodes: int, max_steps: int) -> int:
    """Slot count for the frozen demo buffer."""
    return int(n_episodes * max_steps + 32)


def build_demo_buffer(
    env,
    oracle,
    *,
    n_episodes: int = 100,
    max_steps: int = 300,
    only_successful: bool = True,
    device: torch.device | str = "cpu",
    obs_space=None,
    action_space=None,
    log: bool = True,
) -> ReplayBuffer:
    """Run the scripted oracle through `env` and dump transitions into a frozen buffer.

    `env` should be the *fully wrapped* training env (including the v2 reward
    wrapper and SB3CompatWrapper), so the (obs, reward) distribution matches
    online training.

    `oracle` should have `.reset()` and `.get_action(raw_env)` where raw_env is
    the underlying ReachOverEnv.

    `obs_space` / `action_space` override the env's spaces — pass the SAC model's
    converted (gymnasium) spaces to avoid a NotImplementedError from SB3's
    ReplayBuffer when the env exposes legacy gym spaces.
    """
    if obs_space is None:
        obs_space = env.observation_space
    if action_space is None:
        action_space = env.action_space
    capacity = _trajectory_capacity(n_episodes, max_steps)
    buf = ReplayBuffer(
        capacity,
        obs_space,
        action_space,
        device=device,
        n_envs=1,
        handle_timeout_termination=False,
        optimize_memory_usage=False,
    )

    raw_env = get_reach_over_env(env)
    successes = 0
    attempts = 0
    transitions = 0

    while successes < n_episodes:
        attempts += 1
        if attempts > n_episodes * 5:
            if log:
                print(
                    f"build_demo_buffer: stopped after {attempts} attempts "
                    f"({successes}/{n_episodes} successful)."
                )
            break

        oracle.reset()
        obs = env.reset()
        ep_transitions: list[tuple] = []
        ep_success = False
        for _ in range(max_steps):
            action = oracle.get_action(raw_env)
            next_obs, reward, done, info = env.step(action)
            ep_transitions.append((obs, next_obs, action, reward, done, info))
            obs = next_obs
            if info.get("target_success"):
                ep_success = True
            if done:
                break

        if only_successful and not ep_success:
            continue

        for obs_t, next_obs_t, action_t, reward_t, done_t, _info_t in ep_transitions:
            buf.add(
                np.asarray(obs_t, dtype=np.float32),
                np.asarray(next_obs_t, dtype=np.float32),
                np.asarray(action_t, dtype=np.float32),
                np.asarray([float(reward_t)], dtype=np.float32),
                np.asarray([bool(done_t)], dtype=bool),
                # Empty info dict: SB3 ReplayBuffer only reads "TimeLimit.truncated" from infos;
                # storing the v2 shaped-reward components dict would just bloat the pickle.
                [{}],
            )
            transitions += 1

        successes += 1
        if log and successes % 10 == 0:
            print(f"  demo buffer: {successes}/{n_episodes} episodes, {transitions} transitions")

    if transitions > 0:
        used = buf.actions[:transitions]
        a_min, a_max = float(used.min()), float(used.max())
        if a_min < -1.001 or a_max > 1.001:
            raise AssertionError(
                f"Demo actions outside [-1, 1] range: [{a_min:.3f}, {a_max:.3f}]. "
                f"BC regularization compares against tanh(actor_mu) which lives in [-1, 1]; "
                f"out-of-range demo actions would teach the actor an unreachable target."
            )

    if log:
        print(
            f"build_demo_buffer: filled with {successes} episodes / {transitions} transitions "
            f"(attempts={attempts}, capacity={capacity})."
        )

    return buf


def save_demo_buffer(buf: ReplayBuffer, path: str) -> None:
    from stable_baselines3.common.save_util import save_to_pkl

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_to_pkl(path, buf)


def load_demo_buffer(path: str) -> ReplayBuffer:
    """Load a demo buffer; thin wrapper over SB3's load_from_pkl for parity with save_demo_buffer."""
    from stable_baselines3.common.save_util import load_from_pkl

    return load_from_pkl(path)
