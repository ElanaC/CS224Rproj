"""
BC-regularized SAC (Condition C v2).

Subclasses SB3's SAC to:

  1. Add a BC regularizer to the actor loss:
         L_actor = L_SAC_actor + bc_coef * MSE(tanh(mu(obs_demo)), action_demo)
     The expert obs/actions come from a separate demo buffer (the one used to
     pre-fill the mixed replay buffer; see condition_c_v2/replay.py). Using the
     pre-tanh mean and matching against tanh(mu) gives a stable target that lies
     inside the actor's squashed action space.

  2. Decay `bc_coef` linearly to 0 over `bc_decay_steps` so that late training
     is unconstrained SAC (the BC anchor is only needed while the critic warms up).

  3. Optionally hold the actor frozen for `actor_warmup_steps` gradient steps
     while the critic learns Q values for the demo-filled buffer. After warmup,
     the actor begins updating normally.

  4. Exclude the custom attributes from `_excluded_save_params` so SB3 can
     pickle the rest of the algorithm; the demo buffer is *never* part of the
     SB3 save format (`replay_buffer` is excluded by SB3 itself).

The train loop is copied from sb3.sac.sac.SAC.train(2.8.0) and minimally
modified so future SB3 bumps are easy to diff against.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.utils import polyak_update
from torch.nn import functional as F


class BCRegularizedSAC(SAC):
    """SAC subclass with optional BC regularization and actor warmup."""

    def __init__(
        self,
        *args,
        demo_buffer: ReplayBuffer | None = None,
        bc_coef: float = 0.5,
        bc_decay_steps: int = 200_000,
        bc_batch_size: int = 128,
        actor_warmup_steps: int = 1_000,
        bc_coef_floor: float = 0.0,
        bc_normalize_q: bool = False,
        bc_q_alpha: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.demo_buffer = demo_buffer
        self.bc_coef_init = float(bc_coef)
        self.bc_decay_steps = int(bc_decay_steps)
        self.bc_batch_size = int(bc_batch_size)
        self.actor_warmup_steps = int(actor_warmup_steps)
        # Don't decay the BC anchor all the way to 0. In the first run the actor came
        # fully off the demo manifold at 200k and the critic diverged; a small residual
        # anchor keeps the policy near the (lifting) expert for the rest of training.
        self.bc_coef_floor = float(bc_coef_floor)
        # TD3+BC-style normalization: scale the Q term in the actor loss by 1/mean|Q|.
        # Without it the BC anchor (bc_coef * MSE ~ 0.01) is numerically dwarfed by the
        # Q term (~15), so imitation of the lifting oracle has no effect and the actor
        # settles into a reach-and-hover optimum that never grasps. With it, bc_coef
        # controls a real RL-vs-imitation trade-off regardless of Q magnitude.
        self.bc_normalize_q = bool(bc_normalize_q)
        self.bc_q_alpha = float(bc_q_alpha)

    def _current_bc_coef(self) -> float:
        if self.bc_decay_steps <= 0 or self.bc_coef_init <= 0:
            return float(self.bc_coef_init)
        progress = min(1.0, self._n_updates / float(self.bc_decay_steps))
        decayed = self.bc_coef_init * (1.0 - progress)
        return max(self.bc_coef_floor, decayed)

    def _sample_demo(self, batch_size: int) -> ReplayBufferSamples | None:
        if self.demo_buffer is None or self.demo_buffer.size() == 0:
            return None
        n = min(batch_size, self.demo_buffer.size())
        return self.demo_buffer.sample(n, env=self._vec_normalize_env)

    def _bc_loss(self, demo: ReplayBufferSamples) -> th.Tensor:
        # Pre-tanh mean from actor; squash to match the env-applied actions.
        mean_actions, _log_std, _kwargs = self.actor.get_action_dist_params(demo.observations)
        pred = th.tanh(mean_actions)
        return F.mse_loss(pred, demo.actions)

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + ["demo_buffer"]

    # The body below is a copy of SB3 2.8.0 SAC.train with two surgical additions
    # (BC loss, actor warmup); to make merging future SB3 bumps easier, the only
    # changes are clearly tagged with `# v2:` comments.
    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []
        bc_losses: list[float] = []
        bc_coefs: list[float] = []

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            # TD3+BC-style Q normalization so the BC anchor isn't dwarfed by a large Q.
            # lmbda = bc_q_alpha / mean|Q| keeps the RL term ~O(bc_q_alpha) regardless of
            # the Q scale, so bc_coef sets a real RL-vs-imitation balance.
            bc_coef = self._current_bc_coef()
            bc_coefs.append(bc_coef)
            if self.bc_normalize_q and bc_coef > 0.0:
                lmbda = self.bc_q_alpha / (min_qf_pi.abs().mean().detach() + 1e-8)
            else:
                lmbda = 1.0
            actor_loss = (ent_coef * log_prob - lmbda * min_qf_pi).mean()

            # BC anchor on the actor loss: pull the policy toward the lifting oracle.
            # Sampled separately from the mixed replay batch so the BC gradient is
            # independent of the online/demo ratio used for the SAC update.
            if bc_coef > 0.0:
                demo = self._sample_demo(self.bc_batch_size)
                if demo is not None:
                    bc_loss = self._bc_loss(demo)
                    bc_losses.append(bc_loss.item())
                    actor_loss = actor_loss + bc_coef * bc_loss

            actor_losses.append(actor_loss.item())

            # Critic-only warmup: hold the actor frozen for the first
            # `actor_warmup_steps` gradient updates so the random-init critic absorbs
            # the success signal from the demo-filled buffer before SAC starts moving
            # the actor toward whatever the noisy early Q approves of.
            if self._n_updates >= self.actor_warmup_steps:
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

            self._n_updates += 1

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", float(np.mean(ent_coefs)))
        self.logger.record("train/actor_loss", float(np.mean(actor_losses)))
        self.logger.record("train/critic_loss", float(np.mean(critic_losses)))
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", float(np.mean(ent_coef_losses)))
        if bc_losses:
            self.logger.record("train/bc_loss", float(np.mean(bc_losses)))
        self.logger.record("train/bc_coef", float(np.mean(bc_coefs)) if bc_coefs else 0.0)
        self.logger.record(
            "train/actor_active",
            0.0 if self._n_updates <= self.actor_warmup_steps else 1.0,
        )
