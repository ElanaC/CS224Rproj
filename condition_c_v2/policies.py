"""Custom SAC policy with LayerNorm-regularized critics (Condition C v2 stability).

The first v2 run diverged via SAC Q-overestimation: the demo-mixed replay constantly
fed large +5 / lift-shaped targets to an unregularized critic for lift states the
online actor never reached, so the twin-Q values exploded (critic_loss climbed from
~0.3 to ~270). LayerNorm on the critic hidden layers is the standard RLPD fix — it
bounds activations and keeps Q stable when bootstrapping from offline/demo data.

Only the critic is changed; the actor (and therefore the BC init / BC regularizer)
is untouched.
"""

from __future__ import annotations

import torch.nn as nn
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.sac.policies import SACPolicy


class LayerNormContinuousCritic(ContinuousCritic):
    """ContinuousCritic with a LayerNorm after each hidden linear layer.

    Rebuilds the q-networks produced by the parent ctor, inserting LayerNorm via
    create_mlp's post_linear_modules hook (SB3 2.8 supports this; the stock
    ContinuousCritic just never passes it).
    """

    def __init__(
        self,
        observation_space,
        action_space,
        net_arch,
        features_extractor,
        features_dim,
        activation_fn=nn.ReLU,
        normalize_images=True,
        n_critics=2,
        share_features_extractor=True,
    ):
        super().__init__(
            observation_space,
            action_space,
            net_arch,
            features_extractor,
            features_dim,
            activation_fn=activation_fn,
            normalize_images=normalize_images,
            n_critics=n_critics,
            share_features_extractor=share_features_extractor,
        )
        action_dim = get_action_dim(action_space)
        self.q_networks = []
        for idx in range(n_critics):
            q_net = nn.Sequential(
                *create_mlp(
                    features_dim + action_dim,
                    1,
                    net_arch,
                    activation_fn,
                    post_linear_modules=[nn.LayerNorm],
                )
            )
            # add_module overwrites the plain qf{idx} the parent built.
            self.add_module(f"qf{idx}", q_net)
            self.q_networks.append(q_net)


class LayerNormSACPolicy(SACPolicy):
    """SACPolicy whose critics use LayerNorm-regularized Q-networks."""

    def make_critic(self, features_extractor=None) -> LayerNormContinuousCritic:
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return LayerNormContinuousCritic(**critic_kwargs).to(self.device)
