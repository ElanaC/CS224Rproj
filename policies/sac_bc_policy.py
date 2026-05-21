"""SB3 actor-critic policy matching BC MLP architecture with optional BC weight init."""

from __future__ import annotations

import torch as th
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy

from models.policy_mlp import PolicyMLP


class SACBCPolicy(ActorCriticPolicy):
    """Actor and critic MLPs with architecture 1024 -> 512 -> 256 -> 7."""

    def __init__(self, *args, bc_checkpoint: str | None = None, **kwargs):
        self._bc_checkpoint = bc_checkpoint
        kwargs.setdefault("net_arch", dict(pi=[512, 256], vf=[512, 256]))
        kwargs.setdefault("activation_fn", nn.ReLU)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        if self._bc_checkpoint:
            self._load_bc_weights(self._bc_checkpoint)

    def _load_bc_weights(self, path: str):
        bc_model, _payload = PolicyMLP.load(path, map_location="cpu")
        bc_state = bc_model.state_dict()

        # Actor: mlp_extractor.policy_net (0: Linear, 1: ReLU, 2: Linear, 3: ReLU) + action_net
        actor_layers = self.mlp_extractor.policy_net
        action_net = self.action_net

        actor_layers[0].weight.data.copy_(bc_state["net.0.weight"])
        actor_layers[0].bias.data.copy_(bc_state["net.0.bias"])
        actor_layers[2].weight.data.copy_(bc_state["net.2.weight"])
        actor_layers[2].bias.data.copy_(bc_state["net.2.bias"])
        action_net.weight.data.copy_(bc_state["net.4.weight"])
        action_net.bias.data.copy_(bc_state["net.4.bias"])

        # Initialize critic from actor trunk for stability
        critic_layers = self.mlp_extractor.value_net
        critic_layers[0].weight.data.copy_(bc_state["net.0.weight"])
        critic_layers[0].bias.data.copy_(bc_state["net.0.bias"])
        critic_layers[2].weight.data.copy_(bc_state["net.2.weight"])
        critic_layers[2].bias.data.copy_(bc_state["net.2.bias"])
