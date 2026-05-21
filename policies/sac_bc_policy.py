"""Load Condition B BC weights into an SB3 SAC actor (Condition C init)."""

from __future__ import annotations

from models.policy_mlp import PolicyMLP


def load_bc_into_sac(model, bc_checkpoint: str) -> None:
    """Copy BC MLP trunk + action head into SAC actor mean network."""
    bc_model, _ = PolicyMLP.load(bc_checkpoint, map_location="cpu")
    bc_state = bc_model.state_dict()
    actor = model.policy.actor

    actor.latent_pi[0].weight.data.copy_(bc_state["net.0.weight"])
    actor.latent_pi[0].bias.data.copy_(bc_state["net.0.bias"])
    actor.latent_pi[2].weight.data.copy_(bc_state["net.2.weight"])
    actor.latent_pi[2].bias.data.copy_(bc_state["net.2.bias"])
    actor.mu.weight.data.copy_(bc_state["net.4.weight"])
    actor.mu.bias.data.copy_(bc_state["net.4.bias"])
