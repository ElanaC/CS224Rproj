"""
Full BC init for SAC (Condition C v2).

v1 (condition_c/sac_init.py) only copied BC weights into actor.latent_pi and actor.mu.
The twin Q networks started random, so garbage Q values pulled the actor off the BC
manifold in the first gradient steps. This module also:

  - Initializes the actor's state-dependent log_std head so initial std ~ exp(log_std_init)
    regardless of features. log_std weights are zeroed and bias is set to log_std_init
    (default log(0.1) = -2.3026), giving tight exploration around BC at start.
  - Warm-initializes the two Q networks' obs trunks from the BC trunk weights, leaving
    the action-input slice small/random. This gives the critic a useful feature
    extractor from step 1.

These are weight copies after SB3 has built the SAC model; nothing in the SB3 SAC API
is monkey-patched.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from policy.mlp import PolicyMLP


def _copy_linear(dst: nn.Linear, src_weight: torch.Tensor, src_bias: torch.Tensor) -> None:
    if dst.weight.shape != src_weight.shape:
        raise ValueError(
            f"Shape mismatch: dst Linear weight {tuple(dst.weight.shape)} vs source {tuple(src_weight.shape)}"
        )
    if dst.bias is None or dst.bias.shape != src_bias.shape:
        raise ValueError(
            f"Shape mismatch: dst Linear bias {None if dst.bias is None else tuple(dst.bias.shape)} "
            f"vs source {tuple(src_bias.shape)}"
        )
    dst.weight.data.copy_(src_weight)
    dst.bias.data.copy_(src_bias)


def init_sac_from_bc(
    model,
    bc_checkpoint: str,
    *,
    log_std_init: float = math.log(0.1),
    init_critic: bool = True,
    critic_action_init_scale: float = 1e-3,
) -> dict[str, str]:
    """Initialize SAC actor (and optionally critic) from a BC checkpoint.

    Returns a dict describing what was initialized for logging purposes.
    """
    bc_model, _ = PolicyMLP.load(bc_checkpoint, map_location="cpu")
    bc_state = bc_model.state_dict()

    actor = model.policy.actor
    obs_dim = bc_model.input_dim

    # Actor trunk + mu head.
    _copy_linear(actor.latent_pi[0], bc_state["net.0.weight"], bc_state["net.0.bias"])
    _copy_linear(actor.latent_pi[2], bc_state["net.2.weight"], bc_state["net.2.bias"])
    _copy_linear(actor.mu, bc_state["net.4.weight"], bc_state["net.4.bias"])

    # State-dependent log_std: zero weight + constant bias => log_std == log_std_init at init.
    if isinstance(actor.log_std, nn.Linear):
        with torch.no_grad():
            actor.log_std.weight.zero_()
            actor.log_std.bias.fill_(float(log_std_init))
        log_std_kind = "state-dependent (nn.Linear)"
    elif isinstance(actor.log_std, torch.Tensor):
        with torch.no_grad():
            actor.log_std.fill_(float(log_std_init))
        log_std_kind = "parameter (gSDE-style)"
    else:
        log_std_kind = f"unhandled ({type(actor.log_std).__name__}) — left as-is"

    summary = {
        "actor_latent_pi_0": "copied from BC net.0",
        "actor_latent_pi_2": "copied from BC net.2",
        "actor_mu": "copied from BC net.4",
        "actor_log_std": f"init {log_std_kind}; std={math.exp(log_std_init):.3f}",
    }

    if not init_critic:
        summary["critic"] = "skipped"
        return summary

    # Critic input is [obs; action]. Copy BC trunk into the obs slice of each Q net's first
    # linear layer; leave the action slice small. Second linear layer matches BC's second.
    for qf_idx, qf in enumerate([model.critic.qf0, model.critic.qf1]):
        # Find the linear layers by type so this works whether or not the critic
        # interleaves LayerNorm/Dropout between linears (see condition_c_v2/policies.py).
        linears = [m for m in qf.modules() if isinstance(m, nn.Linear)]
        if len(linears) < 2:
            summary[f"critic_qf{qf_idx}"] = "skipped (unexpected layer types)"
            continue
        first_linear = linears[0]
        second_linear = linears[1]
        in_features = first_linear.in_features
        if in_features < obs_dim:
            summary[f"critic_qf{qf_idx}"] = (
                f"skipped (critic in_features={in_features} < obs_dim={obs_dim})"
            )
            continue
        bc_hidden = bc_state["net.0.weight"].shape[0]
        if first_linear.weight.shape[0] != bc_hidden:
            summary[f"critic_qf{qf_idx}"] = (
                f"skipped (critic hidden={first_linear.weight.shape[0]} != BC hidden={bc_hidden})"
            )
            continue
        with torch.no_grad():
            first_linear.weight[:, :obs_dim].copy_(bc_state["net.0.weight"])
            first_linear.weight[:, obs_dim:].normal_(mean=0.0, std=critic_action_init_scale)
            first_linear.bias.copy_(bc_state["net.0.bias"])
            _copy_linear(second_linear, bc_state["net.2.weight"], bc_state["net.2.bias"])
        summary[f"critic_qf{qf_idx}"] = "obs trunk copied from BC; action slice small-random"

    # Sync target critic to critic after init so it starts coherent.
    model.critic_target.load_state_dict(model.critic.state_dict())
    summary["critic_target"] = "synced to critic"

    return summary
