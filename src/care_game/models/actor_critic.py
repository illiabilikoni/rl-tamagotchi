"""Independent causal transformer actor-critic network (PRD Section 10)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from care_game.config import ModelConfig
from care_game.models.attention import CausalSelfAttentionBlock


@dataclass(frozen=True)
class ActorCriticOutput:
    """Outputs from TransformerActorCritic forward pass."""

    logits: torch.Tensor
    values: torch.Tensor
    attentions: tuple[torch.Tensor, ...] | None = None


class TransformerActorCritic(nn.Module):
    """Per-actor causal transformer actor-critic (no weight sharing across roles).

    Token embedding at position t is the sum of:
    1. Projected observation vector
    2. Previous-own-action embedding (including START token)
    3. Previous-own-reward scalar projection
    4. Learned relative window-position embedding (length K=32)

    Note: previous action/reward tokens MUST NOT include the action/reward
    currently being predicted.
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        model_config: ModelConfig,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.model_config = model_config

        d_model = model_config.d_model
        self.start_action_id = num_actions

        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.prev_action_emb = nn.Embedding(num_actions + 1, d_model)
        self.prev_reward_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Embedding(model_config.history_window, d_model)

        # Independently instantiated blocks (never clone shared weights).
        self.blocks = nn.ModuleList(
            [
                CausalSelfAttentionBlock(
                    d_model=d_model,
                    n_heads=model_config.n_heads,
                    ffn_width=model_config.ffn_width,
                    dropout=model_config.dropout,
                )
                for _ in range(model_config.n_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.policy_head = nn.Linear(d_model, num_actions)
        self.value_head = nn.Linear(d_model, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize layers independently; small policy head init near uniform legal actions."""
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)

    def forward(
        self,
        obs_seq: torch.Tensor,
        prev_action_seq: torch.Tensor,
        prev_reward_seq: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        return_attentions: bool = False,
    ) -> ActorCriticOutput:
        """Compute policy logits [B, A] and value estimate [B] from left-padded windows."""
        raise NotImplementedError("Implement token assembly, causal masking, and head readout.")

    @staticmethod
    def mask_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        """Apply boolean legal action mask [B, A] to policy logits."""
        raise NotImplementedError("Implement masked logits helper.")
