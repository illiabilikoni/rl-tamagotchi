"""Independent causal transformer actor-critic network (PRD Section 10)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributions import Categorical

from care_game.config import ModelConfig
from care_game.models.attention import CausalSelfAttentionBlock


@dataclass(frozen=True)
class ActorCriticOutput:
    """Outputs from TransformerActorCritic forward pass."""

    logits: torch.Tensor
    values: torch.Tensor
    attentions: tuple[torch.Tensor, ...] | None = None


@dataclass(frozen=True)
class SampledActions:
    """Action sample, log-probability, value estimate, and masked logits."""

    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    logits: torch.Tensor
    attentions: tuple[torch.Tensor, ...] | None = None


@dataclass(frozen=True)
class EvaluatedActions:
    """Re-evaluated log-probability, entropy, value estimate, and masked logits."""

    log_probs: torch.Tensor
    entropy: torch.Tensor
    values: torch.Tensor
    logits: torch.Tensor
    attentions: tuple[torch.Tensor, ...] | None = None


class TransformerActorCritic(nn.Module):
    """Per-actor causal transformer actor-critic (no weight sharing across roles).

    Token embedding at position t is the sum of:
    1. Projected observation vector
    2. Previous-own-action embedding (including START token = num_actions)
    3. Previous-own-reward scalar projection
    4. Learned relative window-position embedding (length K=32, right-aligned)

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
        nn.init.orthogonal_(self.obs_proj.weight, gain=1.0)
        nn.init.zeros_(self.obs_proj.bias)
        nn.init.normal_(self.prev_action_emb.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.prev_reward_proj.weight, gain=1.0)
        nn.init.zeros_(self.prev_reward_proj.bias)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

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
        if obs_seq.ndim != 3:
            raise ValueError(f"Expected 3D obs_seq [B, T, D], got {tuple(obs_seq.shape)}")
        batch_size, seq_len, obs_dim = obs_seq.shape
        if obs_dim != self.obs_dim:
            raise ValueError(f"Expected obs_dim={self.obs_dim}, got {obs_dim}")
        if seq_len < 1 or seq_len > self.model_config.history_window:
            raise ValueError(
                f"seq_len must be in [1, {self.model_config.history_window}], got {seq_len}"
            )
        if prev_action_seq.shape != (batch_size, seq_len):
            raise ValueError(
                "prev_action_seq must have shape "
                f"({batch_size}, {seq_len}), got {tuple(prev_action_seq.shape)}"
            )
        if prev_reward_seq.ndim == 2 and prev_reward_seq.shape == (batch_size, seq_len):
            prev_reward_in = prev_reward_seq.unsqueeze(-1)
        elif prev_reward_seq.ndim == 3 and prev_reward_seq.shape == (batch_size, seq_len, 1):
            prev_reward_in = prev_reward_seq
        else:
            raise ValueError(
                "prev_reward_seq must have shape "
                f"({batch_size}, {seq_len}) or ({batch_size}, {seq_len}, 1), "
                f"got {tuple(prev_reward_seq.shape)}"
            )
        if valid_mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"valid_mask must have shape ({batch_size}, {seq_len}), "
                f"got {tuple(valid_mask.shape)}"
            )

        valid_bool = valid_mask.to(device=obs_seq.device, dtype=torch.bool)
        if not bool(valid_bool.any(dim=-1).all()):
            raise ValueError("Every sequence in the batch must contain at least one valid token.")

        obs_float = obs_seq.to(dtype=torch.float32)
        prev_action_idx = prev_action_seq.to(device=obs_seq.device, dtype=torch.long)
        if bool((prev_action_idx < 0).any() or (prev_action_idx > self.start_action_id).any()):
            raise ValueError(
                f"prev_action_seq IDs must be in [0, {self.start_action_id}]"
            )
        prev_reward_float = prev_reward_in.to(device=obs_seq.device, dtype=torch.float32)

        # Right-aligned relative positions so the newest token is always at K - 1,
        # ensuring left-padding invariance across window lengths 1..K.
        start_pos = self.model_config.history_window - seq_len
        rel_positions = torch.arange(
            start_pos,
            self.model_config.history_window,
            device=obs_seq.device,
            dtype=torch.long,
        )

        hidden = (
            self.obs_proj(obs_float)
            + self.prev_action_emb(prev_action_idx)
            + self.prev_reward_proj(prev_reward_float)
            + self.pos_emb(rel_positions).unsqueeze(0)
        )
        hidden = hidden * valid_bool.unsqueeze(-1).to(dtype=hidden.dtype)

        key_padding_mask = ~valid_bool
        attentions: list[torch.Tensor] | None = [] if return_attentions else None

        for block in self.blocks:
            hidden, attn_weights = block(
                hidden,
                attn_mask=None,
                key_padding_mask=key_padding_mask,
                return_attn_weights=return_attentions,
            )
            if attentions is not None and attn_weights is not None:
                attentions.append(attn_weights)

        if bool(valid_bool[:, -1].all()):
            last_hidden = hidden[:, -1, :]
        else:
            last_idx = valid_bool.long().cumsum(dim=-1).argmax(dim=-1)
            batch_idx = torch.arange(batch_size, device=obs_seq.device)
            last_hidden = hidden[batch_idx, last_idx, :]

        last_hidden = self.final_ln(last_hidden)
        logits = self.policy_head(last_hidden)
        values = self.value_head(last_hidden).squeeze(-1)

        return ActorCriticOutput(
            logits=logits,
            values=values,
            attentions=tuple(attentions) if attentions is not None else None,
        )

    @staticmethod
    def mask_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        """Apply boolean legal action mask [B, A] to policy logits."""
        if legal_mask.shape != logits.shape:
            raise ValueError(
                f"legal_mask must have shape {tuple(logits.shape)}, "
                f"got {tuple(legal_mask.shape)}"
            )
        legal_bool = legal_mask.to(device=logits.device, dtype=torch.bool)
        if not bool(legal_bool.any(dim=-1).all()):
            raise ValueError("Every row in legal_mask must have at least one legal action.")
        return logits.masked_fill(~legal_bool, float("-inf"))

    def sample_actions(
        self,
        obs_seq: torch.Tensor,
        prev_action_seq: torch.Tensor,
        prev_reward_seq: torch.Tensor,
        valid_mask: torch.Tensor,
        legal_mask: torch.Tensor,
        *,
        greedy: bool = False,
        generator: torch.Generator | None = None,
        return_attentions: bool = False,
    ) -> SampledActions:
        """Sample legal actions (or take greedy argmax) and return log-probs and values."""
        output = self.forward(
            obs_seq,
            prev_action_seq,
            prev_reward_seq,
            valid_mask,
            return_attentions=return_attentions,
        )
        masked_logits = self.mask_logits(output.logits, legal_mask)
        dist = Categorical(logits=masked_logits)

        if greedy:
            actions = masked_logits.argmax(dim=-1)
        elif generator is not None:
            actions = torch.multinomial(dist.probs, num_samples=1, generator=generator).squeeze(-1)
        else:
            actions = dist.sample()

        log_probs = dist.log_prob(actions)
        return SampledActions(
            actions=actions,
            log_probs=log_probs,
            values=output.values,
            logits=masked_logits,
            attentions=output.attentions,
        )

    def evaluate_actions(
        self,
        obs_seq: torch.Tensor,
        prev_action_seq: torch.Tensor,
        prev_reward_seq: torch.Tensor,
        valid_mask: torch.Tensor,
        legal_mask: torch.Tensor,
        actions: torch.Tensor,
        *,
        return_attentions: bool = False,
    ) -> EvaluatedActions:
        """Re-evaluate log-probs, entropy, and values for previously chosen legal actions."""
        output = self.forward(
            obs_seq,
            prev_action_seq,
            prev_reward_seq,
            valid_mask,
            return_attentions=return_attentions,
        )
        masked_logits = self.mask_logits(output.logits, legal_mask)
        action_ids = actions.to(device=masked_logits.device, dtype=torch.long)
        if action_ids.shape != (masked_logits.shape[0],):
            raise ValueError(
                f"actions must have shape ({masked_logits.shape[0]},), "
                f"got {tuple(action_ids.shape)}"
            )
        legal_bool = legal_mask.to(device=masked_logits.device, dtype=torch.bool)
        selected_legal = legal_bool.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
        if not bool(selected_legal.all()):
            raise ValueError("Cannot evaluate illegal action under legal_mask.")

        dist = Categorical(logits=masked_logits)
        return EvaluatedActions(
            log_probs=dist.log_prob(action_ids),
            entropy=dist.entropy(),
            values=output.values,
            logits=masked_logits,
            attentions=output.attentions,
        )
