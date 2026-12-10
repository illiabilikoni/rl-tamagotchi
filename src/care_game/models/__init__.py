"""Causal transformer actor-critic models (PRD Section 10)."""

from care_game.models.actor_critic import ActorCriticOutput, TransformerActorCritic
from care_game.models.attention import CausalSelfAttentionBlock

__all__ = ["ActorCriticOutput", "CausalSelfAttentionBlock", "TransformerActorCritic"]
