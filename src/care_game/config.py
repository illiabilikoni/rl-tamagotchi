"""Typed configuration models and YAML loader (PRD Sections 5, 9, 10, 11, 13)."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ParentObservationPreset(StrEnum):
    """Supported parent observation presets (PRD Section 9)."""

    DEBUG_FULL = "debug_full"
    MAIN_PARTIAL = "main_partial"


class UpdateMode(StrEnum):
    """Supported IPPO actor update schedules (PRD Section 11)."""

    SIMULTANEOUS = "simultaneous"
    ALTERNATING = "alternating"


class WorldConfig(BaseModel):
    """Simulator rules and initial state defaults (PRD Section 5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    platform_start_distance: int = Field(default=3, ge=0, le=3)
    initial_hunger: float = Field(default=0.30, ge=0.0, le=1.0)
    initial_boredom: float = Field(default=0.30, ge=0.0, le=1.0)
    initial_fullness: float = Field(default=0.10, ge=0.0, le=1.0)
    initial_parent_energy: float = Field(default=1.00, ge=0.0, le=1.0)
    initial_food_portions: int = Field(default=2, ge=0)
    initial_refill_phase: int = Field(default=0, ge=0)

    hunger_growth: float = Field(default=0.02, ge=0.0)
    boredom_growth: float = Field(default=0.02, ge=0.0)
    digestion: float = Field(default=0.03, ge=0.0)
    play_boredom_reduction: float = Field(default=0.25, ge=0.0)
    meal_hunger_reduction: float = Field(default=0.60, ge=0.0)
    meal_boredom_reduction: float = Field(default=0.10, ge=0.0)
    meal_fullness_increase: float = Field(default=0.35, ge=0.0)

    food_capacity: int = Field(default=2, ge=1)
    food_refill_interval: int = Field(default=15, ge=1)

    fall_probability: float = Field(default=0.10, ge=0.0, le=1.0)
    steadied_fall_probability: float = Field(default=0.005, ge=0.0, le=1.0)
    injury_ticks: int = Field(default=5, ge=1)
    fall_cry_ticks: int = Field(default=4, ge=1)

    crying_start_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    crying_stop_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    crying_extra_hunger: float = Field(default=0.005, ge=0.0)
    crying_extra_boredom: float = Field(default=0.005, ge=0.0)
    calm_ticks: int = Field(default=2, ge=1)
    calm_multiplier: float = Field(default=0.25, ge=0.0, le=1.0)

    energy_recovery_on_wait: float = Field(default=0.05, ge=0.0, le=1.0)
    calm_cost: float = Field(default=0.05, ge=0.0, le=1.0)
    steady_cost: float = Field(default=0.03, ge=0.0, le=1.0)
    help_down_cost: float = Field(default=0.08, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> WorldConfig:
        if self.initial_food_portions > self.food_capacity:
            raise ValueError("initial_food_portions cannot exceed food_capacity")
        if self.initial_refill_phase >= self.food_refill_interval:
            raise ValueError("initial_refill_phase must be < food_refill_interval")
        if self.crying_stop_threshold > self.crying_start_threshold:
            raise ValueError("crying_stop_threshold must be <= crying_start_threshold")
        return self


class RewardConfig(BaseModel):
    """Reward parameters (PRD Section 8)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    overfull_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    overfull_coefficient: float = Field(default=5.0, ge=0.0)
    child_fall_penalty: float = Field(default=1.0, ge=0.0)
    parent_energy_coefficient: float = Field(default=0.10, ge=0.0)
    shared_reward_benchmark: bool = False


class ObservationConfig(BaseModel):
    """Observation preset configuration (PRD Section 9)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    parent_preset: ParentObservationPreset = ParentObservationPreset.MAIN_PARTIAL


class ModelConfig(BaseModel):
    """Causal transformer actor-critic hyperparameters (PRD Section 10)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    history_window: int = Field(default=32, ge=1)
    d_model: int = Field(default=64, ge=8)
    n_layers: int = Field(default=2, ge=1)
    n_heads: int = Field(default=4, ge=1)
    ffn_width: int = Field(default=256, ge=8)
    dropout: float = Field(default=0.0, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def _validate_head_divisibility(self) -> ModelConfig:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        return self


class TrainingConfig(BaseModel):
    """Independent PPO training defaults (PRD Section 11)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    worlds: int = Field(default=32, ge=1)
    rollout_rounds: int = Field(default=128, ge=1)
    gamma: float = Field(default=0.99, ge=0.0, le=1.0)
    gae_lambda: float = Field(default=0.95, ge=0.0, le=1.0)
    learning_rate: float = Field(default=0.0003, gt=0.0)
    adam_epsilon: float = Field(default=0.00001, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    ppo_clip: float = Field(default=0.2, gt=0.0, lt=1.0)
    epochs: int = Field(default=4, ge=1)
    minibatch_size: int = Field(default=256, ge=1)
    value_loss_coefficient: float = Field(default=0.5, ge=0.0)
    entropy_coefficient: float = Field(default=0.01, ge=0.0)
    max_grad_norm: float = Field(default=0.5, gt=0.0)
    target_kl: float = Field(default=0.02, gt=0.0)
    normalize_advantages_per_actor: bool = True
    reward_normalization: bool = False
    update_mode: UpdateMode = UpdateMode.SIMULTANEOUS
    alternating_updates_per_actor: int = Field(default=5, ge=1)
    total_rounds_budget: int = Field(default=1_000_000, ge=1)
    external_reset_interval_rounds: int | None = Field(default=None, ge=1)


class EvaluationConfig(BaseModel):
    """Frozen evaluation settings (PRD Section 13)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    eval_every_updates: int = Field(default=25, ge=1)
    eval_worlds: int = Field(default=10, ge=1)
    eval_rounds: int = Field(default=2000, ge=1)
    eval_warmup_discard_rounds: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def _validate_warmup(self) -> EvaluationConfig:
        if self.eval_warmup_discard_rounds >= self.eval_rounds:
            raise ValueError("eval_warmup_discard_rounds must be < eval_rounds")
        return self


class RuntimeConfig(BaseModel):
    """Filesystem and telemetry runtime settings (PRD Sections 14, 15)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    runs_dir: str = "runs"
    checkpoint_every_updates: int = Field(default=25, ge=1)
    telemetry_db_name: str = "telemetry.sqlite3"


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    config_version: str = "1.0"
    experiment_name: str = "default"
    seed: int = Field(default=0, ge=0)
    world: WorldConfig = Field(default_factory=WorldConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    observation: ObservationConfig = Field(default_factory=ObservationConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return ExperimentConfig.model_validate(raw)


def config_hash(config: ExperimentConfig) -> str:
    """Return a deterministic SHA-256 hash for versioned experiment configs."""
    canonical = json.dumps(
        config.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
