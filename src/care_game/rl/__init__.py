"""Independent PPO training primitives (PRD Section 11)."""

from care_game.rl.buffer import ActorRolloutBuffer, RolloutMinibatch, RolloutTensors
from care_game.rl.collector import CollectorPhase, SequentialRolloutCollector
from care_game.rl.gae import GAEResult, compute_gae
from care_game.rl.ppo import PPOLossMetrics, ppo_update_actor

__all__ = [
    "ActorRolloutBuffer",
    "CollectorPhase",
    "GAEResult",
    "PPOLossMetrics",
    "RolloutMinibatch",
    "RolloutTensors",
    "SequentialRolloutCollector",
    "compute_gae",
    "ppo_update_actor",
]
