"""Shared helpers for the RL agents: seeds, evaluation, episode statistics and training history."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from baselines import Policy, run_episode, summarize
from env import InventoryEnv

AGENT_SEED = 42
BLOCK_SIZE = 50  # training episodes averaged into one history row


def sample_training_seed(rng: np.random.Generator) -> int:
    """Pick the demand seed of a training episode from the TRAIN seeds only."""
    return int(rng.choice(config.TRAIN_SEEDS))


def evaluate_episodes(env: InventoryEnv, policy: Policy, seeds) -> list[dict]:
    """Run ``policy`` greedily on ``seeds``; returns the accumulated statistics of every episode."""
    return [{"seed": int(seed), **run_episode(env, policy, seed)} for seed in seeds]


def evaluate_policy(env: InventoryEnv, policy: Policy, seeds) -> tuple[dict, np.ndarray]:
    """Run ``policy`` greedily on ``seeds``; returns (summary metrics, per-episode rewards).

    Uses exactly the same episode runner and metric definitions as the baselines.
    """
    episodes = evaluate_episodes(env, policy, seeds)
    return summarize(episodes), np.array([episode["reward"] for episode in episodes])


def new_episode_stats() -> dict:
    return {"reward": 0.0, "ordering_cost": 0.0, "holding_cost": 0.0, "shortage_cost": 0.0, "lost": 0}


def accumulate(stats: dict, reward: float, info: dict) -> None:
    stats["reward"] += reward
    stats["ordering_cost"] += info["ordering_cost"]
    stats["holding_cost"] += info["holding_cost"]
    stats["shortage_cost"] += info["shortage_cost"]
    stats["lost"] += info["lost_sales"]


class TrainingHistory:
    """Collects training-episode statistics and reports block means (one row per BLOCK_SIZE episodes)."""

    def __init__(self, product: str, agent: str) -> None:
        self.product, self.agent = product, agent
        self.episodes: list[dict] = []
        self.epsilons: list[float] = []
        self.validation: dict[int, float] = {}

    def add(self, stats: dict, epsilon: float) -> None:
        self.episodes.append(stats)
        self.epsilons.append(epsilon)

    def add_validation(self, episode_number: int, mean_reward: float) -> None:
        self.validation[episode_number] = mean_reward

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for start in range(0, len(self.episodes), BLOCK_SIZE):
            block = self.episodes[start:start + BLOCK_SIZE]
            end = start + len(block)
            row = {
                "product": self.product,
                "agent": self.agent,
                "episode_end": end,
                "epsilon": float(np.mean(self.epsilons[start:end])),
            }
            for key in ("reward", "ordering_cost", "holding_cost", "shortage_cost", "lost"):
                row[f"mean_{key}"] = float(np.mean([episode[key] for episode in block]))
            in_block = [value for number, value in self.validation.items() if start < number <= end]
            row["validation_reward"] = float(in_block[-1]) if in_block else float("nan")
            rows.append(row)
        return pd.DataFrame(rows).round(4)
