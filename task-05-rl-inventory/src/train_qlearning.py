"""Tabular Q-learning for the inventory environment.

State discretization (per product, relative to its order step ``Delta``)
  * on-hand bin   : on_hand // Delta                     (0 .. capacity // Delta)
  * pipeline bin  : units in transit // Delta            (0 .. max_order // Delta)
  * season phase  : week_of_year // PHASE_WEEKS          (13 phases of 4 weeks)

Learning
  * epsilon-greedy exploration with exponential decay, step size decaying per episode,
    gamma = 0.99, the last week of an episode is terminal (finite horizon);
  * training episodes use the TRAIN seeds only;
  * every EVAL_EVERY episodes the greedy policy is evaluated on the VALIDATION seeds and the
    best Q-table is kept (model selection never touches the test seeds);
  * the selected greedy policy is evaluated once on the held-out TEST seeds used by baselines.py.

Outputs: models/qlearning_qtables.npz, reports/metrics/qlearning_training_history.csv,
qlearning_evaluation.csv and qlearning_results.json

Run (after baselines.py):
    python task-05-rl-inventory\\src\\train_qlearning.py
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

import config
from baselines import Policy
from data_loader import load_demand_profiles
from env import InventoryEnv
from rl_common import AGENT_SEED, TrainingHistory, accumulate, evaluate_policy, new_episode_stats, sample_training_seed
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

PHASE_WEEKS = 4
QTABLE_PATH = config.TASK_DIR / "models" / "qlearning_qtables.npz"
HISTORY_PATH = config.METRICS_DIR / "qlearning_training_history.csv"
EVALUATION_PATH = config.METRICS_DIR / "qlearning_evaluation.csv"
RESULTS_PATH = config.METRICS_DIR / "qlearning_results.json"


@dataclass(frozen=True)
class QLearningConfig:
    episodes: int = 20_000
    gamma: float = 0.99
    alpha_start: float = 0.3
    alpha_min: float = 0.03
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    exploration_fraction: float = 0.6   # fraction of episodes over which epsilon decays to its minimum
    eval_every: int = 1_000             # validation frequency (episodes)


class StateDiscretizer:
    """Maps an observation to a flat state index (on-hand bin, pipeline bin, season phase)."""

    def __init__(self, env: InventoryEnv, phase_weeks: int = PHASE_WEEKS) -> None:
        self.unit = env.order_step
        self.phase_weeks = phase_weeks
        self.n_on_hand = env.capacity // self.unit + 1
        self.n_pipeline = min(env.max_order, env.capacity) // self.unit + 1
        self.n_phase = math.ceil(env.cfg.season_length / phase_weeks)
        self.n_states = self.n_on_hand * self.n_pipeline * self.n_phase

    def index(self, observation: np.ndarray) -> int:
        on_hand = min(int(observation[0]) // self.unit, self.n_on_hand - 1)
        pipeline = min(int(observation[1:-1].sum()) // self.unit, self.n_pipeline - 1)
        phase = min(int(observation[-1]) // self.phase_weeks, self.n_phase - 1)
        return (on_hand * self.n_pipeline + pipeline) * self.n_phase + phase


class QTablePolicy(Policy):
    """Greedy policy of a learned Q-table (states never visited default to 'do not order')."""

    name = "q_learning"

    def __init__(self, env: InventoryEnv, q_table: np.ndarray, discretizer: StateDiscretizer | None = None) -> None:
        super().__init__(env)
        self.q_table = q_table
        self.discretizer = discretizer or StateDiscretizer(env)

    def act(self, observation: np.ndarray) -> int:
        return int(np.argmax(self.q_table[self.discretizer.index(observation)]))


def train_agent(env: InventoryEnv, product: str, cfg: QLearningConfig) -> dict:
    """Train on the TRAIN seeds; keep the Q-table with the best validation reward."""
    rng = np.random.default_rng(AGENT_SEED)
    discretizer = StateDiscretizer(env)
    q_table = np.zeros((discretizer.n_states, env.n_actions))
    visits = np.zeros_like(q_table, dtype=np.int64)
    history = TrainingHistory(product, "q_learning")

    epsilon_decay = (cfg.epsilon_min / cfg.epsilon_start) ** (1.0 / (cfg.exploration_fraction * cfg.episodes))
    alpha_decay = (cfg.alpha_min / cfg.alpha_start) ** (1.0 / cfg.episodes)
    best_q, best_validation, best_episode = q_table.copy(), -np.inf, 0

    for episode in range(cfg.episodes):
        epsilon = max(cfg.epsilon_min, cfg.epsilon_start * epsilon_decay**episode)
        alpha = max(cfg.alpha_min, cfg.alpha_start * alpha_decay**episode)
        observation, _ = env.reset(seed=sample_training_seed(rng))
        state = discretizer.index(observation)
        stats = new_episode_stats()
        while True:
            if rng.random() < epsilon:
                action = int(rng.integers(env.n_actions))
            else:
                action = int(np.argmax(q_table[state]))
            observation, reward, terminated, truncated, info = env.step(action)
            next_state = discretizer.index(observation)
            done = terminated or truncated
            target = reward if done else reward + cfg.gamma * q_table[next_state].max()
            q_table[state, action] += alpha * (target - q_table[state, action])
            visits[state, action] += 1
            accumulate(stats, reward, info)
            state = next_state
            if done:
                break
        history.add(stats, epsilon)

        if (episode + 1) % cfg.eval_every == 0:
            metrics, _ = evaluate_policy(env, QTablePolicy(env, q_table, discretizer), config.VALIDATION_SEEDS)
            history.add_validation(episode + 1, metrics["mean_reward"])
            if metrics["mean_reward"] > best_validation:
                best_q, best_validation, best_episode = q_table.copy(), metrics["mean_reward"], episode + 1

    return {
        "q_table": best_q,
        "visits": visits,
        "discretizer": discretizer,
        "history": history,
        "best_episode": best_episode,
        "best_validation_reward": float(best_validation),
    }


def main() -> None:
    configure_logging()
    cfg = QLearningConfig()
    profiles, _ = load_demand_profiles()
    started = time.time()
    tables, rows, details, histories = {}, [], {}, []

    for profile in profiles:
        env = InventoryEnv(profile)
        result = train_agent(env, profile.name, cfg)
        policy = QTablePolicy(env, result["q_table"], result["discretizer"])
        metrics, _ = evaluate_policy(env, policy, config.TEST_SEEDS)

        visited = int((result["visits"].sum(axis=1) > 0).sum())
        tables[f"q_{profile.name}"] = result["q_table"]
        tables[f"visits_{profile.name}"] = result["visits"]
        histories.append(result["history"].to_frame())
        rows.append({"policy": "q_learning", "product": profile.name, "parameters": f"best_episode={result['best_episode']}", **metrics})
        details[profile.name] = {
            "best_checkpoint_episode": result["best_episode"],
            "best_validation_reward": round(result["best_validation_reward"], 4),
            "n_states": result["discretizer"].n_states,
            "states_visited": visited,
            "state_shape": [result["discretizer"].n_on_hand, result["discretizer"].n_pipeline, result["discretizer"].n_phase],
            "test_metrics": metrics,
        }
        logger.info("%s: validation %.1f at episode %d, test %.1f (%.0fs elapsed)", profile.name, result["best_validation_reward"], result["best_episode"], metrics["mean_reward"], time.time() - started)

    QTABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(QTABLE_PATH, **tables)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(histories, ignore_index=True).to_csv(HISTORY_PATH, index=False)
    evaluation = pd.DataFrame(rows).round(4)
    evaluation.to_csv(EVALUATION_PATH, index=False)
    save_json(
        {
            "agent": "tabular Q-learning",
            "hyper_parameters": asdict(cfg),
            "state_discretization": {
                "on_hand_bin": "on_hand // order_step",
                "pipeline_bin": "units in transit // order_step",
                "season_phase": f"week_of_year // {PHASE_WEEKS}",
            },
            "protocol": {
                "training_seeds": "TRAIN seeds only (sampled with replacement)",
                "model_selection": f"best greedy validation reward, checked every {cfg.eval_every} episodes",
                "test_evaluation": "greedy policy on the same held-out TEST seeds as the baselines, evaluated once",
                "terminal_handling": "the last week of an episode is terminal (no bootstrapping)",
            },
            "per_product": details,
            "runtime_seconds": round(time.time() - started, 1),
        },
        RESULTS_PATH,
    )

    show = ["product", "mean_reward", "std_reward", "fill_rate_pct", "stockout_rate_pct", "mean_holding_cost", "mean_on_hand"]
    print(f"\n=== Tabular Q-learning on {len(config.TEST_SEEDS)} held-out test seeds ===")
    print(evaluation[show].round(2).to_string(index=False))
    print("\nAverage over products:", evaluation[show[1:]].mean().round(2).to_dict())
    for product, info in details.items():
        print(f"  {product}: best checkpoint episode {info['best_checkpoint_episode']}, states visited {info['states_visited']}/{info['n_states']}")
    print(f"\nRuntime: {time.time() - started:.0f}s | models: {QTABLE_PATH} | metrics: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()