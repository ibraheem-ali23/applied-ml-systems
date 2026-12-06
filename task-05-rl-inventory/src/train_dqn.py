"""Deep Q-Network (NumPy implementation) for the inventory environment.

Components
  * MLP Q-network (2 hidden ReLU layers) with manual back-propagation and the Adam optimiser;
  * experience replay buffer (uniform sampling);
  * target network (hard update every TARGET_UPDATE_STEPS environment steps);
  * Huber loss, epsilon-greedy exploration with linear decay.

Protocol
  * Training episodes use the TRAIN seeds only.
  * Every EVAL_EVERY episodes the greedy network is evaluated on the VALIDATION seeds and the
    best weights are kept (the test seeds are never used for model selection).
  * The selected greedy policy is evaluated once on the held-out TEST seeds used by baselines.py.

Only NumPy is needed (no deep-learning framework), which keeps the setup light and reproducible.

Outputs: models/dqn_weights.npz, reports/metrics/dqn_training_history.csv, dqn_evaluation.csv
and dqn_results.json

Run (after train_qlearning.py):
    python task-05-rl-inventory\\src\\train_dqn.py
"""

from __future__ import annotations

import logging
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

WEIGHTS_PATH = config.TASK_DIR / "models" / "dqn_weights.npz"
HISTORY_PATH = config.METRICS_DIR / "dqn_training_history.csv"
EVALUATION_PATH = config.METRICS_DIR / "dqn_evaluation.csv"
RESULTS_PATH = config.METRICS_DIR / "dqn_results.json"


@dataclass(frozen=True)
class DQNConfig:
    episodes: int = 2_000
    hidden_units: int = 64
    gamma: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50_000
    warmup_steps: int = 1_000
    train_every: int = 2                 # environment steps between gradient updates
    target_update_steps: int = 500       # hard copy of the online weights into the target network
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    exploration_fraction: float = 0.5    # fraction of episodes over which epsilon decays linearly
    grad_clip: float = 10.0
    eval_every: int = 100                # validation frequency (episodes)


# --------------------------------------------------------------------------- #
# Network, optimiser, replay buffer
# --------------------------------------------------------------------------- #
class MLP:
    """Fully connected network: input -> ReLU -> ReLU -> linear Q-values (manual backprop)."""

    def __init__(self, sizes: tuple[int, int, int, int], rng: np.random.Generator | None = None) -> None:
        self.sizes = sizes
        self.params: dict[str, np.ndarray] = {}
        if rng is not None:
            for layer, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:]), start=1):
                self.params[f"W{layer}"] = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
                self.params[f"b{layer}"] = np.zeros(fan_out)
        self._cache: tuple = ()

    def forward(self, x: np.ndarray, keep: bool = False) -> np.ndarray:
        p = self.params
        z1 = x @ p["W1"] + p["b1"]
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ p["W2"] + p["b2"]
        h2 = np.maximum(z2, 0.0)
        q = h2 @ p["W3"] + p["b3"]
        if keep:
            self._cache = (x, z1, h1, z2, h2)
        return q

    def backward(self, grad_q: np.ndarray) -> dict[str, np.ndarray]:
        x, z1, h1, z2, h2 = self._cache
        p = self.params
        grads = {"W3": h2.T @ grad_q, "b3": grad_q.sum(axis=0)}
        grad_h2 = grad_q @ p["W3"].T
        grad_z2 = grad_h2 * (z2 > 0)
        grads["W2"], grads["b2"] = h1.T @ grad_z2, grad_z2.sum(axis=0)
        grad_h1 = grad_z2 @ p["W2"].T
        grad_z1 = grad_h1 * (z1 > 0)
        grads["W1"], grads["b1"] = x.T @ grad_z1, grad_z1.sum(axis=0)
        return grads

    def copy_from(self, other: "MLP") -> None:
        self.params = {name: value.copy() for name, value in other.params.items()}


class Adam:
    def __init__(self, params: dict[str, np.ndarray], learning_rate: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.learning_rate, self.beta1, self.beta2, self.eps = learning_rate, beta1, beta2, eps
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for name, grad in grads.items():
            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * grad**2
            m_hat = self.m[name] / (1 - self.beta1**self.t)
            v_hat = self.v[name] / (1 - self.beta2**self.t)
            params[name] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)


class ReplayBuffer:
    """Fixed-size circular buffer with uniform sampling."""

    def __init__(self, capacity: int, observation_dim: int) -> None:
        self.capacity, self.size, self.position = capacity, 0, 0
        self.states = np.zeros((capacity, observation_dim))
        self.next_states = np.zeros((capacity, observation_dim))
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity)
        self.dones = np.zeros(capacity)

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        index = self.position
        self.states[index], self.next_states[index] = state, next_state
        self.actions[index], self.rewards[index], self.dones[index] = action, reward, float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
        indices = rng.integers(0, self.size, size=batch_size)
        return self.states[indices], self.actions[indices], self.rewards[indices], self.next_states[indices], self.dones[indices]


# --------------------------------------------------------------------------- #
# Features and policy
# --------------------------------------------------------------------------- #
def encode_observation(env: InventoryEnv, observation: np.ndarray) -> np.ndarray:
    """Scaled network input: on-hand and pipeline / capacity, week fraction and its sin / cos."""
    week = float(observation[-1])
    angle = 2 * np.pi * week / env.cfg.season_length
    stock = observation[:-1] / env.capacity
    return np.concatenate([stock, [week / env.cfg.season_length, np.sin(angle), np.cos(angle)]])


def observation_dim(env: InventoryEnv) -> int:
    return env.observation_size - 1 + 3


class DQNPolicy(Policy):
    """Greedy policy of a trained Q-network."""

    name = "dqn"

    def __init__(self, env: InventoryEnv, network: MLP) -> None:
        super().__init__(env)
        self.network = network

    def act(self, observation: np.ndarray) -> int:
        return int(np.argmax(self.network.forward(encode_observation(self.env, observation)[None, :])[0]))


def network_sizes(env: InventoryEnv, hidden_units: int) -> tuple[int, int, int, int]:
    return (observation_dim(env), hidden_units, hidden_units, env.n_actions)


def load_dqn_policy(env: InventoryEnv, product: str) -> DQNPolicy:
    """Rebuild a saved network (weights are stored in models/dqn_weights.npz)."""
    with np.load(WEIGHTS_PATH) as weights:
        params = {name: weights[f"{product}_{name}"] for name in ("W1", "b1", "W2", "b2", "W3", "b3")}
    sizes = (params["W1"].shape[0], params["W1"].shape[1], params["W2"].shape[1], params["W3"].shape[1])
    network = MLP(sizes)
    network.params = params
    return DQNPolicy(env, network)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_agent(env: InventoryEnv, product: str, cfg: DQNConfig) -> dict:
    """Train on the TRAIN seeds; keep the weights with the best validation reward."""
    rng = np.random.default_rng(AGENT_SEED)
    sizes = network_sizes(env, cfg.hidden_units)
    online, target = MLP(sizes, rng), MLP(sizes)
    target.copy_from(online)
    optimizer = Adam(online.params, cfg.learning_rate)
    buffer = ReplayBuffer(cfg.buffer_size, sizes[0])
    history = TrainingHistory(product, "dqn")
    reward_scale = env.cfg.unit_price * env.mean_demand  # rough weekly revenue; keeps targets near 1
    decay_episodes = cfg.exploration_fraction * cfg.episodes

    best_params = {name: value.copy() for name, value in online.params.items()}
    best_validation, best_episode, total_steps = -np.inf, 0, 0

    for episode in range(cfg.episodes):
        epsilon = max(cfg.epsilon_min, cfg.epsilon_start - (cfg.epsilon_start - cfg.epsilon_min) * episode / decay_episodes)
        observation, _ = env.reset(seed=sample_training_seed(rng))
        features = encode_observation(env, observation)
        stats = new_episode_stats()
        while True:
            if rng.random() < epsilon:
                action = int(rng.integers(env.n_actions))
            else:
                action = int(np.argmax(online.forward(features[None, :])[0]))
            observation, reward, terminated, truncated, info = env.step(action)
            next_features = encode_observation(env, observation)
            done = terminated or truncated
            buffer.add(features, action, reward / reward_scale, next_features, done)
            accumulate(stats, reward, info)
            features = next_features
            total_steps += 1

            if buffer.size >= cfg.warmup_steps and total_steps % cfg.train_every == 0:
                states, actions, rewards, next_states, dones = buffer.sample(cfg.batch_size, rng)
                targets = rewards + cfg.gamma * (1.0 - dones) * target.forward(next_states).max(axis=1)
                q_values = online.forward(states, keep=True)
                td_error = q_values[np.arange(cfg.batch_size), actions] - targets
                grad_q = np.zeros_like(q_values)
                grad_q[np.arange(cfg.batch_size), actions] = np.clip(td_error, -1.0, 1.0) / cfg.batch_size  # Huber gradient
                grads = online.backward(grad_q)
                norm = np.sqrt(sum(float((g**2).sum()) for g in grads.values()))
                if norm > cfg.grad_clip:
                    grads = {name: g * cfg.grad_clip / norm for name, g in grads.items()}
                optimizer.step(online.params, grads)
            if total_steps % cfg.target_update_steps == 0:
                target.copy_from(online)
            if done:
                break
        history.add(stats, epsilon)

        if (episode + 1) % cfg.eval_every == 0:
            metrics, _ = evaluate_policy(env, DQNPolicy(env, online), config.VALIDATION_SEEDS)
            history.add_validation(episode + 1, metrics["mean_reward"])
            if metrics["mean_reward"] > best_validation:
                best_params = {name: value.copy() for name, value in online.params.items()}
                best_validation, best_episode = metrics["mean_reward"], episode + 1

    best = MLP(sizes)
    best.params = best_params
    return {"network": best, "history": history, "best_episode": best_episode, "best_validation_reward": float(best_validation), "steps": total_steps}


def main() -> None:
    configure_logging()
    cfg = DQNConfig()
    profiles, _ = load_demand_profiles()
    started = time.time()
    weights, rows, details, histories = {}, [], {}, []

    for profile in profiles:
        env = InventoryEnv(profile)
        result = train_agent(env, profile.name, cfg)
        metrics, _ = evaluate_policy(env, DQNPolicy(env, result["network"]), config.TEST_SEEDS)
        for name, value in result["network"].params.items():
            weights[f"{profile.name}_{name}"] = value
        histories.append(result["history"].to_frame())
        rows.append({"policy": "dqn", "product": profile.name, "parameters": f"best_episode={result['best_episode']}", **metrics})
        details[profile.name] = {
            "best_checkpoint_episode": result["best_episode"],
            "best_validation_reward": round(result["best_validation_reward"], 4),
            "network_sizes": list(result["network"].sizes),
            "environment_steps": result["steps"],
            "test_metrics": metrics,
        }
        logger.info("%s: validation %.1f at episode %d, test %.1f (%.0fs elapsed)", profile.name, result["best_validation_reward"], result["best_episode"], metrics["mean_reward"], time.time() - started)

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WEIGHTS_PATH, **weights)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(histories, ignore_index=True).to_csv(HISTORY_PATH, index=False)
    evaluation = pd.DataFrame(rows).round(4)
    evaluation.to_csv(EVALUATION_PATH, index=False)
    save_json(
        {
            "agent": "DQN (NumPy MLP, experience replay, target network)",
            "hyper_parameters": asdict(cfg),
            "input_features": "on-hand and pipeline / capacity, week / 52, sin and cos of the week angle",
            "protocol": {
                "training_seeds": "TRAIN seeds only (sampled with replacement)",
                "model_selection": f"best greedy validation reward, checked every {cfg.eval_every} episodes",
                "test_evaluation": "greedy policy on the same held-out TEST seeds as the baselines, evaluated once",
                "reward_scaling": "rewards divided by unit_price * mean weekly demand during training only",
            },
            "per_product": details,
            "runtime_seconds": round(time.time() - started, 1),
        },
        RESULTS_PATH,
    )

    show = ["product", "mean_reward", "std_reward", "fill_rate_pct", "stockout_rate_pct", "mean_holding_cost", "mean_on_hand"]
    print(f"\n=== DQN on {len(config.TEST_SEEDS)} held-out test seeds ===")
    print(evaluation[show].round(2).to_string(index=False))
    print("\nAverage over products:", evaluation[show[1:]].mean().round(2).to_dict())
    for product, info in details.items():
        print(f"  {product}: best checkpoint episode {info['best_checkpoint_episode']} of {cfg.episodes}")
    print(f"\nRuntime: {time.time() - started:.0f}s | weights: {WEIGHTS_PATH} | metrics: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()