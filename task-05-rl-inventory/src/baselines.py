"""Classical operations-research baselines for the inventory environment.

Policies
  * random      - uniformly random order level every week (no parameters)
  * constant    - the same order level every week            (level tuned on TRAIN seeds)
  * base_stock  - order up to S on the inventory position    (S tuned on TRAIN seeds)
  * (s, S)      - if position <= s order up to S, else wait  (s, S tuned on TRAIN seeds)

Protocol (no evaluation leakage)
  * Parameters are chosen per product by the highest mean episode reward on the TRAIN seeds only.
  * The chosen policies are then evaluated once on the disjoint, held-out TEST seeds.
  * Demand depends on the seed only, so every policy faces identical demand on a given seed.

Metrics (per episode, then averaged over test episodes)
  * reward         - total episode reward
  * fill rate      - units sold / units demanded
  * stockout rate  - share of weeks with at least one lost unit (service level = 1 - stockout rate)
  * holding cost   - total holding cost per episode
  * on-hand        - mean end-of-week on-hand inventory
  * total cost     - purchase + fixed-order + holding + shortage cost per episode (revenue is not
                     included, so reward = revenue - total cost); every component is reported too
  * end stock      - units on hand or in transit when the episode ends (paid for but never sold)

Outputs: reports/metrics/baseline_comparison.csv and baseline_results.json

Run (after verify_env.py):
    python task-05-rl-inventory\\src\\baselines.py
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

import config
from data_loader import load_demand_profiles
from env import InventoryEnv
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

COMPARISON_PATH = config.METRICS_DIR / "baseline_comparison.csv"
RESULTS_PATH = config.METRICS_DIR / "baseline_results.json"
POLICY_ORDER = ["random", "constant", "base_stock", "s_S"]
POLICY_LABELS = {"random": "Random order", "constant": "Constant order", "base_stock": "Base-stock (order-up-to S)", "s_S": "(s, S) policy"}
RANDOM_POLICY_SEED_OFFSET = 7919
COST_COMPONENTS = ["purchase_cost", "fixed_order_cost", "holding_cost", "shortage_cost"]  # they add up to total_cost
MONEY_KEYS = ["revenue", *COST_COMPONENTS, "ordering_cost", "total_cost"]                  # ordering = purchase + fixed order


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
class Policy:
    """Base class: ``act`` maps an observation to an action index."""

    name = "policy"

    def __init__(self, env: InventoryEnv) -> None:
        self.env = env

    def params(self) -> dict:
        return {}

    def reset(self, seed: int) -> None:
        return None

    def act(self, observation: np.ndarray) -> int:
        raise NotImplementedError

    def _quantity_to_action(self, quantity: float) -> int:
        """Nearest order level for a desired quantity (the environment clips to capacity)."""
        return int(min(self.env.n_actions - 1, max(0, round(quantity / self.env.order_step))))


class RandomPolicy(Policy):
    name = "random"

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed + RANDOM_POLICY_SEED_OFFSET)

    def act(self, observation: np.ndarray) -> int:
        return int(self._rng.integers(0, self.env.n_actions))


class ConstantPolicy(Policy):
    name = "constant"

    def __init__(self, env: InventoryEnv, level: int) -> None:
        super().__init__(env)
        self.level = level

    def params(self) -> dict:
        return {"level": self.level, "quantity": self.level * self.env.order_step}

    def act(self, observation: np.ndarray) -> int:
        return self.level


class BaseStockPolicy(Policy):
    name = "base_stock"

    def __init__(self, env: InventoryEnv, order_up_to: int) -> None:
        super().__init__(env)
        self.order_up_to = order_up_to

    def params(self) -> dict:
        return {"S": self.order_up_to}

    def act(self, observation: np.ndarray) -> int:
        position = InventoryEnv.inventory_position(observation)
        return self._quantity_to_action(self.order_up_to - position)


class SSPolicy(Policy):
    name = "s_S"

    def __init__(self, env: InventoryEnv, reorder_point: int, order_up_to: int) -> None:
        super().__init__(env)
        self.reorder_point = reorder_point
        self.order_up_to = order_up_to

    def params(self) -> dict:
        return {"s": self.reorder_point, "S": self.order_up_to}

    def act(self, observation: np.ndarray) -> int:
        position = InventoryEnv.inventory_position(observation)
        if position > self.reorder_point:
            return 0
        return self._quantity_to_action(self.order_up_to - position)


# --------------------------------------------------------------------------- #
# Episodes and metrics
# --------------------------------------------------------------------------- #
def run_episode(env: InventoryEnv, policy: Policy, seed: int) -> dict:
    """Play one full episode and return its accumulated statistics."""
    observation, _ = env.reset(seed=seed)
    policy.reset(seed)
    stats = {
        "reward": 0.0, "demand": 0, "sales": 0, "lost": 0, "stockout_weeks": 0,
        "on_hand_sum": 0, "orders": 0, "weeks": 0, **{key: 0.0 for key in MONEY_KEYS},
    }
    while True:
        observation, reward, terminated, truncated, info = env.step(policy.act(observation))
        stats["reward"] += reward
        stats["demand"] += info["demand"]
        stats["sales"] += info["sales"]
        stats["lost"] += info["lost_sales"]
        stats["stockout_weeks"] += int(info["lost_sales"] > 0)
        for key in MONEY_KEYS:
            stats[key] += info[key]
        stats["on_hand_sum"] += info["on_hand_end"]
        stats["orders"] += int(info["order_placed"] > 0)
        stats["weeks"] += 1
        if terminated or truncated:
            stats["end_stock"] = InventoryEnv.inventory_position(observation)
            return stats


def mean_reward(env: InventoryEnv, policy: Policy, seeds) -> float:
    return float(np.mean([run_episode(env, policy, seed)["reward"] for seed in seeds]))


def summarize(episodes: list[dict]) -> dict:
    """Aggregate episode statistics into the reported metrics."""
    rewards = np.array([e["reward"] for e in episodes])
    fill_rates = np.array([e["sales"] / e["demand"] if e["demand"] else 1.0 for e in episodes])
    stockout_rates = np.array([e["stockout_weeks"] / e["weeks"] for e in episodes])
    total_costs = np.array([e["total_cost"] for e in episodes])
    return {
        "n_episodes": int(len(episodes)),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std(ddof=1)) if len(rewards) > 1 else 0.0,
        "se_reward": float(rewards.std(ddof=1) / np.sqrt(len(rewards))) if len(rewards) > 1 else 0.0,
        "fill_rate_pct": float(100 * fill_rates.mean()),
        "stockout_rate_pct": float(100 * stockout_rates.mean()),
        "mean_holding_cost": float(np.mean([e["holding_cost"] for e in episodes])),
        "mean_on_hand": float(np.mean([e["on_hand_sum"] / e["weeks"] for e in episodes])),
        "mean_ordering_cost": float(np.mean([e["ordering_cost"] for e in episodes])),
        "mean_orders_per_episode": float(np.mean([e["orders"] for e in episodes])),
        "mean_lost_units": float(np.mean([e["lost"] for e in episodes])),
        "mean_revenue": float(np.mean([e["revenue"] for e in episodes])),
        "mean_total_cost": float(total_costs.mean()),
        "std_total_cost": float(total_costs.std(ddof=1)) if len(total_costs) > 1 else 0.0,
        "se_total_cost": float(total_costs.std(ddof=1) / np.sqrt(len(total_costs))) if len(total_costs) > 1 else 0.0,
        "mean_purchase_cost": float(np.mean([e["purchase_cost"] for e in episodes])),
        "mean_fixed_order_cost": float(np.mean([e["fixed_order_cost"] for e in episodes])),
        "mean_shortage_cost": float(np.mean([e["shortage_cost"] for e in episodes])),
        "mean_end_stock_units": float(np.mean([e["end_stock"] for e in episodes])),
    }


# --------------------------------------------------------------------------- #
# Tuning on TRAIN seeds
# --------------------------------------------------------------------------- #
def level_grid(env: InventoryEnv, include_zero: bool) -> list[int]:
    start = 0 if include_zero else env.order_step
    return list(range(start, env.capacity + 1, env.order_step))


def tune_policy(kind: str, env: InventoryEnv, seeds) -> tuple[Policy, dict]:
    """Grid search on the training seeds; ties keep the smallest parameters."""
    if kind == "random":
        return RandomPolicy(env), {"grid_size": 0, "train_mean_reward": None}

    if kind == "constant":
        candidates = [ConstantPolicy(env, level) for level in range(env.n_actions)]
    elif kind == "base_stock":
        candidates = [BaseStockPolicy(env, order_up_to) for order_up_to in level_grid(env, include_zero=False)]
    elif kind == "s_S":
        reorder_points = level_grid(env, include_zero=True)
        order_up_to_levels = level_grid(env, include_zero=False)
        candidates = [SSPolicy(env, s, S) for s in reorder_points for S in order_up_to_levels if s < S]
    else:
        raise ValueError(f"Unknown policy kind: {kind}")

    best_policy, best_reward = None, -np.inf
    for candidate in candidates:
        reward = mean_reward(env, candidate, seeds)
        if reward > best_reward:
            best_policy, best_reward = candidate, reward
    return best_policy, {"grid_size": len(candidates), "train_mean_reward": float(best_reward)}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    configure_logging()
    train_seeds, test_seeds = config.TRAIN_SEEDS, config.TEST_SEEDS
    if set(train_seeds) & set(test_seeds):
        raise AssertionError("Training and test seeds must be disjoint.")

    profiles, selection = load_demand_profiles()
    started = time.time()
    tuning: dict = {}
    results: dict = {kind: {} for kind in POLICY_ORDER}
    rows = []

    for profile in profiles:
        env = InventoryEnv(profile)
        tuning[profile.name] = {}
        for kind in POLICY_ORDER:
            policy, tuning_info = tune_policy(kind, env, train_seeds)
            tuning[profile.name][kind] = {"parameters": policy.params(), **tuning_info}
            episodes = [run_episode(env, policy, seed) for seed in test_seeds]
            metrics = summarize(episodes)
            results[kind][profile.name] = metrics
            rows.append({"policy": kind, "product": profile.name, "parameters": str(policy.params()), **metrics})
        logger.info("Finished %s (%.0fs elapsed)", profile.name, time.time() - started)

    table = pd.DataFrame(rows)
    metric_columns = [c for c in table.columns if c not in ("policy", "product", "parameters", "n_episodes")]
    average = table.groupby("policy", sort=False)[metric_columns].mean().reset_index()
    average.insert(1, "product", "average_over_products")
    average.insert(2, "parameters", "")
    average.insert(3, "n_episodes", len(test_seeds))
    comparison = pd.concat([table, average], ignore_index=True).round(4)

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_PATH, index=False)

    average_by_policy = {row["policy"]: {k: float(row[k]) for k in metric_columns} for _, row in average.iterrows()}
    wins = {kind: 0 for kind in POLICY_ORDER}
    for profile in profiles:
        best = max(POLICY_ORDER, key=lambda kind: results[kind][profile.name]["mean_reward"])
        wins[best] += 1
    save_json(
        {
            "protocol": {
                "tuning_seeds": {"first": train_seeds[0], "last": train_seeds[-1], "count": len(train_seeds)},
                "test_seeds": {"first": test_seeds[0], "last": test_seeds[-1], "count": len(test_seeds)},
                "tuning_objective": "highest mean episode reward on the training seeds, per product",
                "evaluation": "once on the held-out test seeds; every policy sees identical demand on the same seed",
                "policy_labels": POLICY_LABELS,
                "metric_definitions": {
                    "fill_rate_pct": "units sold / units demanded, averaged over episodes",
                    "stockout_rate_pct": "share of weeks with at least one lost unit (service level = 100 - stockout rate)",
                    "mean_holding_cost": "holding cost per episode",
                    "mean_on_hand": "mean end-of-week on-hand inventory",
                    "mean_total_cost": "purchase + fixed-order + holding + shortage cost per episode (reward = revenue - total cost)",
                    "mean_ordering_cost": "purchase cost + fixed order cost per episode",
                    "mean_end_stock_units": "units on hand or in transit at the end of the episode",
                },
            },
            "products": selection["selected"],
            "tuned_parameters": tuning,
            "test_results": results,
            "average_over_products": average_by_policy,
            "ranking_by_average_reward": sorted(POLICY_ORDER, key=lambda kind: -average_by_policy[kind]["mean_reward"]),
            "products_won_by_policy": wins,
            "notes": [
                "Results are simulated comparisons under assumed prices, costs and lead time; they are not measured savings.",
                "Average rows weight every product equally; rewards of products with larger demand are larger in absolute terms.",
            ],
        },
        RESULTS_PATH,
    )

    show = ["policy", "mean_reward", "std_reward", "fill_rate_pct", "stockout_rate_pct", "mean_holding_cost", "mean_on_hand"]
    print(f"\n=== Baselines on {len(test_seeds)} held-out test seeds (average over {len(profiles)} products) ===")
    print(average[show].round(2).to_string(index=False))
    print("\n=== Tuned parameters (training seeds) ===")
    for product, per_policy in tuning.items():
        print(f"  {product}: " + " | ".join(f"{kind}={info['parameters']}" for kind, info in per_policy.items() if kind != "random"))
    print(f"\nProducts won by policy (highest test reward): {wins}")
    print(f"Runtime: {time.time() - started:.0f}s | saved to {config.METRICS_DIR}")


if __name__ == "__main__":
    main()
