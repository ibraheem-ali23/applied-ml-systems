"""Unified comparison of the baselines and the RL agents on the held-out test seeds.

Reads the evaluation files written by baselines.py, train_qlearning.py and train_dqn.py,
checks that all of them used the same TEST seeds, re-simulates every saved policy as a
reproducibility check, and adds paired (same-seed) reward differences against the (s, S)
policy with a 95% confidence interval.

Outputs: reports/metrics/model_comparison.csv and reports/metrics/rl_comparison.json

Run (after baselines.py, train_qlearning.py and train_dqn.py):
    python task-05-rl-inventory\\src\\compare_policies.py
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

import config
from baselines import POLICY_LABELS, BaseStockPolicy, ConstantPolicy, Policy, RandomPolicy, SSPolicy
from data_loader import load_demand_profiles
from env import InventoryEnv
from rl_common import evaluate_policy
from train_dqn import load_dqn_policy
from train_qlearning import QTABLE_PATH, QTablePolicy
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

POLICY_ORDER = ["random", "constant", "base_stock", "s_S", "q_learning", "dqn"]
LABELS = {**POLICY_LABELS, "q_learning": "Tabular Q-learning", "dqn": "DQN"}
RL_AGENTS = ["q_learning", "dqn"]
REFERENCE = "s_S"
METRIC_COLUMNS = [
    "mean_reward", "std_reward", "se_reward", "fill_rate_pct", "stockout_rate_pct", "mean_holding_cost",
    "mean_on_hand", "mean_ordering_cost", "mean_orders_per_episode", "mean_lost_units",
]
COMPARISON_PATH = config.METRICS_DIR / "model_comparison.csv"
RESULTS_PATH = config.METRICS_DIR / "rl_comparison.json"
SOURCES = {
    "baselines": config.METRICS_DIR / "baseline_comparison.csv",
    "q_learning": config.METRICS_DIR / "qlearning_evaluation.csv",
    "dqn": config.METRICS_DIR / "dqn_evaluation.csv",
}


def read_source(path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run baselines.py, train_qlearning.py and train_dqn.py first.")
    return pd.read_csv(path)


def check_same_test_seeds() -> dict:
    """The baselines record their test seeds; all agents use config.TEST_SEEDS by construction."""
    with (config.METRICS_DIR / "baseline_results.json").open(encoding="utf-8") as handle:
        recorded = json.load(handle)["protocol"]["test_seeds"]
    expected = {"first": config.TEST_SEEDS[0], "last": config.TEST_SEEDS[-1], "count": len(config.TEST_SEEDS)}
    if recorded != expected:
        raise AssertionError(f"Baselines used test seeds {recorded}, current config has {expected}.")
    return expected


def build_policies(env: InventoryEnv, product: str, tuned: dict, q_tables) -> dict[str, Policy]:
    """Rebuild every policy of one product from the saved artifacts."""
    params = {kind: info["parameters"] for kind, info in tuned[product].items()}
    return {
        "random": RandomPolicy(env),
        "constant": ConstantPolicy(env, params["constant"]["level"]),
        "base_stock": BaseStockPolicy(env, params["base_stock"]["S"]),
        "s_S": SSPolicy(env, params["s_S"]["s"], params["s_S"]["S"]),
        "q_learning": QTablePolicy(env, q_tables[f"q_{product}"]),
        "dqn": load_dqn_policy(env, product),
    }


def paired_difference(agent_rewards: np.ndarray, reference_rewards: np.ndarray) -> dict:
    """Mean reward difference over identical demand seeds, with a 95% confidence interval."""
    difference = agent_rewards - reference_rewards
    standard_error = float(difference.std(ddof=1) / np.sqrt(len(difference)))
    mean = float(difference.mean())
    low, high = mean - 1.96 * standard_error, mean + 1.96 * standard_error
    verdict = "better" if low > 0 else "worse" if high < 0 else "no significant difference"
    return {"mean_difference": round(mean, 3), "se": round(standard_error, 3), "ci95": [round(low, 3), round(high, 3)], "verdict": verdict}


def main() -> None:
    configure_logging()
    seeds = check_same_test_seeds()
    baselines = read_source(SOURCES["baselines"])
    stored = pd.concat(
        [baselines[baselines["product"] != "average_over_products"], read_source(SOURCES["q_learning"]), read_source(SOURCES["dqn"])],
        ignore_index=True,
    )

    with (config.METRICS_DIR / "baseline_results.json").open(encoding="utf-8") as handle:
        tuned = json.load(handle)["tuned_parameters"]
    profiles, _ = load_demand_profiles()
    q_tables = np.load(QTABLE_PATH)

    paired, consistency, rewards_by_product = {}, {}, {}
    for profile in profiles:
        env = InventoryEnv(profile)
        policies = build_policies(env, profile.name, tuned, q_tables)
        rewards = {}
        for kind, policy in policies.items():
            metrics, rewards[kind] = evaluate_policy(env, policy, config.TEST_SEEDS)
            stored_value = float(stored[(stored["policy"] == kind) & (stored["product"] == profile.name)]["mean_reward"].iloc[0])
            consistency[f"{kind}/{profile.name}"] = abs(metrics["mean_reward"] - stored_value)
        rewards_by_product[profile.name] = rewards
        paired[profile.name] = {
            agent: paired_difference(rewards[agent], rewards[REFERENCE]) for agent in RL_AGENTS
        }
        paired[profile.name]["base_stock_vs_s_S"] = paired_difference(rewards["base_stock"], rewards[REFERENCE])

    worst_mismatch = max(consistency.values())
    if worst_mismatch > 5e-3:
        raise AssertionError(f"Re-simulated rewards differ from the stored evaluation files (max {worst_mismatch}).")

    reference = stored[stored["policy"] == REFERENCE].set_index("product")["mean_reward"]
    stored["gap_vs_s_S_pct"] = stored.apply(lambda row: 100 * (row["mean_reward"] - reference[row["product"]]) / abs(reference[row["product"]]), axis=1)
    numeric = METRIC_COLUMNS + ["gap_vs_s_S_pct"]
    average = stored.groupby("policy")[numeric].mean().reset_index()
    average["product"] = "average_over_products"
    average["parameters"] = ""
    average["n_episodes"] = seeds["count"]
    comparison = pd.concat([stored, average], ignore_index=True)
    comparison["policy"] = pd.Categorical(comparison["policy"], categories=POLICY_ORDER, ordered=True)
    comparison = comparison.sort_values(["product", "policy"]).reset_index(drop=True)
    comparison["policy"] = comparison["policy"].astype(str)
    columns = ["policy", "product", "parameters", "n_episodes"] + numeric
    comparison = comparison[columns].round(4)

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_PATH, index=False)

    average_rows = comparison[comparison["product"] == "average_over_products"].set_index("policy")
    average_by_policy = {kind: {metric: float(average_rows.loc[kind, metric]) for metric in numeric} for kind in POLICY_ORDER}
    product_rows = comparison[comparison["product"] != "average_over_products"]
    best_per_product = {
        product: str(group.sort_values("mean_reward", ascending=False)["policy"].iloc[0]) for product, group in product_rows.groupby("product")
    }
    verdicts = {agent: {"better": 0, "worse": 0, "no significant difference": 0} for agent in RL_AGENTS}
    for per_product in paired.values():
        for agent in RL_AGENTS:
            verdicts[agent][per_product[agent]["verdict"]] += 1

    save_json(
        {
            "protocol": {
                "test_seeds": seeds,
                "evaluation": "every policy is evaluated once, greedily, on the same held-out test seeds; demand depends on the seed only",
                "tuning_and_training_seeds": "baselines are tuned and agents trained on the TRAIN seeds; agents are selected on the VALIDATION seeds",
                "policies": LABELS,
                "average_rows": "equal weight per product (rewards of larger products are larger in absolute terms)",
            },
            "average_over_products": average_by_policy,
            "ranking_by_average_reward": sorted(POLICY_ORDER, key=lambda kind: -average_by_policy[kind]["mean_reward"]),
            "best_policy_per_product": best_per_product,
            "paired_difference_vs_s_S": paired,
            "paired_verdict_counts_vs_s_S": verdicts,
            "reproducibility_check": {"max_abs_reward_difference_after_resimulation": worst_mismatch},
            "notes": [
                "Results are simulated comparisons under assumed prices, costs and lead time; they are not measured savings.",
                "Paired differences use the same demand seeds for both policies; the 95% interval is mean +/- 1.96 standard errors.",
                "'no significant difference' means the interval contains 0 for that product.",
            ],
        },
        RESULTS_PATH,
    )

    show = ["policy", "mean_reward", "std_reward", "fill_rate_pct", "stockout_rate_pct", "mean_holding_cost", "mean_on_hand", "gap_vs_s_S_pct"]
    print(f"\n=== All policies on {seeds['count']} held-out test seeds (average over {len(profiles)} products) ===")
    print(average_rows.loc[POLICY_ORDER].reset_index()[show].round(2).to_string(index=False))
    print(f"\nBest policy per product (highest mean reward): {best_per_product}")
    print("\nPaired difference vs (s, S) per product (mean reward difference, 95% CI, verdict):")
    for product, per_product in paired.items():
        for agent in RL_AGENTS:
            item = per_product[agent]
            print(f"  {product} {agent}: {item['mean_difference']:+.1f}  CI {item['ci95']}  -> {item['verdict']}")
    print(f"\nVerdict counts vs (s, S): {verdicts}")
    print(f"Re-simulation check (max abs reward difference): {worst_mismatch:.2e}")
    print(f"Saved: {COMPARISON_PATH} and {RESULTS_PATH}")


if __name__ == "__main__":
    main()