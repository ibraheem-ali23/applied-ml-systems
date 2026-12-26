"""Unified comparison of the baselines and the RL agents on the held-out test seeds.

Reads the evaluation files written by baselines.py, train_qlearning.py and train_dqn.py,
checks that all of them used the same TEST seeds, re-simulates every saved policy episode by
episode (the stored results must be reproduced), and adds paired (same-seed) differences
against the (s, S) policy with a 95% confidence interval.

Reward and cost are separate measures. For every episode
    total cost = purchase cost + fixed order cost + holding cost + shortage cost
    reward     = revenue - total cost
and both identities are asserted on every episode before anything is saved. Aggregation: sum over
the weeks of an episode, then mean over the test episodes of one policy and product, then the
equal-weight mean over products ("average_over_products" rows).

The simulator gives stock left at the end of an episode no value, which favours policies that stop
buying shortly before the end. As a check, the paired comparison is repeated with that stock
credited at its purchase cost.

Outputs (reports/metrics/)
  model_comparison.csv      one row per policy and product, plus the average over products
  policy_episode_costs.csv  one row per policy, product and test seed (reward, revenue, all costs)
  rl_comparison.json        averages, rankings, paired differences and the aggregation rules

Run (after baselines.py, train_qlearning.py and train_dqn.py):
    python task-05-rl-inventory\\src\\compare_policies.py
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

import config
from baselines import (
    COST_COMPONENTS, MONEY_KEYS, POLICY_LABELS, BaseStockPolicy, ConstantPolicy, Policy, RandomPolicy, SSPolicy, summarize,
)
from data_loader import load_demand_profiles
from env import InventoryConfig, InventoryEnv
from rl_common import evaluate_episodes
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
    "mean_revenue", "mean_total_cost", "std_total_cost", "se_total_cost",
    "mean_purchase_cost", "mean_fixed_order_cost", "mean_shortage_cost", "mean_end_stock_units",
]
EPISODE_COLUMNS = ["policy", "product", "seed", "reward", *MONEY_KEYS, "sales", "lost", "orders", "end_stock"]
IDENTITY_TOLERANCE = 1e-6
COMPARISON_PATH = config.METRICS_DIR / "model_comparison.csv"
EPISODES_PATH = config.METRICS_DIR / "policy_episode_costs.csv"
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


def check_cost_identities(episodes: pd.DataFrame) -> float:
    """Costs must add up to the total, and revenue minus total cost must equal the reward."""
    component_error = (episodes[COST_COMPONENTS].sum(axis=1) - episodes["total_cost"]).abs().max()
    reward_error = (episodes["revenue"] - episodes["total_cost"] - episodes["reward"]).abs().max()
    worst = float(max(component_error, reward_error))
    if worst > IDENTITY_TOLERANCE:
        raise AssertionError(f"Cost components do not reconcile with the total cost and reward (max error {worst}).")
    return worst


def check_reproduced(simulated: pd.DataFrame, stored: pd.DataFrame) -> dict[str, float]:
    """Largest absolute difference between the stored evaluation files and the re-simulation, per metric."""
    keys = ["policy", "product"]
    shared = [column for column in METRIC_COLUMNS if column in stored.columns and stored[column].notna().all()]
    merged = simulated[keys + shared].merge(stored[keys + shared], on=keys, suffixes=("", "_stored"), validate="one_to_one")
    if len(merged) != len(simulated):
        raise AssertionError("The stored evaluation files do not cover every policy and product.")
    return {column: float((merged[column] - merged[f"{column}_stored"]).abs().max()) for column in shared}


def paired_difference(agent_values: np.ndarray, reference_values: np.ndarray, verdicts: tuple[str, str] = ("better", "worse")) -> dict:
    """Mean difference over identical demand seeds, with a 95% confidence interval.

    ``verdicts`` names a significantly positive and a significantly negative difference.
    """
    difference = agent_values - reference_values
    standard_error = float(difference.std(ddof=1) / np.sqrt(len(difference)))
    mean = float(difference.mean())
    low, high = mean - 1.96 * standard_error, mean + 1.96 * standard_error
    verdict = verdicts[0] if low > 0 else verdicts[1] if high < 0 else "no significant difference"
    return {"mean_difference": round(mean, 3), "se": round(standard_error, 3), "ci95": [round(low, 3), round(high, 3)], "verdict": verdict}


def count_verdicts(paired: dict) -> dict[str, dict[str, int]]:
    """Number of products per verdict for each RL agent."""
    counts = {agent: {"better": 0, "worse": 0, "no significant difference": 0} for agent in RL_AGENTS}
    for per_product in paired.values():
        for agent in RL_AGENTS:
            counts[agent][per_product[agent]["verdict"]] += 1
    return counts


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

    paired, paired_cost, paired_credited, rows, episode_frames = {}, {}, {}, [], []
    for profile in profiles:
        env = InventoryEnv(profile)
        policies = build_policies(env, profile.name, tuned, q_tables)
        rewards, total_costs, credited = {}, {}, {}
        for kind, policy in policies.items():
            episodes = evaluate_episodes(env, policy, config.TEST_SEEDS)
            rewards[kind] = np.array([episode["reward"] for episode in episodes])
            total_costs[kind] = np.array([episode["total_cost"] for episode in episodes])
            credited[kind] = rewards[kind] + env.cfg.unit_cost * np.array([episode["end_stock"] for episode in episodes])
            rows.append({"policy": kind, "product": profile.name, **summarize(episodes)})
            episode_frames.append(pd.DataFrame(episodes).assign(policy=kind, product=profile.name))
        paired[profile.name] = {
            agent: paired_difference(rewards[agent], rewards[REFERENCE]) for agent in RL_AGENTS
        }
        paired[profile.name]["base_stock_vs_s_S"] = paired_difference(rewards["base_stock"], rewards[REFERENCE])
        paired_credited[profile.name] = {agent: paired_difference(credited[agent], credited[REFERENCE]) for agent in RL_AGENTS}
        paired_cost[profile.name] = {
            agent: paired_difference(total_costs[agent], total_costs[REFERENCE], ("higher cost", "lower cost")) for agent in RL_AGENTS
        }

    episodes = pd.concat(episode_frames, ignore_index=True)[EPISODE_COLUMNS]
    identity_error = check_cost_identities(episodes)
    simulated = pd.DataFrame(rows)
    mismatch = check_reproduced(simulated, stored)
    if max(mismatch.values()) > 5e-3:
        raise AssertionError(f"Re-simulated metrics differ from the stored evaluation files: {mismatch}.")

    results = simulated.merge(stored[["policy", "product", "parameters"]], on=["policy", "product"], validate="one_to_one")
    reference = results[results["policy"] == REFERENCE].set_index("product")["mean_reward"]
    results["gap_vs_s_S_pct"] = results.apply(lambda row: 100 * (row["mean_reward"] - reference[row["product"]]) / abs(reference[row["product"]]), axis=1)
    numeric = METRIC_COLUMNS + ["gap_vs_s_S_pct"]
    average = results.groupby("policy")[numeric].mean().reset_index()
    average["product"] = "average_over_products"
    average["parameters"] = ""
    average["n_episodes"] = seeds["count"]
    comparison = pd.concat([results, average], ignore_index=True)
    comparison["policy"] = pd.Categorical(comparison["policy"], categories=POLICY_ORDER, ordered=True)
    comparison = comparison.sort_values(["product", "policy"]).reset_index(drop=True)
    comparison["policy"] = comparison["policy"].astype(str)
    columns = ["policy", "product", "parameters", "n_episodes"] + numeric
    comparison = comparison[columns].round(4)

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_PATH, index=False)
    episodes.round(4).to_csv(EPISODES_PATH, index=False)

    average_rows = comparison[comparison["product"] == "average_over_products"].set_index("policy")
    average_by_policy = {kind: {metric: float(average_rows.loc[kind, metric]) for metric in numeric} for kind in POLICY_ORDER}
    product_rows = comparison[comparison["product"] != "average_over_products"]
    best_per_product = {
        product: str(group.sort_values("mean_reward", ascending=False)["policy"].iloc[0]) for product, group in product_rows.groupby("product")
    }
    verdicts, credited_verdicts = count_verdicts(paired), count_verdicts(paired_credited)
    unit_cost = InventoryConfig().unit_cost
    credited_average = {
        kind: round(values["mean_reward"] + unit_cost * values["mean_end_stock_units"], 4) for kind, values in average_by_policy.items()
    }

    save_json(
        {
            "protocol": {
                "test_seeds": seeds,
                "evaluation": "every policy is evaluated once, greedily, on the same held-out test seeds; demand depends on the seed only",
                "tuning_and_training_seeds": "baselines are tuned and agents trained on the TRAIN seeds; agents are selected on the VALIDATION seeds",
                "policies": LABELS,
                "average_rows": "equal weight per product (rewards of larger products are larger in absolute terms)",
                "cost_definitions": {
                    "purchase_cost": "unit_cost * units ordered",
                    "fixed_order_cost": "fixed_order_cost charged in every week with an order",
                    "ordering_cost": "purchase_cost + fixed_order_cost",
                    "holding_cost": "holding_cost per unit of end-of-week on-hand stock",
                    "shortage_cost": "shortage_penalty per unit of lost sales",
                    "total_cost": "purchase_cost + fixed_order_cost + holding_cost + shortage_cost",
                    "reward": "revenue - total_cost",
                },
                "cost_aggregation": [
                    "episode: sum over the weeks of one test episode (policy_episode_costs.csv)",
                    "policy and product: mean over the held-out test episodes (model_comparison.csv)",
                    "average_over_products: unweighted mean of the per-product means",
                ],
            },
            "average_over_products": average_by_policy,
            "ranking_by_average_reward": sorted(POLICY_ORDER, key=lambda kind: -average_by_policy[kind]["mean_reward"]),
            "ranking_by_average_total_cost": sorted(POLICY_ORDER, key=lambda kind: average_by_policy[kind]["mean_total_cost"]),
            "best_policy_per_product": best_per_product,
            "paired_difference_vs_s_S": paired,
            "paired_verdict_counts_vs_s_S": verdicts,
            "paired_total_cost_difference_vs_s_S": paired_cost,
            "end_stock_credited_at_purchase_cost": {
                "definition": "reward + unit_cost * units on hand or in transit at the end of the episode",
                "average_reward": credited_average,
                "paired_difference_vs_s_S": paired_credited,
                "paired_verdict_counts_vs_s_S": credited_verdicts,
            },
            "reproducibility_check": {
                "max_abs_reward_difference_after_resimulation": mismatch["mean_reward"],
                "max_abs_difference_per_metric": mismatch,
            },
            "cost_identity_check": {"episodes_checked": int(len(episodes)), "max_abs_error": identity_error},
            "notes": [
                "Results are simulated comparisons under assumed prices, costs and lead time; they are not measured savings.",
                "Paired differences use the same demand seeds for both policies; the 95% interval is mean +/- 1.96 standard errors.",
                "'no significant difference' means the interval contains 0 for that product.",
                "Total cost leaves out revenue: a policy that orders and sells less also spends less, so a lower total cost is not by itself a better policy.",
            ],
        },
        RESULTS_PATH,
    )

    show = ["policy", "mean_reward", "std_reward", "fill_rate_pct", "stockout_rate_pct", "mean_on_hand", "gap_vs_s_S_pct"]
    cost_show = ["policy", "mean_purchase_cost", "mean_fixed_order_cost", "mean_holding_cost", "mean_shortage_cost", "mean_total_cost", "mean_revenue", "mean_reward"]
    print(f"\n=== All policies on {seeds['count']} held-out test seeds (average over {len(profiles)} products) ===")
    print(average_rows.loc[POLICY_ORDER].reset_index()[show].round(2).to_string(index=False))
    print("\n=== Cost per episode (average over products; reward = revenue - total cost) ===")
    print(average_rows.loc[POLICY_ORDER].reset_index()[cost_show].round(1).to_string(index=False))
    print(f"\nBest policy per product (highest mean reward): {best_per_product}")
    print("\nPaired difference vs (s, S) per product (mean reward difference, 95% CI, verdict):")
    for product, per_product in paired.items():
        for agent in RL_AGENTS:
            item = per_product[agent]
            print(f"  {product} {agent}: {item['mean_difference']:+.1f}  CI {item['ci95']}  -> {item['verdict']}")
    print(f"\nVerdict counts vs (s, S): {verdicts}")
    print(f"With end stock credited at purchase cost: average reward {credited_average}")
    print(f"  verdict counts vs (s, S): {credited_verdicts}")
    print(f"Re-simulation check (max abs reward difference): {mismatch['mean_reward']:.2e}")
    print(f"Cost identities hold on {len(episodes):,} episodes (max abs error {identity_error:.2e})")
    print(f"Saved: {COMPARISON_PATH}, {EPISODES_PATH} and {RESULTS_PATH}")


if __name__ == "__main__":
    main()
