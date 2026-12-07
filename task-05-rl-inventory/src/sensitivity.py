"""Sensitivity and stress tests: trained RL agents vs the tuned (s, S) baseline under operational shifts.

The agents and the baseline parameters are NOT retrained: they were fitted on the nominal
environment and are evaluated, greedily, on the held-out TEST seeds in shifted environments.
Physical settings (warehouse capacity, order step, starting stock) always keep their nominal values.

Policies compared in every scenario
  * s_S            - (s, S) with the nominal tuned parameters (no adaptation)
  * s_S_retuned    - (s, S) re-tuned on TRAIN seeds of the shifted environment (an informed operator)
  * base_stock     - base-stock with the nominal tuned parameter
  * q_learning     - tabular Q-learning agent (nominal training)
  * dqn            - DQN agent (nominal training)

When the lead time changes, the pipeline is summarised as total units in transit before it is shown to
the RL agents (they were trained with a single in-transit entry).

Outputs: reports/metrics/sensitivity_results.csv, sensitivity_summary.json and
reports/figures/sensitivity_analysis.png

Run (after compare_policies.py):
    python task-05-rl-inventory\\src\\sensitivity.py
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from baselines import Policy, SSPolicy, tune_policy  # noqa: E402
from compare_policies import build_policies, paired_difference  # noqa: E402
from data_loader import load_demand_profiles  # noqa: E402
from env import DemandProfile, InventoryConfig, InventoryEnv  # noqa: E402
from rl_common import evaluate_policy  # noqa: E402
from train_qlearning import QTABLE_PATH  # noqa: E402
from utils import configure_logging, save_json  # noqa: E402

logger = logging.getLogger(__name__)

RESULTS_PATH = config.METRICS_DIR / "sensitivity_results.csv"
SUMMARY_PATH = config.METRICS_DIR / "sensitivity_summary.json"
FIGURE_PATH = config.FIGURES_DIR / "sensitivity_analysis.png"
RETUNE_SEEDS = config.TRAIN_SEEDS[:50]
POLICY_ORDER = ["s_S", "s_S_retuned", "base_stock", "q_learning", "dqn"]
POLICY_LABELS = {
    "s_S": "(s, S) nominal parameters",
    "s_S_retuned": "(s, S) re-tuned for the shift",
    "base_stock": "Base-stock nominal",
    "q_learning": "Tabular Q-learning",
    "dqn": "DQN",
}
COLORS = {"s_S": "#e15759", "s_S_retuned": "#f28e2b", "base_stock": "#e7ba52", "q_learning": "#4e79a7", "dqn": "#59a14f"}
NUMERIC = ["mean_reward", "std_reward", "se_reward", "fill_rate_pct", "stockout_rate_pct", "mean_holding_cost", "mean_on_hand"]


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    demand_scale: float = 1.0
    overdispersion: float = 0.0       # extra demand variance: Var = mean + overdispersion * mean^2
    start_week: int = 0               # week of year at which the episode starts
    lead_time: int | None = None
    shortage_multiplier: float = 1.0
    holding_multiplier: float = 1.0
    fixed_cost_multiplier: float = 1.0


SCENARIOS = [
    Scenario("nominal", "Training conditions"),
    Scenario("demand_plus_30", "Demand rates +30%", demand_scale=1.3),
    Scenario("demand_minus_30", "Demand rates -30%", demand_scale=0.7),
    Scenario("volatile_demand", "Overdispersed demand (same mean, variance = mean + 0.1 * mean^2)", overdispersion=0.1),
    Scenario("lead_time_plus_1", "Replenishment lead time +1 week", lead_time=InventoryConfig().lead_time + 1),
    Scenario("stockout_penalty_x2", "Stockout (lost-sales) penalty x2", shortage_multiplier=2.0),
    Scenario("holding_cost_x2", "Holding cost x2", holding_multiplier=2.0),
    Scenario("fixed_order_cost_x2", "Fixed ordering cost x2", fixed_cost_multiplier=2.0),
    Scenario("season_shifted", "Episodes start 26 weeks later in the seasonal cycle", start_week=26),
    Scenario(
        "combined_stress",
        "Demand +30%, lead time +1 week and stockout penalty x2 together",
        demand_scale=1.3,
        lead_time=InventoryConfig().lead_time + 1,
        shortage_multiplier=2.0,
    ),
]


class ShiftedEnv(InventoryEnv):
    """Nominal physical environment (capacity, order step, starting stock) with shifted dynamics."""

    def __init__(self, profile: DemandProfile, scenario: Scenario) -> None:
        base = InventoryConfig()
        super().__init__(profile, base)
        self.scenario = scenario
        self.cfg = replace(
            base,
            lead_time=scenario.lead_time or base.lead_time,
            shortage_penalty=base.shortage_penalty * scenario.shortage_multiplier,
            holding_cost=base.holding_cost * scenario.holding_multiplier,
            fixed_order_cost=base.fixed_order_cost * scenario.fixed_cost_multiplier,
            start_week=scenario.start_week,
        )
        self.lead_time = self.cfg.lead_time
        self.observation_size = 1 + (self.lead_time - 1) + 1
        self._rates = self._rates * scenario.demand_scale

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if self.scenario.overdispersion <= 0:
            return super().reset(seed, options)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        start_week = int((options or {}).get("start_week", self.cfg.start_week))
        self._weeks = (start_week + np.arange(self.horizon)) % self.cfg.season_length
        shape = 1.0 / self.scenario.overdispersion
        multipliers = self._rng.gamma(shape, 1.0 / shape, size=self.horizon)  # mean 1, variance = overdispersion
        self._demand = self._rng.poisson(self._rates[self._weeks] * multipliers).astype(np.int64)
        self._t = 0
        self._on_hand = self.initial_inventory
        self._pipeline = [0] * (self.lead_time - 1)
        self._active = True
        return self._observation(), {"capacity": self.capacity, "order_step": self.order_step}


class PipelineSummaryPolicy(Policy):
    """Shows a policy the training-time observation: [on_hand, total in transit, week]."""

    def __init__(self, inner: Policy) -> None:
        super().__init__(inner.env)
        self.inner = inner
        self.name = inner.name

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)

    def act(self, observation: np.ndarray) -> int:
        compact = np.array([observation[0], observation[1:-1].sum(), observation[-1]], dtype=np.int64)
        return self.inner.act(compact)


def load_context() -> tuple[list[DemandProfile], dict, object]:
    profiles, _ = load_demand_profiles()
    with (config.METRICS_DIR / "baseline_results.json").open(encoding="utf-8") as handle:
        tuned = json.load(handle)["tuned_parameters"]
    return profiles, tuned, np.load(QTABLE_PATH)


def evaluate_scenario(scenario: Scenario, profiles, tuned, q_tables) -> tuple[list[dict], dict]:
    rows, rewards_by_product = [], {}
    for profile in profiles:
        env = ShiftedEnv(profile, scenario)
        nominal = build_policies(env, profile.name, tuned, q_tables)
        retuned, _ = tune_policy("s_S", env, RETUNE_SEEDS)
        policies: dict[str, Policy] = {
            "s_S": nominal["s_S"],
            "s_S_retuned": retuned,
            "base_stock": nominal["base_stock"],
            "q_learning": PipelineSummaryPolicy(nominal["q_learning"]),
            "dqn": PipelineSummaryPolicy(nominal["dqn"]),
        }
        rewards_by_product[profile.name] = {}
        for kind, policy in policies.items():
            metrics, rewards = evaluate_policy(env, policy, config.TEST_SEEDS)
            rewards_by_product[profile.name][kind] = rewards
            parameters = policy.params() if isinstance(policy, SSPolicy) else {}
            rows.append({"scenario": scenario.name, "product": profile.name, "policy": kind, "parameters": str(parameters), **{key: metrics[key] for key in NUMERIC}})
    return rows, rewards_by_product


def verdict_counts(rewards_by_product: dict, reference: str) -> dict:
    counts = {agent: {"better": 0, "worse": 0, "no significant difference": 0} for agent in ("q_learning", "dqn")}
    for rewards in rewards_by_product.values():
        for agent in counts:
            counts[agent][paired_difference(rewards[agent], rewards[reference])["verdict"]] += 1
    return counts


def average_gap_pct(frame: pd.DataFrame) -> pd.DataFrame:
    """Reward difference to the nominal-parameter (s, S) in the same scenario, as a % of that product's
    nominal-scenario (s, S) reward (a stable scale across scenarios), averaged over products."""
    same_scenario = frame[frame["policy"] == "s_S"].set_index(["scenario", "product"])["mean_reward"]
    nominal_scale = frame[(frame["scenario"] == "nominal") & (frame["policy"] == "s_S")].set_index("product")["mean_reward"].abs()
    gaps = frame.copy()
    gaps["gap_pct"] = [
        100 * (row.mean_reward - same_scenario[(row.scenario, row.product)]) / nominal_scale[row.product]
        for row in gaps.itertuples()
    ]
    return gaps.groupby(["scenario", "policy"])["gap_pct"].mean().unstack("policy")[POLICY_ORDER]


def plot_sensitivity(frame: pd.DataFrame, gaps: pd.DataFrame) -> Path:
    scenarios = [scenario.name for scenario in SCENARIOS]
    average = frame.groupby(["scenario", "policy"])[["mean_reward", "stockout_rate_pct"]].mean()
    stockout = average["stockout_rate_pct"].unstack("policy").loc[scenarios, POLICY_ORDER]

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(15, 11), gridspec_kw={"height_ratios": [1.2, 1]}, constrained_layout=True)
    plotted = ["s_S_retuned", "base_stock", "q_learning", "dqn"]
    width = 0.8 / len(plotted)
    x = np.arange(len(scenarios))
    for index, kind in enumerate(plotted):
        ax_top.bar(x + (index - (len(plotted) - 1) / 2) * width, gaps.loc[scenarios, kind].to_numpy(), width, color=COLORS[kind], label=POLICY_LABELS[kind])
    ax_top.axhline(0, color=COLORS["s_S"], linewidth=2, label="(s, S) with nominal parameters (reference = 0%)")
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(scenarios, rotation=20, ha="right")
    ax_top.set_ylabel("Reward difference vs nominal (s, S) in the same scenario\n(% of its nominal-scenario reward, mean over products)")
    ax_top.set_title("Held-out test seeds under operational shifts (agents and baselines are not retrained, except the re-tuned (s, S))")
    ax_top.legend(fontsize=8, ncol=2)

    image = ax_bottom.imshow(stockout.T.to_numpy(), aspect="auto", cmap="YlOrRd")
    ax_bottom.set_xticks(range(len(scenarios)))
    ax_bottom.set_xticklabels(scenarios, rotation=20, ha="right")
    ax_bottom.set_yticks(range(len(POLICY_ORDER)))
    ax_bottom.set_yticklabels([POLICY_LABELS[kind] for kind in POLICY_ORDER], fontsize=9)
    for row in range(len(POLICY_ORDER)):
        for col in range(len(scenarios)):
            ax_bottom.text(col, row, f"{stockout.iloc[col, row]:.1f}", ha="center", va="center", fontsize=8)
    ax_bottom.grid(False)
    ax_bottom.set_title("Stockout rate (% of weeks with lost sales), mean over products")
    fig.colorbar(image, ax=ax_bottom, label="Stockout rate (%)")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return FIGURE_PATH


def main() -> None:
    configure_logging()
    started = time.time()
    profiles, tuned, q_tables = load_context()
    all_rows, verdicts_fixed, verdicts_retuned = [], {}, {}

    for scenario in SCENARIOS:
        rows, rewards = evaluate_scenario(scenario, profiles, tuned, q_tables)
        all_rows.extend(rows)
        verdicts_fixed[scenario.name] = verdict_counts(rewards, "s_S")
        verdicts_retuned[scenario.name] = verdict_counts(rewards, "s_S_retuned")
        logger.info("Scenario %s done (%.0fs elapsed)", scenario.name, time.time() - started)

    frame = pd.DataFrame(all_rows)
    nominal = pd.read_csv(config.METRICS_DIR / "model_comparison.csv")
    check = []
    for kind in ("s_S", "base_stock", "q_learning", "dqn"):
        stored = nominal[(nominal["policy"] == kind) & (nominal["product"] != "average_over_products")].set_index("product")["mean_reward"]
        current = frame[(frame["scenario"] == "nominal") & (frame["policy"] == kind)].set_index("product")["mean_reward"]
        check.append(float((stored - current).abs().max()))
    worst_mismatch = max(check)
    if worst_mismatch > 5e-3:
        raise AssertionError(f"The nominal scenario does not reproduce the stored test results (max difference {worst_mismatch}).")

    gaps = average_gap_pct(frame)
    averages = frame.groupby(["scenario", "policy"])[NUMERIC].mean()
    average_rows = averages.reset_index()
    average_rows.insert(1, "product", "average_over_products")
    average_rows["parameters"] = ""
    table = pd.concat([frame, average_rows], ignore_index=True)
    order = {scenario.name: index for index, scenario in enumerate(SCENARIOS)}
    table["_s"] = table["scenario"].map(order)
    table["_p"] = table["policy"].map({kind: index for index, kind in enumerate(POLICY_ORDER)})
    table = table.sort_values(["_s", "product", "_p"]).drop(columns=["_s", "_p"]).round(4)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)

    figure_path = plot_sensitivity(frame, gaps)

    summary = {
        "protocol": {
            "evaluation": "greedy policies on the held-out TEST seeds; agents and nominal baseline parameters are not retrained",
            "retuned_s_S": f"tuned on the first {len(RETUNE_SEEDS)} TRAIN seeds of each shifted environment (an operator who knows the shift)",
            "physical_settings": "capacity, order step and starting stock keep their nominal values in every scenario",
            "lead_time_adapter": "with a longer lead time the pipeline is summarised as total units in transit for the RL agents",
            "reward_note": "cost scenarios change the reward definition; compare policies inside a scenario, not rewards across scenarios",
            "gap_definition": "per product: 100 * (reward - reward of the nominal-parameter (s, S) in the same scenario) / |reward of that (s, S) in the nominal scenario|, then averaged over products",
        },
        "scenarios": {scenario.name: {"description": scenario.description, **{k: v for k, v in scenario.__dict__.items() if k not in ("name", "description")}} for scenario in SCENARIOS},
        "average_reward": {name: {kind: float(averages.loc[(name, kind), "mean_reward"]) for kind in POLICY_ORDER} for name in order},
        "average_gap_vs_s_S_pct_of_nominal_reward": {name: {kind: round(float(gaps.loc[name, kind]), 2) for kind in POLICY_ORDER} for name in order},
        "average_stockout_rate_pct": {name: {kind: float(averages.loc[(name, kind), "stockout_rate_pct"]) for kind in POLICY_ORDER} for name in order},
        "paired_verdict_counts_vs_nominal_s_S": verdicts_fixed,
        "paired_verdict_counts_vs_retuned_s_S": verdicts_retuned,
        "best_policy_per_scenario": {name: max(POLICY_ORDER, key=lambda kind: averages.loc[(name, kind), "mean_reward"]) for name in order},
        "nominal_reproduces_stored_results_max_abs_difference": worst_mismatch,
        "runtime_seconds": round(time.time() - started, 1),
        "figure": str(figure_path),
    }
    save_json(summary, SUMMARY_PATH)

    print("\n=== Average reward difference vs the nominal (s, S) in the same scenario (% of nominal-scenario reward) ===")
    print(gaps.loc[list(order)].round(1).to_string())
    print("\n=== Average stockout rate, % of weeks ===")
    print(pd.DataFrame(summary["average_stockout_rate_pct"]).T.loc[list(order)].round(1).to_string())
    print("\nBest policy per scenario:", summary["best_policy_per_scenario"])
    print("\nDQN vs nominal (s, S), products better / worse / no difference:")
    for name in order:
        counts = verdicts_fixed[name]["dqn"]
        print(f"  {name}: {counts['better']} / {counts['worse']} / {counts['no significant difference']}")
    print(f"\nNominal scenario reproduces the stored results (max abs diff): {worst_mismatch:.2e}")
    print(f"Runtime: {time.time() - started:.0f}s | saved {RESULTS_PATH.name}, {SUMMARY_PATH.name}, {figure_path.name}")


if __name__ == "__main__":
    main()