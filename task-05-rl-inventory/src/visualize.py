"""Diagnostic figures for the RL experiments, saved to reports/figures/.

  1. learning_curves.png      - training / validation reward of Q-learning and DQN vs the (s, S) reference
  2. policy_comparison.png    - reward, fill rate and stockout rate of all policies (held-out test seeds)
  3. cost_breakdown.png       - total simulated cost per episode and its components, per policy
  4. test_trajectory.png      - one held-out test episode: (s, S) vs the best RL agent
  5. policy_heatmap.png       - recommended order quantity vs on-hand stock and week of year

Run (after compare_policies.py):
    python task-05-rl-inventory\\src\\visualize.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from baselines import Policy  # noqa: E402
from compare_policies import LABELS, POLICY_ORDER, RL_AGENTS, build_policies  # noqa: E402
from data_loader import load_demand_profiles  # noqa: E402
from env import InventoryEnv  # noqa: E402
from rl_common import evaluate_policy  # noqa: E402
from train_qlearning import QTABLE_PATH  # noqa: E402
from utils import configure_logging  # noqa: E402

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)
COLORS = {
    "random": "#b0b7c3",
    "constant": "#8c96a5",
    "base_stock": "#e7ba52",
    "s_S": "#e15759",
    "q_learning": "#4e79a7",
    "dqn": "#59a14f",
}
ROLLING_BLOCKS = 5
COST_PARTS = [  # (column, label, colour, label colour inside the segment)
    ("mean_purchase_cost", "Purchase", "#257de0", "white"),
    ("mean_fixed_order_cost", "Fixed order", "#f47230", "#191919"),
    ("mean_holding_cost", "Holding", "#00b894", "#191919"),
    ("mean_shortage_cost", "Shortage penalty", "#f2a600", "#191919"),
]


def _read_csv(filename: str) -> pd.DataFrame:
    path = config.METRICS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline steps first.")
    return pd.read_csv(path)


def _read_json(filename: str) -> dict:
    path = config.METRICS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline steps first.")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _save(fig: plt.Figure, filename: str, tight: bool = True) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / filename
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path.name)
    return path


class Context:
    """Environments, rebuilt policies and the tuned (s, S) reference of every product."""

    def __init__(self) -> None:
        profiles, _ = load_demand_profiles()
        tuned = _read_json("baseline_results.json")["tuned_parameters"]
        q_tables = np.load(QTABLE_PATH)
        self.products = [profile.name for profile in profiles]
        self.envs = {profile.name: InventoryEnv(profile) for profile in profiles}
        self.policies = {name: build_policies(env, name, tuned, q_tables) for name, env in self.envs.items()}
        self.comparison = _read_json("rl_comparison.json")
        ranked = [kind for kind in self.comparison["ranking_by_average_reward"] if kind in RL_AGENTS]
        self.best_agent = ranked[0]

    def reference_validation_reward(self, product: str) -> float:
        metrics, _ = evaluate_policy(self.envs[product], self.policies[product]["s_S"], config.VALIDATION_SEEDS)
        return metrics["mean_reward"]


def plot_learning_curves(context: Context) -> Path:
    histories = pd.concat([_read_csv("qlearning_training_history.csv"), _read_csv("dqn_training_history.csv")], ignore_index=True)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    relative: dict[str, list[pd.Series]] = {agent: [] for agent in RL_AGENTS}

    for ax, product in zip(axes.ravel(), context.products):
        reference = context.reference_validation_reward(product)
        for agent in RL_AGENTS:
            subset = histories[(histories["product"] == product) & (histories["agent"] == agent)].reset_index(drop=True)
            progress = 100 * subset["episode_end"] / subset["episode_end"].max()
            rolling = subset["mean_reward"].rolling(ROLLING_BLOCKS, min_periods=1).mean()
            ax.plot(progress, rolling, color=COLORS[agent], alpha=0.45, label=f"{LABELS[agent]} (training, exploring)")
            checkpoints = subset.dropna(subset=["validation_reward"])
            ax.plot(100 * checkpoints["episode_end"] / subset["episode_end"].max(), checkpoints["validation_reward"], marker="o", markersize=4, color=COLORS[agent], label=f"{LABELS[agent]} (validation, greedy)")
            relative[agent].append(pd.Series(100 * checkpoints["validation_reward"].to_numpy() / reference, index=np.round(100 * checkpoints["episode_end"].to_numpy() / subset["episode_end"].max(), 1)))
        ax.axhline(reference, color=COLORS["s_S"], linestyle="--", linewidth=1.5, label="(s, S) on validation seeds")
        ax.set_title(f"Product {product}")
        ax.set_xlabel("Training progress (%)")
        ax.set_ylabel("Mean episode reward")
        ax.legend(fontsize=7, loc="lower right")

    ax = axes.ravel()[len(context.products)]
    for agent in RL_AGENTS:
        average = pd.concat(relative[agent], axis=1).mean(axis=1)
        ax.plot(average.index, average.to_numpy(), marker="o", markersize=4, color=COLORS[agent], label=LABELS[agent])
    ax.axhline(100, color=COLORS["s_S"], linestyle="--", linewidth=1.5, label="(s, S) = 100%")
    ax.set_title("Validation reward relative to (s, S), mean over products")
    ax.set_xlabel("Training progress (%)")
    ax.set_ylabel("% of the (s, S) reward")
    ax.legend(fontsize=8)
    for ax in axes.ravel()[len(context.products) + 1:]:
        ax.set_visible(False)
    return _save(fig, "learning_curves.png")


def plot_policy_comparison() -> Path:
    comparison = _read_csv("model_comparison.csv")
    average = comparison[comparison["product"] == "average_over_products"].set_index("policy").loc[POLICY_ORDER]
    panels = [
        ("mean_reward", "Mean episode reward (average over products)", "se_reward"),
        ("fill_rate_pct", "Fill rate (%)", None),
        ("stockout_rate_pct", "Stockout rate (% of weeks)", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, (column, title, error_column) in zip(axes, panels):
        values = average[column].to_numpy()
        errors = average[error_column].to_numpy() if error_column else None
        bars = ax.bar(range(len(values)), values, yerr=errors, color=[COLORS[kind] for kind in average.index], capsize=3)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([LABELS[kind].replace(" (order-up-to S)", "").replace(" order", "") for kind in average.index], rotation=25, ha="right", fontsize=8)
        ax.set_title(title)
        if column != "mean_reward":
            ax.set_ylim(0, max(values) * 1.25)
    fig.suptitle("Held-out test seeds: baselines vs RL agents (error bars = mean standard error over test episodes)", y=1.02)
    return _save(fig, "policy_comparison.png")


def plot_cost_breakdown() -> Path:
    """Total cost per episode split into its components; purchase cost dominates, so the rest is also shown alone."""
    comparison = _read_csv("model_comparison.csv")
    average = comparison[comparison["product"] == "average_over_products"].set_index("policy").loc[POLICY_ORDER[::-1]]
    y = np.arange(len(average))
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), sharey=True)
    panels = [(axes[0], COST_PARTS, "Total cost per episode"), (axes[1], COST_PARTS[1:], "Without purchase cost (own scale)")]
    for ax, parts, title in panels:
        left = np.zeros(len(average))
        longest = float(average[[column for column, *_ in parts]].sum(axis=1).max())
        for column, label, color, ink in parts:
            values = average[column].to_numpy()
            ax.barh(y, values, left=left, height=0.55, color=color, edgecolor="white", linewidth=2, label=label)
            for position, start, value in zip(y, left, values):
                if value > 0.07 * longest:
                    ax.text(start + value / 2, position, f"{value:,.0f}", ha="center", va="center", fontsize=9, color=ink)
            left += values
        for position, total in zip(y, left):
            ax.text(total + 0.01 * longest, position, f"{total:,.0f}", ha="left", va="center", fontsize=10, fontweight="bold", color="#191919")
        ax.set_xlim(0, longest * 1.12)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Simulated cost per episode (average over products)")
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [LABELS[kind] for kind in average.index])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(COST_PARTS), frameon=False, bbox_to_anchor=(0.5, 1.05))
    return _save(fig, "cost_breakdown.png")


def rollout(env: InventoryEnv, policy: Policy, seed: int) -> pd.DataFrame:
    observation, _ = env.reset(seed=seed)
    policy.reset(seed)
    rows = []
    while True:
        start_on_hand = int(observation[0])
        observation, reward, terminated, truncated, info = env.step(policy.act(observation))
        rows.append({**info, "start_on_hand": start_on_hand, "reward": reward})
        if terminated or truncated:
            return pd.DataFrame(rows)


def plot_test_trajectory(context: Context) -> Path:
    product = context.products[len(context.products) // 2]
    env, seed = context.envs[product], config.TEST_SEEDS[0]
    agents = {"s_S": context.policies[product]["s_S"], context.best_agent: context.policies[product][context.best_agent]}
    runs = {kind: rollout(env, policy, seed) for kind, policy in agents.items()}

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    any_run = next(iter(runs.values()))
    weeks = np.arange(len(any_run))
    axes[0].bar(weeks, any_run["demand"], color="#c7ccd4", label="Demand (identical for both policies)")
    axes[0].set_ylabel("Units")
    axes[0].set_title(f"Held-out test episode: product {product}, seed {seed}")
    axes[0].legend(fontsize=8)

    for kind, run in runs.items():
        total = run["reward"].sum()
        axes[1].plot(weeks, run["start_on_hand"], marker="o", markersize=3, color=COLORS[kind], label=f"{LABELS[kind]} (episode reward {total:,.0f})")
        stockouts = run[run["lost_sales"] > 0]
        axes[1].scatter(stockouts.index, np.zeros(len(stockouts)) - 0.03 * env.capacity * (1 if kind == "s_S" else 2), marker="x", color=COLORS[kind], s=45, label=f"{LABELS[kind]}: stockout week ({len(stockouts)})")
    axes[1].axhline(env.capacity, color="black", linestyle=":", linewidth=1, label="Warehouse capacity")
    axes[1].set_ylabel("On-hand at start of week")
    axes[1].legend(fontsize=8, ncol=2)

    width = 0.4
    for offset, (kind, run) in zip((-width / 2, width / 2), runs.items()):
        axes[2].bar(weeks + offset, run["order_placed"], width, color=COLORS[kind], label=LABELS[kind])
    axes[2].set_ylabel("Order quantity (units)")
    axes[2].set_xlabel("Week of the episode")
    axes[2].legend(fontsize=8)
    return _save(fig, "test_trajectory.png")


def action_grid(env: InventoryEnv, policy: Policy, pipeline_units: int) -> np.ndarray:
    """Order quantity chosen by ``policy`` for every (on-hand, week) pair at a fixed pipeline content."""
    grid = np.full((env.capacity + 1, env.cfg.season_length), np.nan)
    for on_hand in range(env.capacity + 1):
        if on_hand + pipeline_units > env.capacity:
            continue
        for week in range(env.cfg.season_length):
            observation = np.array([on_hand, pipeline_units, *([0] * (env.lead_time - 2)), week], dtype=np.int64)
            action = policy.act(observation)
            grid[on_hand, week] = min(action * env.order_step, env.capacity - on_hand - pipeline_units)
    return grid


def plot_policy_heatmap(context: Context) -> Path:
    product = context.products[len(context.products) // 2]
    env = context.envs[product]
    typical_pipeline = min(2 * env.order_step, env.capacity)
    scenarios = [(0, "nothing in transit"), (typical_pipeline, f"{typical_pipeline} units in transit (about one week of demand)")]
    grids = {
        (agent, pipeline): action_grid(env, context.policies[product][agent], pipeline)
        for agent in RL_AGENTS
        for pipeline, _ in scenarios
    }
    vmax = max(np.nanmax(grid) for grid in grids.values())
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e6e6e6")

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=True, sharey=True)
    image = None
    for row, agent in enumerate(RL_AGENTS):
        for col, (pipeline, label) in enumerate(scenarios):
            ax = axes[row, col]
            image = ax.imshow(grids[(agent, pipeline)], origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=vmax, extent=(0, env.cfg.season_length, 0, env.capacity + 1))
            ax.set_title(f"{LABELS[agent]} | {label}")
            ax.grid(False)
            if col == 0:
                ax.set_ylabel("On-hand inventory (units)")
            if row == 1:
                ax.set_xlabel("Week of year")
    fig.colorbar(image, ax=axes, label="Recommended order quantity (units)")
    fig.suptitle(f"Learned policies, product {product} (grey = infeasible: stock + pipeline exceeds capacity)", y=0.98)
    return _save(fig, "policy_heatmap.png", tight=False)


def main() -> None:
    configure_logging()
    context = Context()
    paths = [
        plot_learning_curves(context),
        plot_policy_comparison(),
        plot_cost_breakdown(),
        plot_test_trajectory(context),
        plot_policy_heatmap(context),
    ]
    print(f"\nBest RL agent (average reward): {context.best_agent}")
    print("=== Figures saved ===")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
