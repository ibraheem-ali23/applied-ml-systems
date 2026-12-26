"""Build the RL inventory report and the task README from the saved metric files.

Every number in the generated Markdown is read from reports/metrics/ (JSON / CSV); nothing is typed by hand.

Outputs
  * reports/rl_inventory_report.md - every table
  * README.md - a shorter version: the main tables and all figures, as populated Markdown between <!-- BEGIN:name --> / <!-- END:name --> marker blocks.
    If README.md already contains all marker blocks only those blocks are replaced (text you wrote
    outside the markers is kept); otherwise the complete README is created from the built-in template.

Run (after sensitivity.py):
    python task-05-rl-inventory\\src\\build_report.py
"""

from __future__ import annotations

import json
import logging

import pandas as pd

import config
from utils import configure_logging

logger = logging.getLogger(__name__)

README_PATH = config.TASK_DIR / "README.md"
REPORT_PATH = config.TASK_DIR / "reports" / "rl_inventory_report.md"
REPORT_LINK = "reports/rl_inventory_report.md"
BLOCK_NAMES = ["headline", "results_average", "cost_summary", "stress_summary", "setup", "review", "main_limitations"]  # README blocks

POLICY_ORDER = ["random", "constant", "base_stock", "s_S", "q_learning", "dqn"]
SENS_POLICY_ORDER = ["s_S", "s_S_retuned", "base_stock", "q_learning", "dqn"]
SENS_LABELS = {
    "s_S": "(s, S) nominal",
    "s_S_retuned": "(s, S) re-tuned",
    "base_stock": "Base-stock nominal",
    "q_learning": "Tabular Q-learning",
    "dqn": "DQN",
}
PARAMETER_MEANING = {
    "horizon": "weeks per episode",
    "season_length": "weeks in the seasonal cycle",
    "start_week": "week of year at which every episode starts",
    "lead_time": "weeks between ordering and receiving",
    "unit_price": "revenue per unit sold",
    "unit_cost": "purchase cost per unit",
    "fixed_order_cost": "cost charged whenever an order is placed",
    "holding_cost": "cost per unit of end-of-week on-hand inventory",
    "shortage_penalty": "penalty per unit of lost sales",
    "capacity_weeks": "warehouse capacity in weeks of mean demand",
    "initial_inventory_weeks": "starting stock in weeks of mean demand",
    "n_actions": "number of discrete order levels",
    "order_step_fraction": "order step (pack size) as a fraction of mean weekly demand",
}
FIGURES = [
    ("policy_comparison.png", "Reward, fill rate and stockout rate of all policies"),
    ("learning_curves.png", "Learning curves of the RL agents vs the (s, S) reference"),
    ("test_trajectory.png", "One held-out test episode: (s, S) vs the best RL agent"),
    ("policy_heatmap.png", "Learned order quantity vs on-hand stock and week of year"),
]
COST_FIGURES = [("cost_breakdown.png", "Total simulated cost per episode and its components")]
SENSITIVITY_FIGURES = [("sensitivity_analysis.png", "Sensitivity and stress tests")]
COST_COLUMNS = [
    ("mean_purchase_cost", "Purchase"),
    ("mean_fixed_order_cost", "Fixed order"),
    ("mean_holding_cost", "Holding"),
    ("mean_shortage_cost", "Shortage penalty"),
    ("mean_total_cost", "**Total cost**"),
    ("mean_revenue", "Revenue"),
    ("mean_reward", "Reward"),
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def begin(name: str) -> str:
    return "<" + "!-- BEGIN:" + name + " --" + ">"


def end(name: str) -> str:
    return "<" + "!-- END:" + name + " --" + ">"


def wrap(name: str, content: str) -> str:
    return f"{begin(name)}\n{content.strip()}\n{end(name)}"


def read_json(filename: str) -> dict:
    path = config.METRICS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline steps first.")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(filename: str) -> pd.DataFrame:
    path = config.METRICS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline steps first.")
    return pd.read_csv(path)


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def num(value: float, digits: int = 1) -> str:
    return f"{float(value):,.{digits}f}"


def signed(value: float, digits: int = 1) -> str:
    return f"{float(value):+,.{digits}f}"


def join_names(names: list[str]) -> str:
    return ", ".join(f"`{name}`" for name in names) if names else "none"


class Data:
    """All saved results used by the report."""

    def __init__(self) -> None:
        self.env = read_json("env_config.json")
        self.baselines = read_json("baseline_results.json")
        self.rl = read_json("rl_comparison.json")
        self.q = read_json("qlearning_results.json")
        self.dqn = read_json("dqn_results.json")
        self.sens = read_json("sensitivity_summary.json")
        self.comparison = read_csv("model_comparison.csv")
        self.labels = self.rl["protocol"]["policies"]
        self.params = self.env["environment"]["parameters"]
        self.products = [item["product"] for item in self.env["environment"]["products"]]
        self.n_products = len(self.products)
        self.n_test = self.rl["protocol"]["test_seeds"]["count"]


# --------------------------------------------------------------------------- #
# Blocks (all numbers come from the files)
# --------------------------------------------------------------------------- #
def block_overview(d: Data) -> str:
    average = d.rl["average_over_products"]
    ranking = d.rl["ranking_by_average_reward"]
    best = ranking[0]
    verdicts = d.rl["paired_verdict_counts_vs_s_S"]
    lines = [
        f"- **Setting:** {d.n_products} products from the UCI weekly sales data, {d.n_test} held-out test episodes per product; "
        "every policy is evaluated on identical demand (same seeds).",
        "- **Ranking by average test reward:** " + " > ".join(f"{d.labels[kind]} ({num(average[kind]['mean_reward'])})" for kind in ranking) + ".",
        f"- **Best policy:** {d.labels[best]}, {signed(average[best]['gap_vs_s_S_pct'])}% vs the tuned (s, S) (mean of per-product differences).",
    ]
    for agent in ("q_learning", "dqn"):
        counts = verdicts[agent]
        lines.append(
            f"- **{d.labels[agent]} vs tuned (s, S), paired on test seeds:** better for {counts['better']} of {d.n_products} products, "
            f"worse for {counts['worse']}, no significant difference for {counts['no significant difference']}."
        )
    sens = d.sens
    n_scenarios = len(sens["scenarios"])
    for agent in ("q_learning", "dqn"):
        wins = [s for s, c in sens["paired_verdict_counts_vs_nominal_s_S"].items() if c[agent]["better"] > d.n_products / 2]
        losses = [s for s, c in sens["paired_verdict_counts_vs_nominal_s_S"].items() if c[agent]["worse"] > d.n_products / 2]
        lines.append(
            f"- **Stress tests ({n_scenarios} scenarios, no retraining), {d.labels[agent]} vs nominal (s, S):** better in most products in "
            f"{len(wins)} scenarios, worse in most products in {len(losses)} ({join_names(losses)})."
        )
    best_counts: dict[str, int] = {}
    for kind in sens["best_policy_per_scenario"].values():
        best_counts[kind] = best_counts.get(kind, 0) + 1
    by_cost = d.rl["ranking_by_average_total_cost"]
    lines.insert(3, "- **Ranking by average total cost per episode (lowest first):** " + " < ".join(f"{d.labels[kind]} ({num(average[kind]['mean_total_cost'])})" for kind in by_cost) + ". Total cost leaves out revenue, so read it together with the reward and the fill rate.")
    lines.insert(4, "- **End-of-episode effect:** " + end_stock_sentence(d, best))
    lines.append("- **Best policy per stress scenario (average reward):** " + ", ".join(f"{SENS_LABELS[k]} in {v}" for k, v in sorted(best_counts.items(), key=lambda item: -item[1])) + ".")
    return "\n".join(lines)


def end_stock_sentence(d: Data, agent: str) -> str:
    """How much of the reward gap to (s, S) depends on giving leftover stock no value."""
    average = d.rl["average_over_products"]
    credited = d.rl["end_stock_credited_at_purchase_cost"]
    counts = credited["paired_verdict_counts_vs_s_S"][agent] if agent in credited["paired_verdict_counts_vs_s_S"] else None
    gap = average[agent]["mean_reward"] - average["s_S"]["mean_reward"]
    credited_gap = credited["average_reward"][agent] - credited["average_reward"]["s_S"]
    text = (
        f"stock left when an episode ends has no value in the simulator. The (s, S) policy ends with {num(average['s_S']['mean_end_stock_units'])} units on hand or in transit, "
        f"{d.labels[agent]} with {num(average[agent]['mean_end_stock_units'])}. If that stock is credited at its purchase cost, the average reward gap between them goes from {signed(gap)} to {signed(credited_gap)}"
    )
    if counts:
        text += f" ({d.labels[agent]} is then better for {counts['better']} products, worse for {counts['worse']}, no significant difference for {counts['no significant difference']})"
    return text + "."


def block_review(d: Data) -> str:
    check = d.rl["cost_identity_check"]
    reproduced = d.rl["reproducibility_check"]["max_abs_reward_difference_after_resimulation"]
    return (
        "This task was revised after the technical review of the Elevvo Pathways Program (Machine Learning Level 3).\n\n"
        "| Finding | Priority | What changed |\n| --- | --- | --- |\n"
        "| The final policy comparison did not show the total simulated cost as its own measure, and had no shortage-cost column. | Medium | "
        "`model_comparison.csv` now has the total cost per episode and every component: purchase, fixed order, holding and shortage. Reward stays a separate measure. "
        "`policy_episode_costs.csv` lists the same values for every policy, product and test episode. The aggregation is documented under *Cost breakdown*. |\n\n"
        f"- **Checks:** the components add up to the total cost, and revenue minus total cost equals the reward, on all {check['episodes_checked']:,} test episodes (largest error {check['max_abs_error']:.0e}). `compare_policies.py` stops if either identity fails.\n"
        f"- **What did not change:** the trained agents and the tuned baselines are the same, and re-simulating them reproduced the earlier rewards (largest difference {reproduced:.1e}).\n"
        "- **Also fixed:** `visualize.py` was empty in the repository, so four figures were missing from this page. It is restored, with a new cost figure.\n"
        "- **Also added:** the cost columns showed that much of the agents' advantage comes from lower purchases, so the stock left at the end of an episode is now reported as well (see *End-of-episode stock*)."
    )


def cost_row(row: pd.Series) -> list[str]:
    return [f"**{num(row[column])}**" if column == "mean_total_cost" else num(row[column]) for column, _ in COST_COLUMNS]


def block_costs(d: Data) -> str:
    average = d.comparison[d.comparison["product"] == "average_over_products"].set_index("policy")
    rows = [[d.labels[kind], *cost_row(average.loc[kind])] for kind in POLICY_ORDER]
    per_product = d.comparison[d.comparison["product"] != "average_over_products"].pivot(index="product", columns="policy", values="mean_total_cost")
    product_rows = []
    for product in d.products:
        lowest = per_product.loc[product].idxmin()
        product_rows.append([product] + [(f"**{num(per_product.loc[product, kind])}**" if kind == lowest else num(per_product.loc[product, kind])) for kind in POLICY_ORDER])
    paired_rows = []
    credited = d.rl["end_stock_credited_at_purchase_cost"]
    for product in d.products:
        for agent in ("q_learning", "dqn"):
            cost = d.rl["paired_total_cost_difference_vs_s_S"][product][agent]
            stock = credited["paired_difference_vs_s_S"][product][agent]
            paired_rows.append([product, d.labels[agent], signed(cost["mean_difference"]), f"[{num(cost['ci95'][0])}, {num(cost['ci95'][1])}]", cost["verdict"],
                                signed(stock["mean_difference"]), f"[{num(stock['ci95'][0])}, {num(stock['ci95'][1])}]", stock["verdict"]])
    end_rows = [[d.labels[kind], num(average.loc[kind, "mean_end_stock_units"]), num(average.loc[kind, "mean_reward"]), num(credited["average_reward"][kind])] for kind in POLICY_ORDER]
    return (
        "`total cost = purchase + fixed order + holding + shortage penalty` and `reward = revenue - total cost`.\n\n"
        f"**How the numbers are aggregated.** Each cost is summed over the {d.params['horizon']} weeks of one test episode, then averaged over the {d.n_test} test episodes of that policy and product. "
        f"The average below is the unweighted mean of the {d.n_products} product means, so larger products contribute larger amounts.\n\n"
        f"**Cost per episode, average over {d.n_products} products**\n\n{md_table(['Policy'] + [label for _, label in COST_COLUMNS], rows)}\n\n"
        f"**Mean total cost per product** (lowest in bold)\n\n{md_table(['Product'] + [d.labels[kind] for kind in POLICY_ORDER], product_rows)}\n\n"
        "Total cost leaves out revenue. A policy that orders and sells less also spends less, so the lowest total cost is not automatically the best policy.\n\n"
        "**End-of-episode stock.** " + (lambda text: text[0].upper() + text[1:])(end_stock_sentence(d, d.rl["ranking_by_average_reward"][0])) + " "
        "The agents were trained on the reward without this credit, so this is a check on how to read the ranking, not a new ranking.\n\n"
        f"{md_table(['Policy', 'Units left at the end', 'Reward', 'Reward with end stock credited'], end_rows)}\n\n"
        "**Paired differences to the tuned (s, S)** on the same test seeds, with 95% confidence intervals\n\n"
        f"{md_table(['Product', 'Agent', 'Total cost difference', '95% CI', 'Verdict', 'Reward difference, end stock credited', '95% CI', 'Verdict'], paired_rows)}"
    )


def block_costs_detail(d: Data) -> str:
    """Every component for every policy and product (report only)."""
    table = d.comparison[d.comparison["product"] != "average_over_products"].set_index(["product", "policy"])
    rows = [[product, d.labels[kind], *cost_row(table.loc[(product, kind)])] for product in d.products for kind in POLICY_ORDER]
    return f"**Cost per episode for every product and policy** (mean over {d.n_test} test episodes)\n\n{md_table(['Product', 'Policy'] + [label for _, label in COST_COLUMNS], rows)}"


def block_demand_data(d: Data) -> str:
    source = d.env["demand_source"]
    products = d.env["environment"]["products"]
    rows = []
    for product, selected in zip(products, source["selected"]):
        rows.append([product["product"], num(selected["mean_weekly_quantity"], 2), selected["nonzero_weeks"], num(product["mean_weekly_demand"], 2), product["order_step"], product["capacity"], product["initial_inventory"]])
    table = md_table(["Product", "Mean raw weekly quantity", "Non-zero weeks", "Mean demand rate", "Order step", "Capacity", "Starting stock"], rows)
    return (
        f"- **Source:** {source['dataset']} ({source['products_in_dataset']} products); only the raw weekly quantity columns W0-W51 are used.\n"
        f"- **Product subset:** {source['products_eligible']} products sold in at least {source['min_nonzero_weeks']} weeks with a mean of at least "
        f"{source['min_mean_weekly_demand']} units per week; {d.n_products} products were taken at evenly spaced quantiles ({', '.join(str(q) for q in source['quantiles'])}) of their mean weekly quantity.\n"
        f"- **Derived demand:** {source['method']}\n\n{table}"
    )


def block_mdp_parameters(d: Data) -> str:
    rows = [[f"`{name}`", value, PARAMETER_MEANING.get(name, "")] for name, value in d.params.items()]
    environment = d.env["environment"]
    return (
        f"{md_table(['Parameter', 'Value', 'Meaning'], rows)}\n\n"
        f"- **Observation:** {environment['observation']}.\n- **Action:** {environment['action']}.\n"
        f"- **Reward:** `{environment['reward']}`.\n- {environment['parameter_note']}"
    )


def block_protocol(d: Data) -> str:
    seeds = d.env["seeds"]
    seed_rows = [
        ["train", f"{seeds['train']['first']}-{seeds['train']['last']}", seeds["train"]["count"], "tune baselines, train agents"],
        ["validation", f"{seeds['validation']['first']}-{seeds['validation']['last']}", seeds["validation"]["count"], "select the best agent checkpoint"],
        ["test", f"{seeds['test']['first']}-{seeds['test']['last']}", seeds["test"]["count"], "final held-out evaluation (once)"],
    ]
    tuned = d.baselines["tuned_parameters"]
    tuned_rows = [
        [product, tuned[product]["constant"]["parameters"]["level"], tuned[product]["base_stock"]["parameters"]["S"], tuned[product]["s_S"]["parameters"]["s"], tuned[product]["s_S"]["parameters"]["S"]]
        for product in d.products
    ]
    q_cfg, dqn_cfg = d.q["hyper_parameters"], d.dqn["hyper_parameters"]
    first_q = next(iter(d.q["per_product"].values()))
    first_dqn = next(iter(d.dqn["per_product"].values()))
    agent_rows = [
        ["Tabular Q-learning", f"{q_cfg['episodes']:,} episodes; gamma {q_cfg['gamma']}; step size {q_cfg['alpha_start']} to {q_cfg['alpha_min']}; epsilon {q_cfg['epsilon_start']} to {q_cfg['epsilon_min']} over {q_cfg['exploration_fraction']:.0%} of the episodes; validation every {q_cfg['eval_every']:,} episodes",
         f"state = on-hand bin x pipeline bin x season phase ({' x '.join(str(n) for n in first_q['state_shape'])} = {first_q['n_states']:,} states); {d.q['state_discretization']['on_hand_bin']}, {d.q['state_discretization']['season_phase']}"],
        ["DQN (NumPy)", f"{dqn_cfg['episodes']:,} episodes; gamma {dqn_cfg['gamma']}; Adam lr {dqn_cfg['learning_rate']}; batch {dqn_cfg['batch_size']}; replay buffer {dqn_cfg['buffer_size']:,}; target network copied every {dqn_cfg['target_update_steps']} steps; validation every {dqn_cfg['eval_every']} episodes",
         f"network {' - '.join(str(n) for n in first_dqn['network_sizes'])}; inputs: {d.dqn['input_features']}"],
    ]
    audit = d.env["audit"]
    audit_text = ", ".join(f"{name.replace('_', ' ')}: {'pass' if item['passed'] else 'FAIL'}" for name, item in audit.items())
    return (
        f"**Seed protocol** (disjoint seed sets; demand depends on the seed only, so policies are compared on identical demand)\n\n{md_table(['Set', 'Seeds', 'Episodes', 'Used for'], seed_rows)}\n\n"
        f"**Baselines** are tuned per product on the train seeds ({d.baselines['protocol']['tuning_objective']}).\n\n"
        f"{md_table(['Product', 'Constant order level', 'Base-stock S', '(s, S): s', '(s, S): S'], tuned_rows)}\n\n"
        f"**RL agents** are trained on the train seeds only and selected on the validation seeds.\n\n{md_table(['Agent', 'Training setup', 'Representation'], agent_rows)}\n\n"
        f"**Environment audit:** {audit_text}."
    )


def block_results(d: Data) -> str:
    average = d.comparison[d.comparison["product"] == "average_over_products"].set_index("policy")
    rows = [
        [d.labels[kind], num(average.loc[kind, "mean_reward"]), num(average.loc[kind, "std_reward"]), num(average.loc[kind, "fill_rate_pct"]),
         num(average.loc[kind, "stockout_rate_pct"]), num(average.loc[kind, "mean_holding_cost"]), num(average.loc[kind, "mean_on_hand"]), signed(average.loc[kind, "gap_vs_s_S_pct"])]
        for kind in POLICY_ORDER
    ]
    headers = ["Policy", "Mean reward", "Std reward", "Fill rate %", "Stockout rate %", "Mean holding cost", "Mean on-hand", "vs (s, S) %"]
    per_product = d.comparison[d.comparison["product"] != "average_over_products"].pivot(index="product", columns="policy", values="mean_reward")
    product_rows = []
    for product in d.products:
        best = per_product.loc[product].idxmax()
        product_rows.append([product] + [(f"**{num(per_product.loc[product, kind])}**" if kind == best else num(per_product.loc[product, kind])) for kind in POLICY_ORDER])
    return (
        f"**Average over {d.n_products} products on {d.n_test} held-out test seeds** (equal weight per product; std = standard deviation of the episode reward)\n\n"
        f"{md_table(headers, rows)}\n\n**Mean test reward per product** (best in bold)\n\n"
        f"{md_table(['Product'] + [d.labels[kind] for kind in POLICY_ORDER], product_rows)}"
    )


def block_paired(d: Data) -> str:
    rows = []
    for product in d.products:
        for agent in ("q_learning", "dqn"):
            item = d.rl["paired_difference_vs_s_S"][product][agent]
            rows.append([product, d.labels[agent], signed(item["mean_difference"]), f"[{num(item['ci95'][0])}, {num(item['ci95'][1])}]", item["verdict"]])
    return (
        "Mean reward difference to the tuned (s, S) on the same test seeds, with a 95% confidence interval (mean +/- 1.96 standard errors).\n\n"
        f"{md_table(['Product', 'Agent', 'Mean difference', '95% CI', 'Verdict'], rows)}\n\n"
        f"Re-simulating every saved policy reproduced the stored results (largest reward difference {d.rl['reproducibility_check']['max_abs_reward_difference_after_resimulation']:.1e})."
    )


def stress_findings(d: Data) -> str:
    sens = d.sens
    names = list(sens["scenarios"])
    findings = []
    for agent in ("q_learning", "dqn"):
        losses = [s for s, c in sens["paired_verdict_counts_vs_nominal_s_S"].items() if c[agent]["worse"] > d.n_products / 2]
        losses_retuned = [s for s, c in sens["paired_verdict_counts_vs_retuned_s_S"].items() if c[agent]["worse"] > d.n_products / 2]
        wins_retuned = [s for s, c in sens["paired_verdict_counts_vs_retuned_s_S"].items() if c[agent]["better"] > d.n_products / 2]
        findings.append(
            f"- **{d.labels[agent]}:** worse than the nominal (s, S) in most products in {join_names(losses)}; compared with an (s, S) re-tuned for the shift it is better in most products in "
            f"{len(wins_retuned)} of {len(names)} scenarios and worse in {len(losses_retuned)} ({join_names(losses_retuned)})."
        )
    simple_wins = [s for s, kind in sens["best_policy_per_scenario"].items() if kind in ("s_S", "s_S_retuned", "base_stock")]
    findings.append(f"- **Scenarios where a simple reorder policy has the highest average reward:** {join_names(simple_wins)}.")
    return "\n".join(findings)


def block_sensitivity(d: Data) -> str:
    sens = d.sens
    names = list(sens["scenarios"])
    scenario_rows = [[f"`{name}`", sens["scenarios"][name]["description"]] for name in names]
    reward_rows = [[f"`{name}`"] + [num(sens["average_reward"][name][kind]) for kind in SENS_POLICY_ORDER] for name in names]
    gap_rows = [[f"`{name}`"] + [signed(sens["average_gap_vs_s_S_pct_of_nominal_reward"][name][kind]) for kind in SENS_POLICY_ORDER] for name in names]
    headers = ["Scenario"] + [SENS_LABELS[kind] for kind in SENS_POLICY_ORDER]
    verdict_rows = []
    for name in names:
        fixed, retuned = sens["paired_verdict_counts_vs_nominal_s_S"][name], sens["paired_verdict_counts_vs_retuned_s_S"][name]
        row = [f"`{name}`"]
        for agent in ("q_learning", "dqn"):
            row.append(f"{fixed[agent]['better']} / {fixed[agent]['worse']} / {fixed[agent]['no significant difference']}")
        for agent in ("q_learning", "dqn"):
            row.append(f"{retuned[agent]['better']} / {retuned[agent]['worse']} / {retuned[agent]['no significant difference']}")
        verdict_rows.append(row)
    return (
        "The agents and the nominal baseline parameters are **not retrained**; they are evaluated on the held-out test seeds in shifted environments. "
        f"The re-tuned (s, S) baseline is {sens['protocol']['retuned_s_S']}. {sens['protocol']['reward_note'][0].upper() + sens['protocol']['reward_note'][1:]}.\n\n"
        f"{md_table(['Scenario', 'Shift'], scenario_rows)}\n\n**Average test reward** (mean over products)\n\n{md_table(headers, reward_rows)}\n\n"
        f"**Reward difference to the nominal (s, S) in the same scenario**, % of its nominal-scenario reward (mean over products; because products differ in scale, this mean of percentages can differ in sign from the difference of the average rewards above)\n\n{md_table(headers, gap_rows)}\n\n"
        "**Paired verdicts per product** (products where the agent is better / worse / not significantly different)\n\n"
        f"{md_table(['Scenario', 'Q-learning vs nominal (s, S)', 'DQN vs nominal (s, S)', 'Q-learning vs re-tuned (s, S)', 'DQN vs re-tuned (s, S)'], verdict_rows)}\n\n"
        + stress_findings(d)
    )


def block_limitations(d: Data) -> str:
    visited = [info["states_visited"] / info["n_states"] for info in d.q["per_product"].values()]
    first_q = next(iter(d.q["per_product"].values()))
    train_paths = d.env["seeds"]["train"]["count"]
    horizon = d.params["horizon"]
    sens = d.sens
    season = sens["paired_verdict_counts_vs_nominal_s_S"].get("season_shifted")
    season_text = ""
    if season:
        season_text = (
            f" In the season-shifted stress test the agents are worse than the nominal (s, S) in {season['q_learning']['worse']} (Q-learning) and "
            f"{season['dqn']['worse']} (DQN) of {d.n_products} products"
        )
        if min(season["q_learning"]["worse"], season["dqn"]["worse"]) > d.n_products / 2:
            season_text += ", which is consistent with agents that exploit the position inside the episode."
        else:
            season_text += "."
    return "\n".join(
        [
            f"- **Tabular discretization trade-off:** the Q-table uses {' x '.join(str(n) for n in first_q['state_shape'])} bins ({first_q['n_states']:,} states); bins are as wide as the order step and the season is cut into coarse phases. "
            f"Only {num(100 * min(visited), 0)}-{num(100 * max(visited), 0)}% of the states were ever visited, so unvisited states default to \"do not order\"; finer bins would need far more data.",
            "- **Function approximation:** the DQN is a small NumPy network trained once per product with limited tuning; deep-learning frameworks, larger networks and hyper-parameter searches were not explored.",
            f"- **Single training run:** each agent was trained once per product (one random seed); variability across training seeds is not measured. Agents saw {train_paths} distinct demand paths (the train seeds), re-used many times.",
            f"- **Finite horizon without salvage value:** episodes last {horizon} weeks and stock left at the end has no value, so agents can learn to run stock down near the end of the episode. The *Cost breakdown* section shows how much of the reward gap depends on this.{season_text}",
            "- **Sim-to-real gap:** prices, costs, lead time and capacity are assumptions, demand is Poisson around a smoothed one-year history of each product, and promotions, trends, correlated demand, supplier uncertainty and multi-product constraints are not modelled. The results are simulated comparisons, not measured savings for the original retailer.",
            "- **Stationary vs non-stationary demand:** training and evaluation use the same seasonal demand profile. The stress tests show how fixed policies behave when demand, lead time or costs shift; a deployed agent would need monitoring and periodic retraining, and a re-tuned simple policy is a strong competitor after a shift.",
            f"- **Scope of the evidence:** {d.n_products} products, {d.n_test} test episodes each, equal weight per product in the averages; confidence intervals use test-seed variability only.",
        ]
    )


# --------------------------------------------------------------------------- #
# Shorter blocks for the README (the full tables stay in the report)
# --------------------------------------------------------------------------- #
def block_headline(d: Data) -> str:
    average = d.rl["average_over_products"]
    ranking = d.rl["ranking_by_average_reward"]
    best = ranking[0]
    verdicts = d.rl["paired_verdict_counts_vs_s_S"]
    lowest_cost = d.rl["ranking_by_average_total_cost"][0]
    lines = [
        f"- **Best policy by reward:** {d.labels[best]} with an average test reward of {num(average[best]['mean_reward'])}, against {num(average['s_S']['mean_reward'])} for the tuned (s, S) policy "
        f"({signed(average[best]['gap_vs_s_S_pct'])}%, mean of the per-product differences).",
        f"- **Lowest total cost:** {d.labels[lowest_cost]}, {num(average[lowest_cost]['mean_total_cost'])} per episode against {num(average['s_S']['mean_total_cost'])} for (s, S).",
        "- **Read this gain with care:** " + end_stock_sentence(d, best),
    ]
    for agent in ("q_learning", "dqn"):
        counts = verdicts[agent]
        lines.append(
            f"- **{d.labels[agent]} vs (s, S), same test episodes:** better reward for {counts['better']} of {d.n_products} products, "
            f"worse for {counts['worse']}, no significant difference for {counts['no significant difference']}."
        )
    return "\n".join(lines)


def average_reward_table(d: Data) -> str:
    average = d.comparison[d.comparison["product"] == "average_over_products"].set_index("policy")
    columns = [("mean_reward", "Mean reward"), ("std_reward", "Std reward"), ("mean_total_cost", "Total cost"), ("fill_rate_pct", "Fill rate %"), ("stockout_rate_pct", "Stockout rate %")]
    rows = [[d.labels[kind], *[num(average.loc[kind, column]) for column, _ in columns], signed(average.loc[kind, "gap_vs_s_S_pct"])] for kind in POLICY_ORDER]
    return md_table(["Policy"] + [label for _, label in columns] + ["Reward vs (s, S) %"], rows)


def block_results_average(d: Data) -> str:
    return (
        f"Average over {d.n_products} products (equal weight) and {d.n_test} held-out test episodes per product. Every policy faces exactly the same demand.\n\n"
        f"{average_reward_table(d)}\n\n"
        f"Rewards per product and the paired tests with confidence intervals are in the [full report]({REPORT_LINK}#baselines-vs-rl-agents-on-held-out-test-seeds)."
    )


def block_cost_summary(d: Data) -> str:
    average = d.comparison[d.comparison["product"] == "average_over_products"].set_index("policy")
    credited = d.rl["end_stock_credited_at_purchase_cost"]
    rows = [[d.labels[kind], *cost_row(average.loc[kind])] for kind in POLICY_ORDER]
    end_rows = [[d.labels[kind], num(average.loc[kind, "mean_end_stock_units"]), num(average.loc[kind, "mean_reward"]), num(credited["average_reward"][kind])] for kind in POLICY_ORDER]
    return (
        "`total cost = purchase + fixed order + holding + shortage penalty` and `reward = revenue - total cost`.\n\n"
        f"**How the numbers are aggregated.** Each cost is summed over the {d.params['horizon']} weeks of one test episode, then averaged over the {d.n_test} test episodes of that policy and product. "
        f"The table shows the unweighted mean of the {d.n_products} product means.\n\n"
        f"{md_table(['Policy'] + [label for _, label in COST_COLUMNS], rows)}\n\n"
        "Total cost leaves out revenue. A policy that orders and sells less also spends less, so the lowest total cost is not automatically the best policy. "
        f"The same table for every product is in the [full report]({REPORT_LINK}#cost-breakdown), and every test episode is in "
        "[`policy_episode_costs.csv`](reports/metrics/policy_episode_costs.csv).\n\n"
        "**End-of-episode stock.** Stock left when an episode ends has no value in the simulator, so a policy gains by buying less near the end. "
        "The last column credits the leftover units at their purchase cost.\n\n"
        f"{md_table(['Policy', 'Units left at the end', 'Reward', 'Reward with end stock credited'], end_rows)}\n\n"
        "The agents were trained on the reward without this credit, so this is a check on how to read the ranking, not a new ranking."
    )


def block_stress_summary(d: Data) -> str:
    sens = d.sens
    names = list(sens["scenarios"])
    rows = [[f"`{name}`", sens["scenarios"][name]["description"], *[num(sens["average_reward"][name][kind]) for kind in ("s_S", "s_S_retuned", "q_learning", "dqn")]] for name in names]
    return (
        f"The policies are **not retrained**; they run in {len(names)} scenarios, the training conditions plus {len(names) - 1} shifted ones. \"Re-tuned (s, S)\" is an operator who knows about the shift and tunes the simple policy again. "
        "Compare policies inside a row, not across rows.\n\n"
        f"{md_table(['Scenario', 'Shift', '(s, S) nominal', '(s, S) re-tuned', 'Q-learning', 'DQN'], rows)}\n\n"
        f"{stress_findings(d)}\n\n"
        f"The other baselines and the paired verdicts per product are in the [full report]({REPORT_LINK}#sensitivity-and-stress-tests)."
    )


def block_setup(d: Data) -> str:
    source, seeds, p = d.env["demand_source"], d.env["seeds"], d.params
    seed_text = ", ".join(f"{seeds[name]['count']} {name}" for name in ("train", "validation", "test"))
    audit = d.env["audit"]
    passed = sum(1 for item in audit.values() if item["passed"])
    return (
        f"- **Demand:** weekly quantities of {d.n_products} products from the {source['dataset']}, taken at evenly spaced sales levels. A smoothed weekly profile is the mean of a Poisson demand.\n"
        "- **State:** on-hand stock, orders in transit and week of the year.\n"
        f"- **Action:** one of {p['n_actions']} order sizes each week, limited by the warehouse capacity.\n"
        "- **Reward:** revenue minus purchase, fixed order, holding and shortage costs.\n"
        f"- **Episode:** {p['horizon']} weeks, lead time {p['lead_time']} weeks, unit price {p['unit_price']}, unit cost {p['unit_cost']}, fixed order cost {p['fixed_order_cost']}, "
        f"holding cost {p['holding_cost']} per unit and week, shortage penalty {p['shortage_penalty']} per lost unit. These values are assumptions, not dataset fields.\n"
        f"- **Seeds:** {seed_text} episodes with no overlap. Baselines are tuned and agents are trained on the train seeds, the agent checkpoint is chosen on validation, and the test seeds are used for evaluation only.\n"
        f"- **Agents:** tabular Q-learning ({d.q['hyper_parameters']['episodes']:,} episodes) and a DQN written in NumPy ({d.dqn['hyper_parameters']['episodes']:,} episodes).\n"
        f"- **Environment audit:** {passed} of {len(audit)} checks pass ({', '.join(name.replace('_', ' ') for name in audit)}).\n\n"
        f"The full MDP definition, the product table, the tuned parameters and the agent settings are in the [full report]({REPORT_LINK}#demand-data-and-product-subset)."
    )


def block_main_limitations(d: Data) -> str:
    """The limitations that change how the results are read; the report lists all of them."""
    keep = ("Finite horizon without salvage value", "Single training run", "Sim-to-real gap", "Scope of the evidence")
    lines = [line for line in block_limitations(d).split("\n") if line.startswith(tuple(f"- **{title}:**" for title in keep))]
    if len(lines) != len(keep):
        raise ValueError("A limitation shown in the README is missing from block_limitations().")
    return "\n".join(lines) + f"\n\nThe complete list is in the [full report]({REPORT_LINK}#practical-limitations)."


def build_blocks(d: Data) -> dict[str, str]:
    return {
        "headline": block_headline(d),
        "results_average": block_results_average(d),
        "cost_summary": block_cost_summary(d),
        "stress_summary": block_stress_summary(d),
        "setup": block_setup(d),
        "main_limitations": block_main_limitations(d),
        "overview": block_overview(d),
        "review": block_review(d),
        "demand_data": block_demand_data(d),
        "mdp_parameters": block_mdp_parameters(d),
        "protocol": block_protocol(d),
        "results": block_results(d),
        "costs": block_costs(d),
        "costs_detail": block_costs_detail(d),
        "paired_tests": block_paired(d),
        "sensitivity": block_sensitivity(d),
        "limitations": block_limitations(d),
    }


# --------------------------------------------------------------------------- #
# Static text
# --------------------------------------------------------------------------- #
DISCLAIMER = (
    "> **Simulated comparisons.** All results come from a simulator with assumed prices, costs and lead time and demand derived from one retailer's weekly history. "
    "They are not measured savings for the original retailer."
)

MDP_TEXT = r"""One product, one decision per week, a finite horizon of `T` weeks (episodes end by time-limit truncation).

| Symbol | Meaning |
| --- | --- |
| `I_t` | on-hand inventory at the start of week `t` (after arrivals) |
| `o_{t-1}, ..., o_{t-L+1}` | orders in transit (the pipeline), `L` = lead time in weeks |
| `IP_t` | inventory position = `I_t` + sum of pipeline orders |
| `w_t` | week-of-year index (time / seasonality index) |
| `C` | warehouse capacity |
| `Delta`, `A` | order step (pack size) and number of discrete order levels |
| `lambda_w` | Poisson mean demand of week-of-year `w`, derived from the dataset |
| `p, c, K, h, pi` | unit price, unit purchase cost, fixed cost per order, holding cost per unit-week, penalty per lost unit |

**State** `s_t = (I_t, o_{t-L+1}, ..., o_{t-1}, w_t)`: on-hand inventory, the orders in the pipeline (lead time) and the week-of-year index that carries seasonality and time.

**Action** `a_t in {0, ..., A-1}`: order level. The order quantity is `q_t = min(a_t * Delta, C - IP_t)`, so inventory position never exceeds the capacity.

**Transition dynamics**

````text
D_t      ~ Poisson(lambda_{w_t})            demand, drawn from the episode seed only (independent of actions)
sales_t  = min(I_t, D_t)                    lost sales, no backorders
lost_t   = D_t - sales_t
I'_t     = I_t - sales_t                    end-of-week stock
I_{t+1}  = I'_t + o_{t-L+1}                 the order placed L weeks ago is received
pipeline = (o_{t-L+2}, ..., o_{t-1}, q_t)   the new order enters the pipeline
w_{t+1}  = (w_t + 1) mod season length
````

**Reward**

````text
r_t = p * sales_t                           revenue
      - (c * q_t + K * 1[q_t > 0])          ordering cost
      - h * I'_t                            holding cost (end-of-week stock)
      - pi * lost_t                         stockout / lost-sales penalty
````

**Objective:** maximise the expected total reward over the horizon. Prices, costs, lead time and capacity are modelling assumptions (they are not dataset fields)."""

QUICK_START = """Tested with Python 3.14 on Windows; the paths use forward slashes, so the same commands should also work on Linux and macOS.

```bash
pip install -r task-05-rl-inventory/requirements.txt
python task-05-rl-inventory/src/data_loader.py
python task-05-rl-inventory/src/verify_env.py
python task-05-rl-inventory/src/baselines.py
python task-05-rl-inventory/src/train_qlearning.py
python task-05-rl-inventory/src/train_dqn.py
python task-05-rl-inventory/src/compare_policies.py
python task-05-rl-inventory/src/visualize.py
python task-05-rl-inventory/src/sensitivity.py
python task-05-rl-inventory/src/build_report.py
```"""

STRUCTURE = r"""```text
task-05-rl-inventory/
|-- data/                    # raw dataset (git-ignored)
|-- models/                  # Q-tables and DQN weights
|-- reports/
|   |-- rl_inventory_report.md   # generated report
|   |-- figures/             # charts
|   `-- metrics/             # JSON / CSV metrics
|-- src/
|   |-- config.py            # paths, dataset settings, seed protocol
|   |-- utils.py             # logging + JSON helpers
|   |-- data_loader.py       # UCI weekly data -> demand profiles
|   |-- env.py               # stochastic inventory environment
|   |-- verify_env.py        # environment audit
|   |-- baselines.py         # random, constant, base-stock, (s, S)
|   |-- rl_common.py         # shared RL helpers
|   |-- train_qlearning.py   # tabular Q-learning
|   |-- train_dqn.py         # DQN (NumPy)
|   |-- compare_policies.py  # unified comparison + paired tests
|   |-- visualize.py         # figures
|   |-- sensitivity.py       # stress tests
|   `-- build_report.py      # this report and README
|-- requirements.txt
`-- README.md
```"""


def figure_links(figures: list[tuple[str, str]], prefix: str, captions: bool = False) -> str:
    """Markdown images for the figures that exist; a missing one is logged instead of dropped silently."""
    missing = [name for name, _ in figures if not (config.FIGURES_DIR / name).exists()]
    if missing:
        logger.warning("Figures not found, run visualize.py and sensitivity.py first: %s", ", ".join(missing))
    return "\n\n".join((f"**{caption}**\n\n" if captions else "") + f"![{caption}]({prefix}/{name})" for name, caption in figures if name not in missing)


def render_readme(blocks: dict[str, str]) -> str:
    sections = [
        "# Task 5: Reinforcement Learning for Inventory Replenishment",
        "![Status](https://img.shields.io/badge/status-complete-brightgreen) ![Dataset](https://img.shields.io/badge/dataset-UCI%20weekly%20sales-blue) ![Use](https://img.shields.io/badge/results-simulated-orange)",
        DISCLAIMER,
        "A small stochastic inventory simulator in which an agent chooses weekly replenishment orders. Classical operations-research policies (random, constant, base-stock, (s, S)) are compared with tabular Q-learning and a DQN over repeated held-out episodes, followed by stress tests. This page shows the main results; every table is in the full report, [`reports/rl_inventory_report.md`](reports/rl_inventory_report.md).",
        "## Summary\n\n" + wrap("headline", blocks["headline"]),
        "## Results on held-out test seeds\n\n" + wrap("results_average", blocks["results_average"]) + "\n\n" + figure_links(FIGURES[:1], "reports/figures"),
        "## Cost breakdown\n\n" + wrap("cost_summary", blocks["cost_summary"]) + "\n\n" + figure_links(COST_FIGURES, "reports/figures"),
        "## How the agents behave\n\n" + figure_links(FIGURES[1:], "reports/figures", captions=True),
        "## Sensitivity and stress tests\n\n" + wrap("stress_summary", blocks["stress_summary"]) + "\n\n" + figure_links(SENSITIVITY_FIGURES, "reports/figures"),
        "## How the simulation works\n\n" + wrap("setup", blocks["setup"]),
        "## Changes after the technical review\n\n" + wrap("review", blocks["review"]),
        "## Limitations\n\n" + wrap("main_limitations", blocks["main_limitations"]),
        "## Quick start\n\n" + QUICK_START,
        "## Project structure\n\n" + STRUCTURE,
        DISCLAIMER,
    ]
    return "\n\n".join(section.strip() for section in sections) + "\n"


def inject_blocks(text: str, blocks: dict[str, str]) -> str | None:
    """Replace the content between the marker blocks; None if any marker is missing."""
    for name in BLOCK_NAMES:
        if begin(name) not in text or end(name) not in text or text.find(end(name)) < text.find(begin(name)):
            return None
    for name in BLOCK_NAMES:
        start, stop = text.find(begin(name)), text.find(end(name))
        text = text[: start] + wrap(name, blocks[name]) + text[stop + len(end(name)):]
    return text


def render_report(blocks: dict[str, str]) -> str:
    sections = [
        "# Report: Reinforcement Learning for Inventory Replenishment",
        DISCLAIMER,
        "## Summary\n\n" + blocks["overview"],
        "## Changes after the technical review\n\n" + blocks["review"],
        "## Demand data and product subset\n\n" + blocks["demand_data"],
        "## MDP design\n\n" + MDP_TEXT + "\n\n**Environment parameters**\n\n" + blocks["mdp_parameters"],
        "## Agents and evaluation protocol\n\n" + blocks["protocol"],
        "## Baselines vs RL agents on held-out test seeds\n\n" + blocks["results"] + "\n\n" + figure_links(FIGURES, "figures"),
        "## Cost breakdown\n\n" + blocks["costs"] + "\n\n" + blocks["costs_detail"] + "\n\n" + figure_links(COST_FIGURES, "figures"),
        "## Paired comparison against the tuned (s, S)\n\n" + blocks["paired_tests"],
        "## Sensitivity and stress tests\n\n" + blocks["sensitivity"] + "\n\n" + figure_links(SENSITIVITY_FIGURES, "figures"),
        "## Practical limitations\n\n" + blocks["limitations"],
        DISCLAIMER,
    ]
    return "\n\n".join(section.strip() for section in sections) + "\n"


def main() -> None:
    configure_logging()
    blocks = build_blocks(Data())

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_report(blocks), encoding="utf-8")
    logger.info("Wrote %s", REPORT_PATH)

    existing = README_PATH.read_text(encoding="utf-8") if README_PATH.exists() else ""
    injected = inject_blocks(existing, blocks) if existing else None
    if injected is not None:
        README_PATH.write_text(injected, encoding="utf-8")
        mode = "updated the marker blocks of the existing README"
    else:
        README_PATH.write_text(render_readme(blocks), encoding="utf-8")
        mode = "created the full README from the template"
    logger.info("README: %s", mode)

    print(f"\nReport: {REPORT_PATH}")
    print(f"README: {README_PATH} ({mode})")


if __name__ == "__main__":
    main()
