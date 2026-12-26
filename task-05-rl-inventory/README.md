# Task 5: Reinforcement Learning for Inventory Replenishment

![Status](https://img.shields.io/badge/status-complete-brightgreen) ![Dataset](https://img.shields.io/badge/dataset-UCI%20weekly%20sales-blue) ![Use](https://img.shields.io/badge/results-simulated-orange)

> **Simulated comparisons.** All results come from a simulator with assumed prices, costs and lead time and demand derived from one retailer's weekly history. They are not measured savings for the original retailer.

A small stochastic inventory simulator in which an agent chooses weekly replenishment orders. Classical operations-research policies (random, constant, base-stock, (s, S)) are compared with tabular Q-learning and a DQN over repeated held-out episodes, followed by stress tests. This page shows the main results; every table is in the full report, [`reports/rl_inventory_report.md`](reports/rl_inventory_report.md).

## Summary

<!-- BEGIN:headline -->
- **Best policy by reward:** DQN with an average test reward of 2,425.6, against 2,136.9 for the tuned (s, S) policy (+18.0%, mean of the per-product differences).
- **Lowest total cost:** DQN, 4,754.9 per episode against 5,032.9 for (s, S).
- **Read this gain with care:** stock left when an episode ends has no value in the simulator. The (s, S) policy ends with 49.2 units on hand or in transit, DQN with 1.5. If that stock is credited at its purchase cost, the average reward gap between them goes from +288.7 to +2.2 (DQN is then better for 2 products, worse for 2, no significant difference for 1).
- **Tabular Q-learning vs (s, S), same test episodes:** better reward for 2 of 5 products, worse for 0, no significant difference for 3.
- **DQN vs (s, S), same test episodes:** better reward for 5 of 5 products, worse for 0, no significant difference for 0.
<!-- END:headline -->

## Results on held-out test seeds

<!-- BEGIN:results_average -->
Average over 5 products (equal weight) and 200 held-out test episodes per product. Every policy faces exactly the same demand.

| Policy | Mean reward | Std reward | Total cost | Fill rate % | Stockout rate % | Reward vs (s, S) % |
| --- | --- | --- | --- | --- | --- | --- |
| Random order | 1,624.1 | 147.5 | 5,584.3 | 95.9 | 5.7 | -37.9 |
| Constant order | 1,604.9 | 156.7 | 5,448.3 | 95.6 | 11.4 | -40.9 |
| Base-stock (order-up-to S) | 1,975.7 | 103.4 | 5,276.7 | 96.5 | 6.5 | -23.1 |
| (s, S) policy | 2,136.9 | 111.4 | 5,032.9 | 94.4 | 8.5 | +0.0 |
| Tabular Q-learning | 2,195.4 | 123.5 | 5,009.8 | 95.0 | 7.0 | +1.5 |
| DQN | 2,425.6 | 91.6 | 4,754.9 | 95.4 | 8.2 | +18.0 |

Rewards per product and the paired tests with confidence intervals are in the [full report](reports/rl_inventory_report.md#baselines-vs-rl-agents-on-held-out-test-seeds).
<!-- END:results_average -->

![Reward, fill rate and stockout rate of all policies](reports/figures/policy_comparison.png)

## Cost breakdown

<!-- BEGIN:cost_summary -->
`total cost = purchase + fixed order + holding + shortage penalty` and `reward = revenue - total cost`.

**How the numbers are aggregated.** Each cost is summed over the 52 weeks of one test episode, then averaged over the 200 test episodes of that policy and product. The table shows the unweighted mean of the 5 product means.

| Policy | Purchase | Fixed order | Holding | Shortage penalty | **Total cost** | Revenue | Reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random order | 4,664.5 | 455.2 | 382.7 | 81.9 | **5,584.3** | 7,208.4 | 1,624.1 |
| Constant order | 4,554.5 | 512.3 | 253.0 | 128.5 | **5,448.3** | 7,053.2 | 1,604.9 |
| Base-stock (order-up-to S) | 4,548.8 | 484.6 | 174.5 | 68.8 | **5,276.7** | 7,252.4 | 1,975.7 |
| (s, S) policy | 4,510.9 | 220.1 | 208.4 | 93.5 | **5,032.9** | 7,169.8 | 2,136.9 |
| Tabular Q-learning | 4,286.8 | 332.1 | 307.9 | 82.9 | **5,009.8** | 7,205.2 | 2,195.4 |
| DQN | 4,230.8 | 241.0 | 192.8 | 90.3 | **4,754.9** | 7,180.5 | 2,425.6 |

Total cost leaves out revenue. A policy that orders and sells less also spends less, so the lowest total cost is not automatically the best policy. The same table for every product is in the [full report](reports/rl_inventory_report.md#cost-breakdown), and every test episode is in [`policy_episode_costs.csv`](reports/metrics/policy_episode_costs.csv).

**End-of-episode stock.** Stock left when an episode ends has no value in the simulator, so a policy gains by buying less near the end. The last column credits the leftover units at their purchase cost.

| Policy | Units left at the end | Reward | Reward with end stock credited |
| --- | --- | --- | --- |
| Random order | 71.0 | 1,624.1 | 2,050.0 |
| Constant order | 68.2 | 1,604.9 | 2,013.9 |
| Base-stock (order-up-to S) | 47.3 | 1,975.7 | 2,259.5 |
| (s, S) policy | 49.2 | 2,136.9 | 2,432.3 |
| Tabular Q-learning | 8.4 | 2,195.4 | 2,245.5 |
| DQN | 1.5 | 2,425.6 | 2,434.5 |

The agents were trained on the reward without this credit, so this is a check on how to read the ranking, not a new ranking.
<!-- END:cost_summary -->

![Total simulated cost per episode and its components](reports/figures/cost_breakdown.png)

## How the agents behave

**Learning curves of the RL agents vs the (s, S) reference**

![Learning curves of the RL agents vs the (s, S) reference](reports/figures/learning_curves.png)

**One held-out test episode: (s, S) vs the best RL agent**

![One held-out test episode: (s, S) vs the best RL agent](reports/figures/test_trajectory.png)

**Learned order quantity vs on-hand stock and week of year**

![Learned order quantity vs on-hand stock and week of year](reports/figures/policy_heatmap.png)

## Sensitivity and stress tests

<!-- BEGIN:stress_summary -->
The policies are **not retrained**; they run in 10 scenarios, the training conditions plus 9 shifted ones. "Re-tuned (s, S)" is an operator who knows about the shift and tunes the simple policy again. Compare policies inside a row, not across rows.

| Scenario | Shift | (s, S) nominal | (s, S) re-tuned | Q-learning | DQN |
| --- | --- | --- | --- | --- | --- |
| `nominal` | Training conditions | 2,136.9 | 2,134.6 | 2,195.4 | 2,425.6 |
| `demand_plus_30` | Demand rates +30% | 2,622.0 | 2,794.0 | 2,827.0 | 2,676.7 |
| `demand_minus_30` | Demand rates -30% | 1,335.1 | 1,481.6 | 1,177.1 | 1,554.9 |
| `volatile_demand` | Overdispersed demand (same mean, variance = mean + 0.1 * mean^2) | 2,037.6 | 2,052.4 | 2,121.8 | 2,306.8 |
| `lead_time_plus_1` | Replenishment lead time +1 week | 1,677.4 | 1,879.5 | 1,999.3 | 1,885.6 |
| `stockout_penalty_x2` | Stockout (lost-sales) penalty x2 | 2,043.3 | 2,058.4 | 2,112.5 | 2,335.3 |
| `holding_cost_x2` | Holding cost x2 | 1,928.4 | 1,969.3 | 1,887.4 | 2,232.9 |
| `fixed_order_cost_x2` | Fixed ordering cost x2 | 1,916.8 | 1,936.9 | 1,863.2 | 2,184.6 |
| `season_shifted` | Episodes start 26 weeks later in the seasonal cycle | 2,185.9 | 2,194.0 | 1,696.7 | 2,043.4 |
| `combined_stress` | Demand +30%, lead time +1 week and stockout penalty x2 together | 807.5 | 2,106.2 | 1,709.9 | 657.5 |

- **Tabular Q-learning:** worse than the nominal (s, S) in most products in `demand_minus_30`, `holding_cost_x2`, `fixed_order_cost_x2`, `season_shifted`; compared with an (s, S) re-tuned for the shift it is better in most products in 1 of 10 scenarios and worse in 5 (`demand_plus_30`, `demand_minus_30`, `fixed_order_cost_x2`, `season_shifted`, `combined_stress`).
- **DQN:** worse than the nominal (s, S) in most products in `season_shifted`; compared with an (s, S) re-tuned for the shift it is better in most products in 8 of 10 scenarios and worse in 2 (`season_shifted`, `combined_stress`).
- **Scenarios where a simple reorder policy has the highest average reward:** `season_shifted`, `combined_stress`.

The other baselines and the paired verdicts per product are in the [full report](reports/rl_inventory_report.md#sensitivity-and-stress-tests).
<!-- END:stress_summary -->

![Sensitivity and stress tests](reports/figures/sensitivity_analysis.png)

## How the simulation works

<!-- BEGIN:setup -->
- **Demand:** weekly quantities of 5 products from the UCI Sales Transactions Dataset Weekly, taken at evenly spaced sales levels. A smoothed weekly profile is the mean of a Poisson demand.
- **State:** on-hand stock, orders in transit and week of the year.
- **Action:** one of 9 order sizes each week, limited by the warehouse capacity.
- **Reward:** revenue minus purchase, fixed order, holding and shortage costs.
- **Episode:** 52 weeks, lead time 2 weeks, unit price 10.0, unit cost 6.0, fixed order cost 10.0, holding cost 0.2 per unit and week, shortage penalty 3.0 per lost unit. These values are assumptions, not dataset fields.
- **Seeds:** 100 train, 50 validation, 200 test episodes with no overlap. Baselines are tuned and agents are trained on the train seeds, the agent checkpoint is chosen on validation, and the test seeds are used for evaluation only.
- **Agents:** tabular Q-learning (20,000 episodes) and a DQN written in NumPy (2,000 episodes).
- **Environment audit:** 6 of 6 checks pass (inventory conservation, bounds and reward identity, seed determinism, common random numbers, lead time, demand statistics).

The full MDP definition, the product table, the tuned parameters and the agent settings are in the [full report](reports/rl_inventory_report.md#demand-data-and-product-subset).
<!-- END:setup -->

## Changes after the technical review

<!-- BEGIN:review -->
This task was revised after the technical review of the Elevvo Pathways Program (Machine Learning Level 3).

| Finding | Priority | What changed |
| --- | --- | --- |
| The final policy comparison did not show the total simulated cost as its own measure, and had no shortage-cost column. | Medium | `model_comparison.csv` now has the total cost per episode and every component: purchase, fixed order, holding and shortage. Reward stays a separate measure. `policy_episode_costs.csv` lists the same values for every policy, product and test episode. The aggregation is documented under *Cost breakdown*. |

- **Checks:** the components add up to the total cost, and revenue minus total cost equals the reward, on all 6,000 test episodes (largest error 1e-11). `compare_policies.py` stops if either identity fails.
- **What did not change:** the trained agents and the tuned baselines are the same, and re-simulating them reproduced the earlier rewards (largest difference 1.8e-12).
- **Also fixed:** `visualize.py` was empty in the repository, so four figures were missing from this page. It is restored, with a new cost figure.
- **Also added:** the cost columns showed that much of the agents' advantage comes from lower purchases, so the stock left at the end of an episode is now reported as well (see *End-of-episode stock*).
<!-- END:review -->

## Limitations

<!-- BEGIN:main_limitations -->
- **Single training run:** each agent was trained once per product (one random seed); variability across training seeds is not measured. Agents saw 100 distinct demand paths (the train seeds), re-used many times.
- **Finite horizon without salvage value:** episodes last 52 weeks and stock left at the end has no value, so agents can learn to run stock down near the end of the episode. The *Cost breakdown* section shows how much of the reward gap depends on this. In the season-shifted stress test the agents are worse than the nominal (s, S) in 5 (Q-learning) and 5 (DQN) of 5 products, which is consistent with agents that exploit the position inside the episode.
- **Sim-to-real gap:** prices, costs, lead time and capacity are assumptions, demand is Poisson around a smoothed one-year history of each product, and promotions, trends, correlated demand, supplier uncertainty and multi-product constraints are not modelled. The results are simulated comparisons, not measured savings for the original retailer.
- **Scope of the evidence:** 5 products, 200 test episodes each, equal weight per product in the averages; confidence intervals use test-seed variability only.

The complete list is in the [full report](reports/rl_inventory_report.md#practical-limitations).
<!-- END:main_limitations -->

## Quick start

Tested with Python 3.14 on Windows; the paths use forward slashes, so the same commands should also work on Linux and macOS.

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
```

## Project structure

```text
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
```

> **Simulated comparisons.** All results come from a simulator with assumed prices, costs and lead time and demand derived from one retailer's weekly history. They are not measured savings for the original retailer.
