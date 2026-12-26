# Task 5: Reinforcement Learning for Inventory Replenishment

![Status](https://img.shields.io/badge/status-complete-brightgreen) ![Dataset](https://img.shields.io/badge/dataset-UCI%20weekly%20sales-blue) ![Use](https://img.shields.io/badge/results-simulated-orange)

> **Simulated comparisons.** All results come from a simulator with assumed prices, costs and lead time and demand derived from one retailer's weekly history. They are not measured savings for the original retailer.

A small stochastic inventory simulator in which an agent chooses weekly replenishment orders. Classical operations-research policies (random, constant, base-stock, (s, S)) are compared with tabular Q-learning and a DQN over repeated held-out episodes, followed by stress tests. The full generated report is in [`reports/rl_inventory_report.md`](reports/rl_inventory_report.md).

## Summary

<!-- BEGIN:overview -->
- **Setting:** 5 products from the UCI weekly sales data, 200 held-out test episodes per product; every policy is evaluated on identical demand (same seeds).
- **Ranking by average test reward:** DQN (2,425.6) > Tabular Q-learning (2,195.4) > (s, S) policy (2,136.9) > Base-stock (order-up-to S) (1,975.7) > Random order (1,624.1) > Constant order (1,604.9).
- **Best policy:** DQN, +18.0% vs the tuned (s, S) (mean of per-product differences).
- **Ranking by average total cost per episode (lowest first):** DQN (4,754.9) < Tabular Q-learning (5,009.8) < (s, S) policy (5,032.9) < Base-stock (order-up-to S) (5,276.7) < Constant order (5,448.3) < Random order (5,584.3). Total cost leaves out revenue, so read it together with the reward and the fill rate.
- **End-of-episode effect:** stock left when an episode ends has no value in the simulator. The (s, S) policy ends with 49.2 units on hand or in transit, DQN with 1.5. If that stock is credited at its purchase cost, the average reward gap between them goes from +288.7 to +2.2 (DQN is then better for 2 products, worse for 2, no significant difference for 1).
- **Tabular Q-learning vs tuned (s, S), paired on test seeds:** better for 2 of 5 products, worse for 0, no significant difference for 3.
- **DQN vs tuned (s, S), paired on test seeds:** better for 5 of 5 products, worse for 0, no significant difference for 0.
- **Stress tests (10 scenarios, no retraining), Tabular Q-learning vs nominal (s, S):** better in most products in 4 scenarios, worse in most products in 4 (`demand_minus_30`, `holding_cost_x2`, `fixed_order_cost_x2`, `season_shifted`).
- **Stress tests (10 scenarios, no retraining), DQN vs nominal (s, S):** better in most products in 8 scenarios, worse in most products in 1 (`season_shifted`).
- **Best policy per stress scenario (average reward):** DQN in 6, Tabular Q-learning in 2, (s, S) re-tuned in 2.
<!-- END:overview -->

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

## Demand data

<!-- BEGIN:demand_data -->
- **Source:** UCI Sales Transactions Dataset Weekly (811 products); only the raw weekly quantity columns W0-W51 are used.
- **Product subset:** 461 products sold in at least 45 weeks with a mean of at least 3.0 units per week; 5 products were taken at evenly spaced quantiles (0.1, 0.3, 0.5, 0.7, 0.9) of their mean weekly quantity.
- **Derived demand:** Raw weekly quantities W0-W51 -> circular 3-week moving average (floor 0.1) = weekly Poisson mean; the simulator draws Poisson demand around it.

| Product | Mean raw weekly quantity | Non-zero weeks | Mean demand rate | Order step | Capacity | Starting stock |
| --- | --- | --- | --- | --- | --- | --- |
| P322 | 3.71 | 51 | 3.71 | 2 | 23 | 4 |
| P431 | 6.13 | 52 | 6.13 | 3 | 37 | 6 |
| P166 | 9.65 | 52 | 9.65 | 5 | 58 | 10 |
| P486 | 18.17 | 52 | 18.17 | 9 | 110 | 18 |
| P133 | 34.25 | 52 | 34.25 | 17 | 206 | 34 |
<!-- END:demand_data -->

## MDP formulation

One product, one decision per week, a finite horizon of `T` weeks (episodes end by time-limit truncation).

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

**Objective:** maximise the expected total reward over the horizon. Prices, costs, lead time and capacity are modelling assumptions (they are not dataset fields).

**Environment parameters**

<!-- BEGIN:mdp_parameters -->
| Parameter | Value | Meaning |
| --- | --- | --- |
| `horizon` | 52 | weeks per episode |
| `season_length` | 52 | weeks in the seasonal cycle |
| `start_week` | 0 | week of year at which every episode starts |
| `lead_time` | 2 | weeks between ordering and receiving |
| `unit_price` | 10.0 | revenue per unit sold |
| `unit_cost` | 6.0 | purchase cost per unit |
| `fixed_order_cost` | 10.0 | cost charged whenever an order is placed |
| `holding_cost` | 0.2 | cost per unit of end-of-week on-hand inventory |
| `shortage_penalty` | 3.0 | penalty per unit of lost sales |
| `capacity_weeks` | 6.0 | warehouse capacity in weeks of mean demand |
| `initial_inventory_weeks` | 1.0 | starting stock in weeks of mean demand |
| `n_actions` | 9 | number of discrete order levels |
| `order_step_fraction` | 0.5 | order step (pack size) as a fraction of mean weekly demand |

- **Observation:** [on_hand, pipeline orders (lead_time - 1 values, oldest first), week_of_year].
- **Action:** integer a in [0, n_actions - 1]; order quantity = min(a * order_step, capacity - inventory_position).
- **Reward:** `unit_price*sales - (unit_cost*order + fixed_order_cost*1[order>0]) - holding_cost*on_hand_end - shortage_penalty*lost_sales`.
- Prices, costs, lead time and capacity are modelling assumptions; they are not fields of the dataset.
<!-- END:mdp_parameters -->

## Agents and evaluation protocol

<!-- BEGIN:protocol -->
**Seed protocol** (disjoint seed sets; demand depends on the seed only, so policies are compared on identical demand)

| Set | Seeds | Episodes | Used for |
| --- | --- | --- | --- |
| train | 0-99 | 100 | tune baselines, train agents |
| validation | 1000-1049 | 50 | select the best agent checkpoint |
| test | 10000-10199 | 200 | final held-out evaluation (once) |

**Baselines** are tuned per product on the train seeds (highest mean episode reward on the training seeds, per product).

| Product | Constant order level | Base-stock S | (s, S): s | (s, S): S |
| --- | --- | --- | --- | --- |
| P322 | 6 | 20 | 12 | 22 |
| P431 | 3 | 30 | 21 | 36 |
| P166 | 2 | 40 | 30 | 50 |
| P486 | 3 | 72 | 54 | 90 |
| P133 | 2 | 136 | 119 | 153 |

**RL agents** are trained on the train seeds only and selected on the validation seeds.

| Agent | Training setup | Representation |
| --- | --- | --- |
| Tabular Q-learning | 20,000 episodes; gamma 0.99; step size 0.3 to 0.03; epsilon 1.0 to 0.05 over 60% of the episodes; validation every 1,000 episodes | state = on-hand bin x pipeline bin x season phase (12 x 9 x 13 = 1,404 states); on_hand // order_step, week_of_year // 4 |
| DQN (NumPy) | 2,000 episodes; gamma 0.99; Adam lr 0.001; batch 64; replay buffer 50,000; target network copied every 500 steps; validation every 100 episodes | network 5 - 64 - 64 - 9; inputs: on-hand and pipeline / capacity, week / 52, sin and cos of the week angle |

**Environment audit:** inventory conservation: pass, bounds and reward identity: pass, seed determinism: pass, common random numbers: pass, lead time: pass, demand statistics: pass.
<!-- END:protocol -->

## Results on held-out test seeds

<!-- BEGIN:results -->
**Average over 5 products on 200 held-out test seeds** (equal weight per product; std = standard deviation of the episode reward)

| Policy | Mean reward | Std reward | Fill rate % | Stockout rate % | Mean holding cost | Mean on-hand | vs (s, S) % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random order | 1,624.1 | 147.5 | 95.9 | 5.7 | 382.7 | 36.8 | -37.9 |
| Constant order | 1,604.9 | 156.7 | 95.6 | 11.4 | 253.0 | 24.3 | -40.9 |
| Base-stock (order-up-to S) | 1,975.7 | 103.4 | 96.5 | 6.5 | 174.5 | 16.8 | -23.1 |
| (s, S) policy | 2,136.9 | 111.4 | 94.4 | 8.5 | 208.4 | 20.0 | +0.0 |
| Tabular Q-learning | 2,195.4 | 123.5 | 95.0 | 7.0 | 307.9 | 29.6 | +1.5 |
| DQN | 2,425.6 | 91.6 | 95.4 | 8.2 | 192.8 | 18.5 | +18.0 |

**Mean test reward per product** (best in bold)

| Product | Random order | Constant order | Base-stock (order-up-to S) | (s, S) policy | Tabular Q-learning | DQN |
| --- | --- | --- | --- | --- | --- | --- |
| P322 | 71.9 | 43.1 | 133.9 | 346.2 | 347.7 | **448.6** |
| P431 | 418.9 | 398.8 | 477.9 | 724.9 | 722.0 | **876.2** |
| P166 | 964.6 | 925.0 | 1,135.6 | 1,346.3 | 1,386.3 | **1,556.4** |
| P486 | 2,124.0 | 2,094.5 | 2,601.2 | 2,711.6 | 2,714.1 | **3,037.1** |
| P133 | 4,541.0 | 4,562.8 | 5,530.1 | 5,555.4 | 5,806.9 | **6,209.9** |
<!-- END:results -->

![Reward, fill rate and stockout rate of all policies](reports/figures/policy_comparison.png)

![Learning curves of the RL agents vs the (s, S) reference](reports/figures/learning_curves.png)

![One held-out test episode: (s, S) vs the best RL agent](reports/figures/test_trajectory.png)

![Learned order quantity vs on-hand stock and week of year](reports/figures/policy_heatmap.png)

## Cost breakdown

<!-- BEGIN:costs -->
`total cost = purchase + fixed order + holding + shortage penalty` and `reward = revenue - total cost`.

**How the numbers are aggregated.** Each cost is summed over the 52 weeks of one test episode, then averaged over the 200 test episodes of that policy and product. The average below is the unweighted mean of the 5 product means, so larger products contribute larger amounts.

**Cost per episode, average over 5 products**

| Policy | Purchase | Fixed order | Holding | Shortage penalty | **Total cost** | Revenue | Reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random order | 4,664.5 | 455.2 | 382.7 | 81.9 | **5,584.3** | 7,208.4 | 1,624.1 |
| Constant order | 4,554.5 | 512.3 | 253.0 | 128.5 | **5,448.3** | 7,053.2 | 1,604.9 |
| Base-stock (order-up-to S) | 4,548.8 | 484.6 | 174.5 | 68.8 | **5,276.7** | 7,252.4 | 1,975.7 |
| (s, S) policy | 4,510.9 | 220.1 | 208.4 | 93.5 | **5,032.9** | 7,169.8 | 2,136.9 |
| Tabular Q-learning | 4,286.8 | 332.1 | 307.9 | 82.9 | **5,009.8** | 7,205.2 | 2,195.4 |
| DQN | 4,230.8 | 241.0 | 192.8 | 90.3 | **4,754.9** | 7,180.5 | 2,425.6 |

**Mean total cost per product** (lowest in bold)

| Product | Random order | Constant order | Base-stock (order-up-to S) | (s, S) policy | Tabular Q-learning | DQN |
| --- | --- | --- | --- | --- | --- | --- |
| P322 | 1,751.1 | 1,833.9 | 1,711.1 | 1,400.8 | 1,410.2 | **1,369.9** |
| P431 | 2,607.1 | 2,706.5 | 2,581.0 | 2,259.7 | 2,251.5 | **2,131.0** |
| P166 | 3,905.1 | 3,786.7 | 3,720.6 | 3,442.7 | 3,510.5 | **3,258.0** |
| P486 | 6,925.5 | 7,077.8 | 6,476.9 | 6,208.9 | 6,206.8 | **5,930.3** |
| P133 | 12,733.0 | 11,836.8 | 11,893.7 | 11,852.5 | 11,670.2 | **11,085.3** |

Total cost leaves out revenue. A policy that orders and sells less also spends less, so the lowest total cost is not automatically the best policy.

**End-of-episode stock.** Stock left when an episode ends has no value in the simulator. The (s, S) policy ends with 49.2 units on hand or in transit, DQN with 1.5. If that stock is credited at its purchase cost, the average reward gap between them goes from +288.7 to +2.2 (DQN is then better for 2 products, worse for 2, no significant difference for 1). The agents were trained on the reward without this credit, so this is a check on how to read the ranking, not a new ranking.

| Policy | Units left at the end | Reward | Reward with end stock credited |
| --- | --- | --- | --- |
| Random order | 71.0 | 1,624.1 | 2,050.0 |
| Constant order | 68.2 | 1,604.9 | 2,013.9 |
| Base-stock (order-up-to S) | 47.3 | 1,975.7 | 2,259.5 |
| (s, S) policy | 49.2 | 2,136.9 | 2,432.3 |
| Tabular Q-learning | 8.4 | 2,195.4 | 2,245.5 |
| DQN | 1.5 | 2,425.6 | 2,434.5 |

**Paired differences to the tuned (s, S)** on the same test seeds, with 95% confidence intervals

| Product | Agent | Total cost difference | 95% CI | Verdict | Reward difference, end stock credited | 95% CI | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P322 | Tabular Q-learning | +9.4 | [2.4, 16.4] | higher cost | -78.5 | [-83.9, -73.2] | worse |
| P322 | DQN | -31.0 | [-36.1, -25.8] | lower cost | +25.2 | [21.0, 29.4] | better |
| P431 | Tabular Q-learning | -8.2 | [-17.6, 1.2] | no significant difference | -136.2 | [-144.9, -127.5] | worse |
| P431 | DQN | -128.6 | [-135.3, -122.0] | lower cost | +17.5 | [11.4, 23.6] | better |
| P166 | Tabular Q-learning | +67.8 | [54.5, 81.2] | higher cost | -125.1 | [-133.9, -116.3] | worse |
| P166 | DQN | -184.6 | [-192.6, -176.6] | lower cost | +6.5 | [-1.7, 14.7] | no significant difference |
| P486 | Tabular Q-learning | -2.2 | [-26.0, 21.7] | no significant difference | -306.9 | [-328.1, -285.6] | worse |
| P486 | DQN | -278.6 | [-291.3, -265.9] | lower cost | -19.9 | [-32.9, -6.9] | worse |
| P133 | Tabular Q-learning | -182.3 | [-204.3, -160.3] | lower cost | -287.3 | [-298.6, -276.1] | worse |
| P133 | DQN | -767.2 | [-782.2, -752.1] | lower cost | -18.2 | [-35.1, -1.3] | worse |
<!-- END:costs -->

![Total simulated cost per episode and its components](reports/figures/cost_breakdown.png)

## Paired comparison against the tuned (s, S)

<!-- BEGIN:paired_tests -->
Mean reward difference to the tuned (s, S) on the same test seeds, with a 95% confidence interval (mean +/- 1.96 standard errors).

| Product | Agent | Mean difference | 95% CI | Verdict |
| --- | --- | --- | --- | --- |
| P322 | Tabular Q-learning | +1.5 | [-5.4, 8.4] | no significant difference |
| P322 | DQN | +102.4 | [96.4, 108.3] | better |
| P431 | Tabular Q-learning | -2.9 | [-13.1, 7.2] | no significant difference |
| P431 | DQN | +151.3 | [142.9, 159.8] | better |
| P166 | Tabular Q-learning | +40.0 | [26.3, 53.6] | better |
| P166 | DQN | +210.1 | [199.5, 220.6] | better |
| P486 | Tabular Q-learning | +2.5 | [-21.2, 26.2] | no significant difference |
| P486 | DQN | +325.5 | [307.0, 344.1] | better |
| P133 | Tabular Q-learning | +251.5 | [229.0, 273.9] | better |
| P133 | DQN | +654.4 | [633.2, 675.6] | better |

Re-simulating every saved policy reproduced the stored results (largest reward difference 1.8e-12).
<!-- END:paired_tests -->

## Sensitivity and stress tests

<!-- BEGIN:sensitivity -->
The agents and the nominal baseline parameters are **not retrained**; they are evaluated on the held-out test seeds in shifted environments. The re-tuned (s, S) baseline is tuned on the first 50 TRAIN seeds of each shifted environment (an operator who knows the shift). Cost scenarios change the reward definition; compare policies inside a scenario, not rewards across scenarios.

| Scenario | Shift |
| --- | --- |
| `nominal` | Training conditions |
| `demand_plus_30` | Demand rates +30% |
| `demand_minus_30` | Demand rates -30% |
| `volatile_demand` | Overdispersed demand (same mean, variance = mean + 0.1 * mean^2) |
| `lead_time_plus_1` | Replenishment lead time +1 week |
| `stockout_penalty_x2` | Stockout (lost-sales) penalty x2 |
| `holding_cost_x2` | Holding cost x2 |
| `fixed_order_cost_x2` | Fixed ordering cost x2 |
| `season_shifted` | Episodes start 26 weeks later in the seasonal cycle |
| `combined_stress` | Demand +30%, lead time +1 week and stockout penalty x2 together |

**Average test reward** (mean over products)

| Scenario | (s, S) nominal | (s, S) re-tuned | Base-stock nominal | Tabular Q-learning | DQN |
| --- | --- | --- | --- | --- | --- |
| `nominal` | 2,136.9 | 2,134.6 | 1,975.7 | 2,195.4 | 2,425.6 |
| `demand_plus_30` | 2,622.0 | 2,794.0 | 2,446.3 | 2,827.0 | 2,676.7 |
| `demand_minus_30` | 1,335.1 | 1,481.6 | 1,080.6 | 1,177.1 | 1,554.9 |
| `volatile_demand` | 2,037.6 | 2,052.4 | 1,876.8 | 2,121.8 | 2,306.8 |
| `lead_time_plus_1` | 1,677.4 | 1,879.5 | 1,584.4 | 1,999.3 | 1,885.6 |
| `stockout_penalty_x2` | 2,043.3 | 2,058.4 | 1,907.0 | 2,112.5 | 2,335.3 |
| `holding_cost_x2` | 1,928.4 | 1,969.3 | 1,801.2 | 1,887.4 | 2,232.9 |
| `fixed_order_cost_x2` | 1,916.8 | 1,936.9 | 1,491.1 | 1,863.2 | 2,184.6 |
| `season_shifted` | 2,185.9 | 2,194.0 | 2,033.7 | 1,696.7 | 2,043.4 |
| `combined_stress` | 807.5 | 2,106.2 | 594.7 | 1,709.9 | 657.5 |

**Reward difference to the nominal (s, S) in the same scenario**, % of its nominal-scenario reward (mean over products; because products differ in scale, this mean of percentages can differ in sign from the difference of the average rewards above)

| Scenario | (s, S) nominal | (s, S) re-tuned | Base-stock nominal | Tabular Q-learning | DQN |
| --- | --- | --- | --- | --- | --- |
| `nominal` | +0.0 | -0.1 | -23.1 | +1.5 | +18.0 |
| `demand_plus_30` | +0.0 | +8.3 | -16.6 | +5.3 | +14.1 |
| `demand_minus_30` | +0.0 | +5.5 | -29.7 | -8.0 | +11.9 |
| `volatile_demand` | +0.0 | +0.7 | -21.9 | +1.9 | +17.3 |
| `lead_time_plus_1` | +0.0 | +7.9 | -16.7 | +11.3 | +17.2 |
| `stockout_penalty_x2` | +0.0 | +0.8 | -20.1 | +2.2 | +19.5 |
| `holding_cost_x2` | +0.0 | +0.7 | -22.4 | -1.3 | +18.8 |
| `fixed_order_cost_x2` | +0.0 | +1.4 | -54.2 | -10.6 | +15.4 |
| `season_shifted` | +0.0 | +0.4 | -22.8 | -29.0 | -6.5 |
| `combined_stress` | +0.0 | +50.4 | -10.9 | +29.3 | +3.8 |

**Paired verdicts per product** (products where the agent is better / worse / not significantly different)

| Scenario | Q-learning vs nominal (s, S) | DQN vs nominal (s, S) | Q-learning vs re-tuned (s, S) | DQN vs re-tuned (s, S) |
| --- | --- | --- | --- | --- |
| `nominal` | 2 / 0 / 3 | 5 / 0 / 0 | 2 / 0 / 3 | 5 / 0 / 0 |
| `demand_plus_30` | 3 / 2 / 0 | 4 / 1 / 0 | 2 / 3 / 0 | 3 / 2 / 0 |
| `demand_minus_30` | 0 / 5 / 0 | 5 / 0 / 0 | 0 / 5 / 0 | 5 / 0 / 0 |
| `volatile_demand` | 3 / 1 / 1 | 5 / 0 / 0 | 2 / 1 / 2 | 5 / 0 / 0 |
| `lead_time_plus_1` | 4 / 0 / 1 | 5 / 0 / 0 | 3 / 0 / 2 | 3 / 2 / 0 |
| `stockout_penalty_x2` | 2 / 0 / 3 | 5 / 0 / 0 | 2 / 1 / 2 | 5 / 0 / 0 |
| `holding_cost_x2` | 0 / 3 / 2 | 5 / 0 / 0 | 0 / 2 / 3 | 5 / 0 / 0 |
| `fixed_order_cost_x2` | 1 / 4 / 0 | 5 / 0 / 0 | 1 / 4 / 0 | 5 / 0 / 0 |
| `season_shifted` | 0 / 5 / 0 | 0 / 5 / 0 | 0 / 5 / 0 | 0 / 5 / 0 |
| `combined_stress` | 3 / 0 / 2 | 2 / 2 / 1 | 0 / 5 / 0 | 0 / 5 / 0 |

- **Tabular Q-learning:** worse than the nominal (s, S) in most products in `demand_minus_30`, `holding_cost_x2`, `fixed_order_cost_x2`, `season_shifted`; compared with an (s, S) re-tuned for the shift it is better in most products in 1 of 10 scenarios and worse in 5 (`demand_plus_30`, `demand_minus_30`, `fixed_order_cost_x2`, `season_shifted`, `combined_stress`).
- **DQN:** worse than the nominal (s, S) in most products in `season_shifted`; compared with an (s, S) re-tuned for the shift it is better in most products in 8 of 10 scenarios and worse in 2 (`season_shifted`, `combined_stress`).
- **Scenarios where a simple reorder policy has the highest average reward:** `season_shifted`, `combined_stress`.
<!-- END:sensitivity -->

![Sensitivity and stress tests](reports/figures/sensitivity_analysis.png)

## Limitations

<!-- BEGIN:limitations -->
- **Tabular discretization trade-off:** the Q-table uses 12 x 9 x 13 bins (1,404 states); bins are as wide as the order step and the season is cut into coarse phases. Only 60-68% of the states were ever visited, so unvisited states default to "do not order"; finer bins would need far more data.
- **Function approximation:** the DQN is a small NumPy network trained once per product with limited tuning; deep-learning frameworks, larger networks and hyper-parameter searches were not explored.
- **Single training run:** each agent was trained once per product (one random seed); variability across training seeds is not measured. Agents saw 100 distinct demand paths (the train seeds), re-used many times.
- **Finite horizon without salvage value:** episodes last 52 weeks and stock left at the end has no value, so agents can learn to run stock down near the end of the episode. The *Cost breakdown* section shows how much of the reward gap depends on this. In the season-shifted stress test the agents are worse than the nominal (s, S) in 5 (Q-learning) and 5 (DQN) of 5 products, which is consistent with agents that exploit the position inside the episode.
- **Sim-to-real gap:** prices, costs, lead time and capacity are assumptions, demand is Poisson around a smoothed one-year history of each product, and promotions, trends, correlated demand, supplier uncertainty and multi-product constraints are not modelled. The results are simulated comparisons, not measured savings for the original retailer.
- **Stationary vs non-stationary demand:** training and evaluation use the same seasonal demand profile. The stress tests show how fixed policies behave when demand, lead time or costs shift; a deployed agent would need monitoring and periodic retraining, and a re-tuned simple policy is a strong competitor after a shift.
- **Scope of the evidence:** 5 products, 200 test episodes each, equal weight per product in the averages; confidence intervals use test-seed variability only.
<!-- END:limitations -->

## Quick start

```cmd
pip install -r task-05-rl-inventory\requirements.txt
python task-05-rl-inventory\src\data_loader.py
python task-05-rl-inventory\src\verify_env.py
python task-05-rl-inventory\src\baselines.py
python task-05-rl-inventory\src\train_qlearning.py
python task-05-rl-inventory\src\train_dqn.py
python task-05-rl-inventory\src\compare_policies.py
python task-05-rl-inventory\src\visualize.py
python task-05-rl-inventory\src\sensitivity.py
python task-05-rl-inventory\src\build_report.py
````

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
