# Task 5: Reinforcement Learning for Inventory Replenishment

> **Status:** work in progress (Day 1 of 3).
> All results are **simulated comparisons** under assumed prices, costs and lead time. They are not measured savings for the original retailer.

A small stochastic inventory simulator in which an agent chooses weekly replenishment orders. Classical operations-research policies (random, constant, base-stock, (s, S)) are compared with tabular Q-learning over repeated held-out episodes.

## Demand data

Source: UCI *Sales Transactions Dataset Weekly* (811 products, 52 weeks). Only the **raw weekly quantity columns `W0`-`W51`** are used, never the normalized columns.

1. Keep products that sold in at least 45 of the 52 weeks and whose mean weekly quantity is at least 3.
2. Sort them by mean weekly quantity and take 5 products at evenly spaced quantiles (10% to 90%).
3. The weekly mean demand of a product is the circular 3-week moving average of its raw quantities.
4. The simulator draws **Poisson** demand around that weekly mean, so demand is stochastic and seasonal.

## MDP formulation

One product, one decision per week, finite horizon of `T = 52` weeks (episodes end by time-limit truncation).

**Notation**

| Symbol | Meaning |
| --- | --- |
| `I_t` | on-hand inventory at the start of week `t` (after arrivals) |
| `o_{t-1}, ..., o_{t-L+1}` | orders in transit (the pipeline), `L` = lead time in weeks |
| `IP_t` | inventory position = `I_t` + sum of pipeline orders |
| `w_t` | week-of-year index (time / seasonality index) |
| `C` | warehouse capacity |
| `Delta` | order step (pack size); `A` = number of discrete order levels |
| `lambda_w` | Poisson mean demand of week-of-year `w`, derived from the dataset |
| `p, c, K, h, pi` | unit price, unit purchase cost, fixed cost per order, holding cost per unit-week, penalty per lost unit |

**State** `s_t = (I_t, o_{t-L+1}, ..., o_{t-1}, w_t)`: on-hand inventory, the orders in the pipeline (lead time) and the week-of-year index that carries seasonality and time.

**Action** `a_t in {0, ..., A-1}`: order level. The order quantity is
`q_t = min(a_t * Delta, C - IP_t)`, so inventory position never exceeds the capacity.

**Transition dynamics**

```text
D_t      ~ Poisson(lambda_{w_t})            demand, drawn from the episode seed only (independent of actions)
sales_t  = min(I_t, D_t)                    lost sales, no backorders
lost_t   = D_t - sales_t
I'_t     = I_t - sales_t                    end-of-week stock
I_{t+1}  = I'_t + o_{t-L+1}                 the order placed L weeks ago is received
pipeline = (o_{t-L+2}, ..., o_{t-1}, q_t)   the new order enters the pipeline
w_{t+1}  = (w_t + 1) mod 52
```

**Reward**

```text
r_t = p * sales_t                           revenue
      - (c * q_t + K * 1[q_t > 0])          ordering cost
      - h * I'_t                            holding cost (end-of-week stock)
      - pi * lost_t                         stockout / lost-sales penalty
```

**Objective:** maximise the expected total reward over the 52-week horizon.

Prices, costs, lead time and capacity are **modelling assumptions** (they are not dataset fields). Their default values are the fields of `InventoryConfig` in `src/env.py` and are recorded in `reports/metrics/env_config.json`.

## Evaluation protocol

- Disjoint seed sets: **train** (tune baselines / train agents), **validation** (model selection), **test** (final held-out evaluation).
- Demand depends only on the seed, so every policy faces identical demand on the same seed.
- Metrics: mean and std of episode reward, fill rate, stockout rate, mean holding cost, mean on-hand inventory.

## Planned structure

```text
task-05-rl-inventory/
|-- data/            # raw + processed data (git-ignored)
|-- models/          # saved agents (git-ignored)
|-- reports/
|   |-- figures/     # charts
|   `-- metrics/     # JSON / CSV metrics
|-- src/             # config, data, environment, baselines, agents
|-- requirements.txt
`-- README.md
```

_Results and figures will be added on Day 3._