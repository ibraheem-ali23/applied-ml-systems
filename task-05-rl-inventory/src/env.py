"""Stochastic single-product inventory environment (NumPy only, Gymnasium-style API).

Weekly decision epochs, lost-sales demand, replenishment lead time, a warehouse
capacity cap and revenue / ordering / holding / stockout costs.

Event order inside one week ``t``
  1. The agent observes ``(on_hand, pipeline orders, week_of_year)``.
  2. It chooses an action ``a``; the order quantity is ``q = min(a * order_step, capacity - position)``
     (``position`` = on-hand + pipeline), so on-hand stock can never exceed the capacity.
  3. Demand ``D_t ~ Poisson(lambda[week_of_year])`` arrives: ``sales = min(on_hand, D_t)``,
     the rest is lost (no backorders).
  4. Costs are charged and the reward is computed.
  5. The order placed now is received at the start of week ``t + lead_time``;
     the order placed in week ``t - lead_time + 1`` is received at the start of week ``t + 1``.

Reward = revenue - ordering cost - holding cost - stockout penalty:
    r_t = price * sales - (unit_cost * q + fixed_order_cost * 1[q > 0])
          - holding_cost * on_hand_end - shortage_penalty * lost_sales

The whole demand path of an episode is drawn at ``reset(seed)`` and does not depend on
the actions, so different policies can be compared on identical demand (common random numbers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DemandProfile:
    """Mean weekly demand for each week of the year (the Poisson rate of that week)."""

    name: str
    weekly_mean: tuple[float, ...]
    source: str = "synthetic"

    @property
    def mean(self) -> float:
        return float(np.mean(self.weekly_mean))


@dataclass(frozen=True)
class InventoryConfig:
    """Environment parameters. Prices and costs are modelling assumptions, not dataset fields."""

    horizon: int = 52                  # weeks per episode
    season_length: int = 52            # weeks in the seasonal cycle
    start_week: int = 0                # week-of-year at which every episode starts
    lead_time: int = 2                 # weeks between ordering and receiving
    unit_price: float = 10.0           # revenue per unit sold
    unit_cost: float = 6.0             # purchase cost per unit ordered
    fixed_order_cost: float = 10.0     # cost charged whenever an order is placed
    holding_cost: float = 0.2          # per unit of end-of-week on-hand inventory
    shortage_penalty: float = 3.0      # goodwill penalty per unit of lost sales
    capacity_weeks: float = 6.0        # warehouse capacity = ceil(capacity_weeks * mean weekly demand)
    initial_inventory_weeks: float = 1.0  # starting stock = round(weeks * mean weekly demand)
    n_actions: int = 9                 # discrete order levels 0 .. n_actions - 1
    order_step_fraction: float = 0.5   # order step (pack size) = max(1, round(fraction * mean demand))


class InventoryEnv:
    """Single-product replenishment environment with ``reset(seed)`` / ``step(action)``."""

    def __init__(self, profile: DemandProfile, config: InventoryConfig | None = None) -> None:
        cfg = config or InventoryConfig()
        if len(profile.weekly_mean) != cfg.season_length:
            raise ValueError("The demand profile must contain one value per week of the season.")
        if cfg.lead_time < 1 or cfg.horizon < 1 or cfg.n_actions < 2:
            raise ValueError("lead_time and horizon must be >= 1 and n_actions >= 2.")
        if min(profile.weekly_mean) < 0:
            raise ValueError("Demand rates must be non-negative.")

        self.profile = profile
        self.cfg = cfg
        self.mean_demand = profile.mean
        self.order_step = max(1, int(round(cfg.order_step_fraction * self.mean_demand)))
        self.n_actions = cfg.n_actions
        self.max_order = (cfg.n_actions - 1) * self.order_step
        self.capacity = int(math.ceil(cfg.capacity_weeks * self.mean_demand))
        self.initial_inventory = min(self.capacity, int(round(cfg.initial_inventory_weeks * self.mean_demand)))
        self.horizon = cfg.horizon
        self.lead_time = cfg.lead_time
        self.observation_size = 1 + (cfg.lead_time - 1) + 1  # on-hand, pipeline, week of year

        self._rates = np.asarray(profile.weekly_mean, dtype=float)
        self._rng = np.random.default_rng()
        self._demand = np.zeros(self.horizon, dtype=np.int64)
        self._weeks = np.zeros(self.horizon, dtype=np.int64)
        self._t = 0
        self._on_hand = 0
        self._pipeline: list[int] = []
        self._active = False

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        """Start a new episode. With a ``seed`` the demand path is fully reproducible."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        start_week = int((options or {}).get("start_week", self.cfg.start_week))
        self._weeks = (start_week + np.arange(self.horizon)) % self.cfg.season_length
        self._demand = self._rng.poisson(self._rates[self._weeks]).astype(np.int64)
        self._t = 0
        self._on_hand = self.initial_inventory
        self._pipeline = [0] * (self.lead_time - 1)
        self._active = True
        return self._observation(), {"capacity": self.capacity, "order_step": self.order_step}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply an order action for the current week; returns (obs, reward, terminated, truncated, info)."""
        if not self._active:
            raise RuntimeError("Call reset() before step(), and again after the episode has ended.")
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(f"Action must be in [0, {self.n_actions - 1}], got {action}.")

        cfg = self.cfg
        requested = action * self.order_step
        position = self._on_hand + sum(self._pipeline)
        order = max(0, min(requested, self.capacity - position))

        demand = int(self._demand[self._t])
        sales = min(self._on_hand, demand)
        lost = demand - sales
        on_hand_end = self._on_hand - sales

        revenue = cfg.unit_price * sales
        purchase_cost = cfg.unit_cost * order
        fixed_order_cost = cfg.fixed_order_cost if order > 0 else 0.0
        ordering_cost = purchase_cost + fixed_order_cost
        holding_cost = cfg.holding_cost * on_hand_end
        shortage_cost = cfg.shortage_penalty * lost
        total_cost = ordering_cost + holding_cost + shortage_cost
        reward = revenue - ordering_cost - holding_cost - shortage_cost

        queue = self._pipeline + [order]
        received = queue[0]
        self._pipeline = queue[1:]
        self._on_hand = on_hand_end + received
        week = int(self._weeks[self._t])
        self._t += 1

        truncated = self._t >= self.horizon
        if truncated:
            self._active = False
        info = {
            "week": week,
            "demand": demand,
            "sales": sales,
            "lost_sales": lost,
            "order_requested": requested,
            "order_placed": order,
            "capacity_clipped": requested - order,
            "received": received,
            "on_hand_end": on_hand_end,
            "revenue": revenue,
            "purchase_cost": purchase_cost,
            "fixed_order_cost": fixed_order_cost,
            "ordering_cost": ordering_cost,
            "holding_cost": holding_cost,
            "shortage_cost": shortage_cost,
            "total_cost": total_cost,
        }
        return self._observation(), float(reward), False, truncated, info

    # ------------------------------------------------------------- helpers
    def _observation(self) -> np.ndarray:
        week = int(self._weeks[min(self._t, self.horizon - 1)])
        return np.array([self._on_hand, *self._pipeline, week], dtype=np.int64)

    @staticmethod
    def inventory_position(observation: np.ndarray) -> int:
        """On-hand stock plus all orders still in transit."""
        return int(observation[:-1].sum())

    def describe(self) -> dict:
        """Derived, product-specific settings (for audit files)."""
        return {
            "product": self.profile.name,
            "mean_weekly_demand": round(self.mean_demand, 4),
            "order_step": self.order_step,
            "max_order": self.max_order,
            "capacity": self.capacity,
            "initial_inventory": self.initial_inventory,
            "observation_layout": ["on_hand"] + [f"pipeline_{i + 1}" for i in range(self.lead_time - 1)] + ["week_of_year"],
        }
