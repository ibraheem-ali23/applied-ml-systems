"""Sanity checks for the inventory environment; writes config + audit to reports/metrics/env_config.json.

Checks
  1. inventory_conservation  - stock and pipeline flows balance exactly
  2. bounds_and_reward_identity - capacity / order / sales bounds and an independent reward recomputation
  3. seed_determinism        - same seed + same actions -> identical episodes; different seeds differ
  4. common_random_numbers   - the demand path depends on the seed only, never on the actions
  5. lead_time               - an order is received exactly ``lead_time`` weeks later
  6. demand_statistics       - simulated demand matches the Poisson profile (mean and dispersion)

Run:
    python task-05-rl-inventory\\src\\verify_env.py
"""

from __future__ import annotations

import logging
import sys
from dataclasses import asdict

import numpy as np

import config
from data_loader import load_demand_profiles
from env import DemandProfile, InventoryConfig, InventoryEnv
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

ENV_CONFIG_PATH = config.METRICS_DIR / "env_config.json"
AUDIT_SEEDS = (11, 22, 33)
DEMAND_CHECK_EPISODES = 2000
MEAN_Z_LIMIT = 5.0
DISPERSION_TOLERANCE = 0.03


def rollout(env: InventoryEnv, seed: int, actions) -> tuple[list[dict], np.ndarray]:
    """Run one episode with a fixed action sequence; returns (step infos, final observation)."""
    obs, _ = env.reset(seed=seed)
    infos = []
    for step in range(env.horizon):
        obs, reward, terminated, truncated, info = env.step(actions[step])
        infos.append({**info, "reward": reward})
        if terminated or truncated:
            break
    return infos, obs


def random_actions(env: InventoryEnv, seed: int) -> np.ndarray:
    return np.random.default_rng(seed + 99).integers(0, env.n_actions, size=env.horizon)


def check_conservation(envs: list[InventoryEnv]) -> dict:
    worst_stock, worst_pipeline = 0, 0
    for env in envs:
        for seed in AUDIT_SEEDS:
            infos, final_obs = rollout(env, seed, random_actions(env, seed))
            received = sum(i["received"] for i in infos)
            sold = sum(i["sales"] for i in infos)
            placed = sum(i["order_placed"] for i in infos)
            final_on_hand = int(final_obs[0])
            final_pipeline = int(final_obs[1:-1].sum())
            worst_stock = max(worst_stock, abs(env.initial_inventory + received - sold - final_on_hand))
            worst_pipeline = max(worst_pipeline, abs(placed - received - final_pipeline))
    return {
        "passed": worst_stock == 0 and worst_pipeline == 0,
        "details": {
            "stock_balance": "initial + received - sold = final on-hand",
            "pipeline_balance": "placed - received = final pipeline",
            "max_abs_stock_error": int(worst_stock),
            "max_abs_pipeline_error": int(worst_pipeline),
        },
    }


def check_bounds(envs: list[InventoryEnv]) -> dict:
    violations, max_reward_error, max_cost_error, steps = 0, 0.0, 0.0, 0
    for env in envs:
        cfg = env.cfg
        for seed in AUDIT_SEEDS:
            obs, _ = env.reset(seed=seed)
            actions = random_actions(env, seed)
            for step in range(env.horizon):
                position_before = env.inventory_position(obs)
                obs, reward, _, truncated, info = env.step(actions[step])
                order = info["order_placed"]
                recomputed = (
                    cfg.unit_price * info["sales"]
                    - (cfg.unit_cost * order + (cfg.fixed_order_cost if order > 0 else 0.0))
                    - cfg.holding_cost * info["on_hand_end"]
                    - cfg.shortage_penalty * info["lost_sales"]
                )
                max_reward_error = max(max_reward_error, abs(recomputed - reward))
                components = info["purchase_cost"] + info["fixed_order_cost"] + info["holding_cost"] + info["shortage_cost"]
                max_cost_error = max(max_cost_error, abs(components - info["total_cost"]), abs(info["revenue"] - info["total_cost"] - reward))
                ok = (
                    0 <= obs[0] <= env.capacity
                    and env.inventory_position(obs) <= env.capacity
                    and 0 <= order <= env.max_order
                    and order <= info["order_requested"]
                    and 0 <= info["sales"] <= info["demand"]
                    and info["lost_sales"] == info["demand"] - info["sales"]
                    and position_before <= env.capacity
                    and (order == 0 or order % env.order_step == 0 or order == env.capacity - position_before)
                )
                violations += int(not ok)
                steps += 1
                if truncated:
                    break
    return {
        "passed": violations == 0 and max_reward_error < 1e-9 and max_cost_error < 1e-9,
        "details": {"steps_checked": steps, "violations": violations, "max_reward_error": max_reward_error, "max_cost_decomposition_error": max_cost_error},
    }


def check_determinism(envs: list[InventoryEnv]) -> dict:
    identical, differs = True, True
    for env in envs:
        actions = random_actions(env, 5)
        first, _ = rollout(env, 7, actions)
        second, _ = rollout(env, 7, actions)
        other, _ = rollout(env, 8, actions)
        identical &= first == second
        differs &= [i["demand"] for i in first] != [i["demand"] for i in other]
        fresh = InventoryEnv(env.profile, env.cfg)
        third, _ = rollout(fresh, 7, actions)
        identical &= first == third
    return {"passed": bool(identical and differs), "details": {"same_seed_identical": bool(identical), "different_seed_differs": bool(differs)}}


def check_common_random_numbers(envs: list[InventoryEnv]) -> dict:
    same = True
    for env in envs:
        zero = rollout(env, 3, np.zeros(env.horizon, dtype=int))[0]
        full = rollout(env, 3, np.full(env.horizon, env.n_actions - 1))[0]
        same &= [i["demand"] for i in zero] == [i["demand"] for i in full]
    return {"passed": bool(same), "details": {"demand_independent_of_actions": bool(same)}}


def check_lead_time(profile: DemandProfile) -> dict:
    results = {}
    for lead_time in (1, 2, 3):
        env = InventoryEnv(profile, InventoryConfig(lead_time=lead_time))
        actions = np.zeros(env.horizon, dtype=int)
        actions[0] = 3
        infos, _ = rollout(env, 1, actions)
        placed = infos[0]["order_placed"]
        received = [i["received"] for i in infos]
        expected = [0] * env.horizon
        expected[lead_time - 1] = placed
        results[f"lead_time_{lead_time}"] = received == expected and placed > 0
    return {"passed": all(results.values()), "details": results}


def check_demand_statistics(envs: list[InventoryEnv]) -> dict:
    details, passed = {}, True
    for env in envs:
        rates = np.asarray(env.profile.weekly_mean)
        demand = np.zeros((DEMAND_CHECK_EPISODES, env.horizon))
        zero_actions = np.zeros(env.horizon, dtype=int)
        for episode in range(DEMAND_CHECK_EPISODES):
            infos, _ = rollout(env, 50_000 + episode, zero_actions)
            demand[episode] = [i["demand"] for i in infos]
        weeks = (env.cfg.start_week + np.arange(env.horizon)) % env.cfg.season_length
        expected = rates[weeks]
        z_scores = (demand.mean(axis=0) - expected) / np.sqrt(expected / DEMAND_CHECK_EPISODES)
        dispersion = float(((demand - expected) ** 2).sum() / (expected.sum() * DEMAND_CHECK_EPISODES))
        ratio = float(demand.sum() / (expected.sum() * DEMAND_CHECK_EPISODES))
        ok = bool(np.abs(z_scores).max() <= MEAN_Z_LIMIT and abs(dispersion - 1) <= DISPERSION_TOLERANCE)
        passed &= ok
        details[env.profile.name] = {
            "simulated_to_profile_mean_ratio": round(ratio, 4),
            "dispersion_ratio": round(dispersion, 4),
            "max_abs_z_score": round(float(np.abs(z_scores).max()), 3),
            "passed": ok,
        }
    return {"passed": bool(passed), "details": details}


def seed_summary(seeds: tuple[int, ...]) -> dict:
    return {"first": seeds[0], "last": seeds[-1], "count": len(seeds)}


def main() -> int:
    configure_logging()
    profiles, selection = load_demand_profiles()
    envs = [InventoryEnv(profile) for profile in profiles]

    audit = {
        "inventory_conservation": check_conservation(envs),
        "bounds_and_reward_identity": check_bounds(envs),
        "seed_determinism": check_determinism(envs),
        "common_random_numbers": check_common_random_numbers(envs),
        "lead_time": check_lead_time(profiles[0]),
        "demand_statistics": check_demand_statistics(envs),
    }
    all_passed = all(item["passed"] for item in audit.values())
    seed_sets = [set(config.TRAIN_SEEDS), set(config.VALIDATION_SEEDS), set(config.TEST_SEEDS)]
    seeds_disjoint = not (seed_sets[0] & seed_sets[1] or seed_sets[0] & seed_sets[2] or seed_sets[1] & seed_sets[2])

    payload = {
        "environment": {
            "description": "Single-product weekly replenishment with lost sales, lead time and a capacity cap.",
            "api": "reset(seed) -> (obs, info); step(action) -> (obs, reward, terminated, truncated, info); time-limit truncation at the horizon",
            "observation": "[on_hand, pipeline orders (lead_time - 1 values, oldest first), week_of_year]",
            "action": "integer a in [0, n_actions - 1]; order quantity = min(a * order_step, capacity - inventory_position)",
            "demand": "Poisson(weekly_mean[week_of_year]); the whole episode demand path is drawn at reset and does not depend on actions",
            "reward": "unit_price*sales - (unit_cost*order + fixed_order_cost*1[order>0]) - holding_cost*on_hand_end - shortage_penalty*lost_sales",
            "parameters": asdict(InventoryConfig()),
            "parameter_note": "Prices, costs, lead time and capacity are modelling assumptions; they are not fields of the dataset.",
            "products": [{**env.describe(), "weekly_mean_profile": list(env.profile.weekly_mean)} for env in envs],
        },
        "demand_source": {"dataset": "UCI Sales Transactions Dataset Weekly", **selection},
        "seeds": {
            "train": seed_summary(config.TRAIN_SEEDS),
            "validation": seed_summary(config.VALIDATION_SEEDS),
            "test": seed_summary(config.TEST_SEEDS),
            "disjoint": seeds_disjoint,
        },
        "audit": audit,
        "all_checks_passed": bool(all_passed and seeds_disjoint),
    }
    save_json(payload, ENV_CONFIG_PATH)

    print("\n=== Environment audit ===")
    for name, item in audit.items():
        print(f"  {name}: {'PASS' if item['passed'] else 'FAIL'}")
    print(f"  seed sets disjoint: {seeds_disjoint}")
    print("\nDemand statistics per product (simulated vs Poisson profile):")
    for product, stats in audit["demand_statistics"]["details"].items():
        print(f"  {product}: {stats}")
    print("\nProduct settings:")
    for env in envs:
        print(f"  {env.describe()['product']}: mean={env.mean_demand:.2f}, order_step={env.order_step}, max_order={env.max_order}, capacity={env.capacity}, initial={env.initial_inventory}")
    print(f"\nall checks passed: {payload['all_checks_passed']}")
    print(f"Saved: {ENV_CONFIG_PATH}")
    return 0 if payload["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
