"""Post-hoc error analysis on the test split (no model or threshold is changed here).

Analyses
  1. Uncertainty: day-block bootstrap confidence intervals of test metrics for every model.
  2. Ransomware families: recall per family label, and seen-in-train vs unseen families
     (concept drift: new campaigns appear after the training window).
  3. Recurring addresses: the test partition holds only addresses never observed before the test
     window. The rows of already-known addresses that prepare.py removed from that window are
     scored separately, to show what a date-only split would have reported.
  4. Alert budgets: precision / recall when analysts review only the top-K scored rows over the
     whole test period, and the top-B rows per calendar day.
  5. Temporal drift: monthly base rate and metrics over the validation and test periods.

All thresholds come from ``reports/metrics/thresholds.json`` (chosen on validation).

Outputs (reports/metrics/)
  bootstrap_ci.csv, error_by_family.csv, seen_unseen_family.csv, recurring_address_check.csv,
  alert_budget_topk.csv, alert_budget_daily.csv, monthly_metrics.csv, error_analysis_summary.json

Run from the repo root (after train_models.py):
    python task-03-ransomware-detection\\src\\error_analysis.py
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from metrics import ranking_metrics, recall_at_fpr, threshold_metrics, top_k_metrics
from train_baseline import xy
from train_models import load_model, predict
from utils import (address_disjointness, configure_logging, load_json, load_scores, load_split,
                   save_csv, save_json, timed)

logger = logging.getLogger(__name__)

PRIMARY_FPR = min(config.FPR_TARGETS)
PRIMARY_FPR_KEY = f"fpr_{PRIMARY_FPR * 100:g}pct_fpr".replace(".", "p")


def safe_ranking(y: np.ndarray, s: np.ndarray) -> dict:
    """Ranking metrics, or NaNs when a subset contains a single class."""
    if 0 < y.sum() < len(y):
        return ranking_metrics(y, s)
    keys = ["pr_auc", "roc_auc"] + [f"recall_at_{t * 100:g}pct_fpr" for t in config.FPR_TARGETS]
    return {k: np.nan for k in keys}


# --------------------------------------------------------------------------- #
# 1. Bootstrap
# --------------------------------------------------------------------------- #
def bootstrap_ci(test: pd.DataFrame, scores: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Resample whole days with replacement; report 2.5 / 50 / 97.5 percentiles."""
    y = test[config.TARGET].to_numpy()
    day_codes = pd.factorize(test["date"])[0]
    order = np.argsort(day_codes, kind="stable")
    bounds = np.searchsorted(day_codes[order], np.arange(day_codes.max() + 2))
    day_rows = [order[bounds[d]:bounds[d + 1]] for d in range(day_codes.max() + 1)]
    draws = [rng.integers(0, len(day_rows), len(day_rows)) for _ in range(config.BOOTSTRAP_REPS)]
    samples = [np.concatenate([day_rows[d] for d in draw]) for draw in draws]

    rows = []
    for model in scores.columns:
        s = scores[model].to_numpy()
        values = {"pr_auc": [], "roc_auc": [], "recall_at_primary_fpr": []}
        for idx in samples:
            yb, sb = y[idx], s[idx]
            if not 0 < yb.sum() < len(yb):
                continue
            values["pr_auc"].append(average_precision_score(yb, sb))
            values["roc_auc"].append(roc_auc_score(yb, sb))
            values["recall_at_primary_fpr"].append(recall_at_fpr(yb, sb, PRIMARY_FPR))
        for metric, vals in values.items():
            lo, mid, hi = np.percentile(vals, [2.5, 50, 97.5])
            rows.append({"model": model, "metric": metric, "ci_low": lo, "median": mid, "ci_high": hi,
                         "n_reps": len(vals)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. Families
# --------------------------------------------------------------------------- #
def family_analysis(test: pd.DataFrame, s: np.ndarray, thr: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = test[config.TARGET].to_numpy()
    pos = y == 1
    neg_scores = s[~pos]
    flagged_f1 = s >= thr["max_f1"]
    flagged_fpr = s >= thr[PRIMARY_FPR_KEY]

    per_family = []
    labels = test.loc[pos, "label"].astype(str)
    for label in labels.unique():
        mask = pos & (test["label"].astype(str) == label).to_numpy()
        per_family.append({
            "label": label,
            "family_source": str(test.loc[mask, "family_source"].iloc[0]),
            "family": str(test.loc[mask, "family"].iloc[0]),
            "seen_in_train": bool(test.loc[mask, "family_seen_in_train"].iloc[0]),
            "n_rows": int(mask.sum()),
            "recall_max_f1": float(flagged_f1[mask].mean()),
            f"recall_{PRIMARY_FPR_KEY}": float(flagged_fpr[mask].mean()),
            "median_score": float(np.median(s[mask])),
            "share_scored_above_median_white": float((s[mask] > np.median(neg_scores)).mean()),
        })
    per_family = pd.DataFrame(per_family).sort_values("n_rows", ascending=False, ignore_index=True)

    groups = []
    seen = test["family_seen_in_train"].to_numpy() == 1
    for name, group_pos in (("seen_family", pos & seen), ("unseen_family", pos & ~seen)):
        subset = group_pos | ~pos                      # this group's positives vs all negatives
        row = {"group": name, "n_ransomware": int(group_pos.sum()), "n_labels": int(
            test.loc[group_pos, "label"].nunique())}
        if group_pos.sum():
            row.update(safe_ranking(y[subset], s[subset]))
            row["recall_max_f1"] = float(flagged_f1[group_pos].mean())
            row[f"recall_{PRIMARY_FPR_KEY}"] = float(flagged_fpr[group_pos].mean())
        groups.append(row)
    return per_family, pd.DataFrame(groups)


# --------------------------------------------------------------------------- #
# 3. Recurring addresses
# --------------------------------------------------------------------------- #
def recurring_address_check(test: pd.DataFrame, s: np.ndarray, excluded: pd.DataFrame, model: str,
                            thr: dict) -> pd.DataFrame:
    """Test partition vs the excluded test-window rows of addresses known from train or validation."""
    y = test[config.TARGET].to_numpy()
    x_known, y_known = xy(excluded)
    s_known = predict(load_model(model), x_known)
    groups = (("test_partition", y, s), ("excluded_known_addresses", y_known, s_known),
              ("date_only_window", np.concatenate([y, y_known]), np.concatenate([s, s_known])))
    rows = []
    for name, ys, ss in groups:
        row = {"group": name, "n_rows": len(ys), "n_ransomware": int(ys.sum()),
               "base_rate": float(ys.mean()) if len(ys) else np.nan}
        row.update(safe_ranking(ys, ss))
        op = threshold_metrics(ys, ss, thr["max_f1"])
        row.update({"precision_max_f1": op["precision"], "recall_max_f1": op["recall"],
                    "f1_max_f1": op["f1"], "fpr_max_f1": op["fpr"]})
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Alert budgets
# --------------------------------------------------------------------------- #
def alert_budgets(test: pd.DataFrame, scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = test[config.TARGET].to_numpy()
    n_pos = int(y.sum())
    topk, daily = [], []
    days = pd.factorize(test["date"])[0]
    n_days = int(days.max() + 1)
    for model in scores.columns:
        s = scores[model].to_numpy()
        for k in config.TOP_K_ALERTS:
            topk.append({"model": model, **top_k_metrics(y, s, k)})
        tie_breaker = np.random.default_rng(config.RANDOM_SEED).random(len(y))
        frame = pd.DataFrame({"day": days, "y": y, "s": s, "tb": tie_breaker})
        # rank within day: descending score, ties broken randomly (never by row order)
        frame = frame.sort_values(["day", "s", "tb"], ascending=[True, False, True])
        frame["rank"] = frame.groupby("day").cumcount() + 1
        for budget in config.DAILY_ALERT_BUDGETS:
            picked = frame["rank"] <= budget
            hits = int(frame.loc[picked, "y"].sum())
            n_alerts = int(picked.sum())
            daily.append({"model": model, "daily_budget": budget, "n_days": n_days,
                          "n_alerts": n_alerts, "hits": hits,
                          "precision": hits / max(n_alerts, 1), "recall": hits / max(n_pos, 1),
                          "share_of_rows_reviewed": n_alerts / len(y)})
    return pd.DataFrame(topk), pd.DataFrame(daily)


# --------------------------------------------------------------------------- #
# 5. Monthly drift
# --------------------------------------------------------------------------- #
def monthly_metrics(parts: dict[str, pd.DataFrame], scores: dict[str, pd.DataFrame],
                    models: list[str], thresholds: dict) -> pd.DataFrame:
    rows = []
    for split, frame in parts.items():
        month = frame["date"].dt.to_period("M").astype(str).to_numpy()
        y = frame[config.TARGET].to_numpy()
        for m in pd.unique(month):
            mask = month == m
            ym = y[mask]
            for model in models:
                sm = scores[split][model].to_numpy()[mask]
                row = {"split": split, "month": m, "model": model, "n_rows": int(mask.sum()),
                       "n_ransomware": int(ym.sum()), "base_rate": float(ym.mean())}
                row.update(safe_ranking(ym, sm))
                row["recall_max_f1"] = (float((sm[ym == 1] >= thresholds[model]["max_f1"]).mean())
                                        if ym.sum() else np.nan)
                row["alert_rate_max_f1"] = float((sm >= thresholds[model]["max_f1"]).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    configure_logging()
    selection = load_json(config.METRICS_DIR / "model_selection.json")
    thresholds = load_json(config.METRICS_DIR / "thresholds.json")
    selected = selection["selected_model"]
    with timed("Loading data"):
        cols = ["address_id", "date", "label", "family_source", "family", config.TARGET,
                "family_seen_in_train"]
        val = load_split(config.VAL_PATH)[cols]
        test = load_split(config.TEST_PATH)[cols]
        if not all(address_disjointness({"val": val, "test": test}).values()):
            raise AssertionError("Validation and test share Bitcoin addresses; re-run prepare.py.")
        excluded = load_split(config.EXCLUDED_PATH)
        excluded = excluded[excluded["window"] == "test"]
        scores = {"val": load_scores("val", config.SCORES_PATHS),
                  "test": load_scores("test", config.SCORES_PATHS)}
    s_sel = scores["test"][selected].to_numpy()
    thr_sel = thresholds[selected]
    rng = np.random.default_rng(config.RANDOM_SEED)

    with timed("Day-block bootstrap"):
        ci = bootstrap_ci(test, scores["test"], rng)
    per_family, family_groups = family_analysis(test, s_sel, thr_sel)
    recurring = recurring_address_check(test, s_sel, excluded, selected, thr_sel)
    topk, daily = alert_budgets(test, scores["test"])
    trained = [m for m in scores["test"].columns if m != "dummy_prior"]
    monthly = monthly_metrics({"val": val, "test": test}, scores, trained, thresholds)

    test_months = monthly[(monthly["split"] == "test") & (monthly["model"] == selected)]
    val_months = monthly[(monthly["split"] == "val") & (monthly["model"] == selected)]
    fam = family_groups.set_index("group")
    known = recurring.set_index("group")
    summary = {
        "selected_model": selected,
        "primary_fpr_target": PRIMARY_FPR,
        "bootstrap_reps": config.BOOTSTRAP_REPS,
        "selected_test_pr_auc_ci": ci[(ci["model"] == selected) & (ci["metric"] == "pr_auc")]
            [["ci_low", "median", "ci_high"]].iloc[0].to_dict(),
        "n_test_families": int(len(per_family)),
        "n_unseen_test_families": int((~per_family["seen_in_train"]).sum()),
        "unseen_family_share_of_test_ransomware": float(
            fam.loc["unseen_family", "n_ransomware"] / max(fam["n_ransomware"].sum(), 1)),
        "family_groups": family_groups.to_dict(orient="records"),
        "recurring_address_check": recurring.to_dict(orient="records"),
        "share_of_test_window_excluded": float(
            known.loc["excluded_known_addresses", "n_rows"] / known.loc["date_only_window", "n_rows"]),
        "monthly_test_pr_auc_range": [float(test_months["pr_auc"].min()), float(test_months["pr_auc"].max())],
        "monthly_val_pr_auc_range": [float(val_months["pr_auc"].min()), float(val_months["pr_auc"].max())],
        "monthly_test_base_rate_range": [float(test_months["base_rate"].min()),
                                         float(test_months["base_rate"].max())],
        "topk_selected": topk[topk["model"] == selected].to_dict(orient="records"),
        "daily_budget_selected": daily[daily["model"] == selected].to_dict(orient="records"),
    }

    out = config.METRICS_DIR
    save_csv(ci, out / "bootstrap_ci.csv")
    save_csv(per_family, out / "error_by_family.csv")
    save_csv(family_groups, out / "seen_unseen_family.csv")
    save_csv(recurring, out / "recurring_address_check.csv")
    save_csv(topk, out / "alert_budget_topk.csv")
    save_csv(daily, out / "alert_budget_daily.csv")
    save_csv(monthly, out / "monthly_metrics.csv")
    save_json(summary, out / "error_analysis_summary.json")

    fmt = "{:.4f}".format
    print(f"\n=== Error analysis on test ({selected}) ===")
    print(ci[ci["model"] == selected].to_string(index=False, float_format=fmt))
    print("\nSeen vs unseen families:\n" + family_groups.to_string(index=False, float_format=fmt))
    print("\nTest partition vs excluded known addresses:\n" + recurring.to_string(index=False, float_format=fmt))
    print("\nTop-K alert budget:\n" + topk[topk["model"] == selected].to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
