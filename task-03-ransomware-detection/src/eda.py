"""Train-only exploratory data analysis.

Only ``data/processed/train.pkl`` is read: validation and test data are never inspected, so
no modelling decision can be informed by held-out periods.

Outputs (reports/metrics/)
  eda_feature_stats_by_class.csv   quantiles / mean per raw feature and class
  eda_skewness.csv                 skewness before and after log1p
  eda_univariate_auc.csv           single-feature ROC-AUC / PR-AUC on train (separability)
  eda_feature_correlation.csv      Pearson correlation of model features
  eda_train_family_counts.csv      ransomware label counts in train
  eda_train_monthly.csv            monthly volume and positive rate in train
  eda_summary.json                 headline findings

Run from the repo root:
    python task-03-ransomware-detection\\src\\eda.py
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from utils import configure_logging, require_file, save_csv, save_json, timed

logger = logging.getLogger(__name__)

QUANTILES = (0.01, 0.25, 0.5, 0.75, 0.99)


def stats_by_class(train: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics of each raw graph feature, split by class."""
    rows = []
    for col in config.RAW_NUMERIC_FEATURES:
        for cls, group in train.groupby(config.TARGET)[col]:
            values = group.astype(np.float64)
            row = {"feature": col, "class": "ransomware" if cls == 1 else "white",
                   "n": len(values), "mean": values.mean(), "std": values.std(),
                   "min": values.min(), "max": values.max(), "share_zero": float((values == 0).mean())}
            row.update({f"q{int(q * 100):02d}": values.quantile(q) for q in QUANTILES})
            rows.append(row)
    return pd.DataFrame(rows)


def skewness(train: pd.DataFrame) -> pd.DataFrame:
    """Skewness of raw features vs their log1p transforms."""
    return pd.DataFrame([
        {"feature": col,
         "skew_raw": float(train[col].astype(np.float64).skew()),
         "skew_log1p": float(train[f"log_{col}"].astype(np.float64).skew())}
        for col in config.RAW_NUMERIC_FEATURES
    ])


def univariate_separability(train: pd.DataFrame) -> pd.DataFrame:
    """Single-feature ROC-AUC (direction-agnostic) and PR-AUC on train."""
    y = train[config.TARGET].to_numpy()
    rows = []
    for col in config.MODEL_FEATURES:
        x = train[col].to_numpy(np.float64)
        auc = roc_auc_score(y, x)
        direction = 1.0 if auc >= 0.5 else -1.0
        rows.append({"feature": col,
                     "roc_auc": max(auc, 1 - auc),
                     "pr_auc": average_precision_score(y, direction * x),
                     "higher_means_ransomware": bool(direction > 0)})
    out = pd.DataFrame(rows).sort_values("roc_auc", ascending=False, ignore_index=True)
    out["base_rate"] = float(y.mean())
    return out


def monthly_profile(train: pd.DataFrame) -> pd.DataFrame:
    """Monthly volume, positives and positive rate inside the training window."""
    month = train["date"].dt.to_period("M").astype(str)
    monthly = train.groupby(month).agg(n_rows=(config.TARGET, "size"), n_ransomware=(config.TARGET, "sum"))
    monthly["positive_rate"] = monthly["n_ransomware"] / monthly["n_rows"]
    return monthly.rename_axis("month").reset_index()


def main() -> None:
    configure_logging()
    require_file(config.TRAIN_PATH, "Run first: python task-03-ransomware-detection\\src\\prepare.py")
    with timed("Loading train split"):
        train = pd.read_pickle(config.TRAIN_PATH)
    logger.info("EDA on train only: %d rows", len(train))

    stats = stats_by_class(train)
    skew = skewness(train)
    with timed("Univariate separability"):
        separability = univariate_separability(train)
    correlation = train[config.MODEL_FEATURES].astype(np.float64).corr()
    families = (train.loc[train[config.TARGET] == 1, "label"].astype(str)
                .value_counts().rename_axis("label").reset_index(name="n_rows"))
    families["share"] = families["n_rows"] / families["n_rows"].sum()
    monthly = monthly_profile(train)

    upper = correlation.where(np.triu(np.ones(correlation.shape, dtype=bool), k=1)).stack()
    high_corr = upper[upper.abs() >= 0.9].sort_values(key=np.abs, ascending=False)
    medians = stats.pivot(index="feature", columns="class", values="q50")

    summary = {
        "data_used": "train split only",
        "n_rows": len(train),
        "n_ransomware": int(train[config.TARGET].sum()),
        "positive_rate": float(train[config.TARGET].mean()),
        "date_range": [train["date"].min(), train["date"].max()],
        "top_univariate_features": separability.head(5)[["feature", "roc_auc", "pr_auc"]]
            .to_dict(orient="records"),
        "weakest_univariate_features": separability.tail(3)[["feature", "roc_auc"]]
            .to_dict(orient="records"),
        "median_raw_by_class": medians.to_dict(orient="index"),
        "max_abs_skew_raw": float(skew["skew_raw"].abs().max()),
        "max_abs_skew_log1p": float(skew["skew_log1p"].abs().max()),
        "highly_correlated_pairs_abs_ge_0_9": [
            {"pair": [a, b], "corr": float(v)} for (a, b), v in high_corr.items()],
        "monthly_positive_rate_range": [float(monthly["positive_rate"].min()),
                                        float(monthly["positive_rate"].max())],
        "n_train_ransomware_labels": len(families),
    }

    out = config.METRICS_DIR
    save_csv(stats, out / "eda_feature_stats_by_class.csv")
    save_csv(skew, out / "eda_skewness.csv")
    save_csv(separability, out / "eda_univariate_auc.csv")
    save_csv(correlation.round(4), out / "eda_feature_correlation.csv", index=True)
    save_csv(families, out / "eda_train_family_counts.csv")
    save_csv(monthly, out / "eda_train_monthly.csv")
    save_json(summary, out / "eda_summary.json")

    print("\n=== Train-only EDA ===")
    print(f"Train rows: {len(train):,} | positive rate: {summary['positive_rate']:.4%}")
    print(f"Max |skew| raw: {summary['max_abs_skew_raw']:.1f} -> after log1p: {summary['max_abs_skew_log1p']:.1f}")
    print("Top single-feature separability (train):")
    print(separability.head(5).to_string(index=False, float_format="{:.4f}".format))
    print(f"Highly correlated feature pairs (|r|>=0.9): {len(high_corr)}")


if __name__ == "__main__":
    main()
