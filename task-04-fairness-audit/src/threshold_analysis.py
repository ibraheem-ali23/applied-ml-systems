"""Decision-threshold trade-off analysis (bonus).

For every model:
  * sweep thresholds on the TEST scores to show how overall and group-wise error
    rates move;
  * select the F1-optimal threshold on the VALIDATION scores only, then report
    the TEST effect of that choice versus the default 0.50.

Run (after train_baseline.py and train_advanced.py):
    python task-04-fairness-audit\\src\\threshold_analysis.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config
from modeling import DEFAULT_THRESHOLD, ModelResult, evaluate_scores, load_predictions
from utils import configure_logging, save_json

MODEL_NAMES = [
    "logreg_with_protected",
    "logreg_without_protected",
    "gbm_with_protected",
    "gbm_without_protected",
]
SWEEP_THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)
SELECTION_THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)

OVERALL_KEYS = ("accuracy", "precision", "recall", "f1", "fpr", "fnr", "selection_rate")
GAP_KEYS = ("recall_gap", "fpr_gap", "fnr_gap", "selection_rate_gap", "equalized_odds_difference")

SWEEP_OVERALL_PATH = config.METRICS_DIR / "threshold_sweep_overall.csv"
SWEEP_GROUPS_PATH = config.METRICS_DIR / "threshold_sweep_groups.csv"
SWEEP_GAPS_PATH = config.METRICS_DIR / "threshold_sweep_gaps.csv"
SUMMARY_PATH = config.METRICS_DIR / "threshold_summary.json"


def split_arrays(predictions: pd.DataFrame, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    subset = predictions[predictions["split"] == split].reset_index(drop=True)
    return (
        subset["y_true"].to_numpy(),
        subset["y_score"].to_numpy(),
        subset[config.PROTECTED_ATTRIBUTES],
    )


def select_threshold_on_validation(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Threshold with the best F1 on validation data (ties -> lowest threshold)."""
    best_threshold, best_f1 = DEFAULT_THRESHOLD, -1.0
    for threshold in SELECTION_THRESHOLDS:
        value = f1_score(y_true, (scores >= threshold).astype(int), zero_division=0)
        if value > best_f1:
            best_threshold, best_f1 = float(threshold), float(value)
    return best_threshold, round(best_f1, 4)


def summarize_operating_point(result: ModelResult) -> dict:
    gaps = {
        row["attribute"]: {key: float(row[key]) for key in GAP_KEYS}
        for row in result.disparity.to_dict("records")
    }
    return {
        "threshold": result.overall["threshold"],
        "overall": {key: result.overall[key] for key in OVERALL_KEYS},
        "gaps": gaps,
    }


def compute_tradeoff(default: dict, selected: dict) -> dict:
    """Selected minus default, for overall metrics and group gaps."""
    return {
        "delta_overall": {
            key: round(selected["overall"][key] - default["overall"][key], 4) for key in OVERALL_KEYS
        },
        "delta_gaps": {
            attribute: {
                key: round(selected["gaps"][attribute][key] - default["gaps"][attribute][key], 4)
                for key in GAP_KEYS
            }
            for attribute in default["gaps"]
        },
    }


def sweep_model(
    name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    sensitive: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    overall_rows, group_frames, gap_frames = [], [], []
    for threshold in SWEEP_THRESHOLDS:
        result = evaluate_scores(name, y_true, scores, sensitive, float(threshold))
        overall_rows.append(result.overall)

        groups = result.groups.copy()
        groups.insert(1, "threshold", float(threshold))
        group_frames.append(groups)

        gaps = result.disparity.copy()
        gaps.insert(1, "threshold", float(threshold))
        gap_frames.append(gaps)

    return (
        pd.DataFrame(overall_rows),
        pd.concat(group_frames, ignore_index=True),
        pd.concat(gap_frames, ignore_index=True),
    )


def main() -> None:
    configure_logging()
    overall_tables, group_tables, gap_tables = [], [], []
    summary: dict = {}

    for name in MODEL_NAMES:
        predictions = load_predictions(name)
        y_val, val_scores, _ = split_arrays(predictions, "validation")
        y_test, test_scores, a_test = split_arrays(predictions, "test")

        overall_table, group_table, gap_table = sweep_model(name, y_test, test_scores, a_test)
        overall_tables.append(overall_table)
        group_tables.append(group_table)
        gap_tables.append(gap_table)

        selected_threshold, validation_f1 = select_threshold_on_validation(y_val, val_scores)
        default_point = summarize_operating_point(
            evaluate_scores(name, y_test, test_scores, a_test, DEFAULT_THRESHOLD)
        )
        selected_point = summarize_operating_point(
            evaluate_scores(name, y_test, test_scores, a_test, selected_threshold)
        )
        summary[name] = {
            "validation_best_f1": validation_f1,
            "default": default_point,
            "validation_f1_optimal": selected_point,
            "tradeoff_selected_minus_default": compute_tradeoff(default_point, selected_point),
        }

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(overall_tables, ignore_index=True).to_csv(SWEEP_OVERALL_PATH, index=False)
    pd.concat(group_tables, ignore_index=True).to_csv(SWEEP_GROUPS_PATH, index=False)
    pd.concat(gap_tables, ignore_index=True).to_csv(SWEEP_GAPS_PATH, index=False)
    save_json(summary, SUMMARY_PATH)

    print("\n=== Default (0.50) vs validation-F1-optimal threshold, evaluated on TEST ===")
    for name, info in summary.items():
        print(f"\n[{name}] validation best F1 = {info['validation_best_f1']}")
        for label in ("default", "validation_f1_optimal"):
            point = info[label]
            overall, sex, race = point["overall"], point["gaps"]["sex"], point["gaps"]["race"]
            print(
                f"  {label:<22} t={point['threshold']:.2f} | acc={overall['accuracy']:.4f} "
                f"recall={overall['recall']:.4f} fpr={overall['fpr']:.4f} f1={overall['f1']:.4f} | "
                f"sex fpr_gap={sex['fpr_gap']:.4f} fnr_gap={sex['fnr_gap']:.4f} | "
                f"race fpr_gap={race['fpr_gap']:.4f}"
            )
    print(f"\nSaved threshold analysis to: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()