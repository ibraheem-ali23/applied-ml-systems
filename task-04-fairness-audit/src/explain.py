"""Explainability for the primary model (gradient boosting, with protected attributes).

Global explanations
  * Permutation importance (drop in ROC-AUC on the official test set).
  * SHAP mean |value| on a test sample, summed back to the original features.
Local explanations
  * SHAP values for selected test cases: for each sex, the most confident false
    positive and false negative, plus one typical true positive / true negative.

Run (after train_advanced.py):
    python task-04-fairness-audit\\src\\explain.py
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

import config  # noqa: E402
from modeling import DEFAULT_THRESHOLD, model_name  # noqa: E402
from prepare import PreparedData, prepare_datasets  # noqa: E402
from utils import configure_logging, save_json  # noqa: E402

logger = logging.getLogger(__name__)

PRIMARY_FAMILY = "gbm"
PRIMARY_MODEL = model_name(PRIMARY_FAMILY, include_protected=True)
SHAP_SAMPLE_SIZE = 2000
PERMUTATION_REPEATS = 5
TOP_LOCAL_FEATURES = 8

PERMUTATION_CSV = config.METRICS_DIR / "permutation_importance.csv"
SHAP_GLOBAL_CSV = config.METRICS_DIR / "shap_global_importance.csv"
SHAP_ENCODED_CSV = config.METRICS_DIR / "shap_encoded_top_features.csv"
LOCAL_CASES_JSON = config.METRICS_DIR / "shap_local_cases.json"
SUMMARY_JSON = config.METRICS_DIR / "explainability_summary.json"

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


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_primary_pipeline():
    path = config.MODELS_DIR / f"{PRIMARY_MODEL}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run train_advanced.py first.")
    return joblib.load(path)


def original_feature_name(encoded_name: str, numeric: list[str], categorical: list[str]) -> str:
    """Map an encoded column (e.g. 'relationship_Husband') back to its source feature."""
    if encoded_name in numeric:
        return encoded_name
    for column in sorted(categorical, key=len, reverse=True):
        if encoded_name.startswith(f"{column}_"):
            return column
    raise ValueError(f"Cannot map encoded feature '{encoded_name}' to an original feature.")


def compute_shap_values(model, encoded: np.ndarray) -> tuple[np.ndarray, float]:
    """SHAP values (log-odds of income > 50K) and the explainer's base value."""
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(encoded)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    expected = np.ravel(explainer.expected_value)[-1]
    return values, float(expected)


def group_shap_by_feature(
    shap_values: np.ndarray,
    feature_names: list[str],
    numeric: list[str],
    categorical: list[str],
) -> pd.DataFrame:
    """Sum one-hot contributions per row so each original feature has one SHAP value."""
    mapping = [original_feature_name(name, numeric, categorical) for name in feature_names]
    frame = pd.DataFrame(shap_values, columns=feature_names)
    return frame.T.groupby(mapping).sum().T


def compute_permutation_importance(pipeline, data: PreparedData) -> pd.DataFrame:
    result = permutation_importance(
        pipeline,
        data.X_test,
        data.y_test,
        scoring="roc_auc",
        n_repeats=PERMUTATION_REPEATS,
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )
    table = pd.DataFrame(
        {
            "feature": list(data.X_test.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True).round(5)


def select_cases(y_true: np.ndarray, scores: np.ndarray, sex: pd.Series) -> list[tuple[str, int]]:
    """Pick (case_name, test_row) pairs; errors are the most confident ones."""
    y_pred = (scores >= DEFAULT_THRESHOLD).astype(int)
    cases: list[tuple[str, int]] = []

    for sex_value in ("Female", "Male"):
        in_group = (sex == sex_value).to_numpy()
        false_positives = np.where(in_group & (y_true == 0) & (y_pred == 1))[0]
        false_negatives = np.where(in_group & (y_true == 1) & (y_pred == 0))[0]
        if len(false_positives):
            row = int(false_positives[np.argmax(scores[false_positives])])
            cases.append((f"false_positive_{sex_value.lower()}", row))
        if len(false_negatives):
            row = int(false_negatives[np.argmin(scores[false_negatives])])
            cases.append((f"false_negative_{sex_value.lower()}", row))

    for name, mask in (
        ("typical_true_positive", (y_true == 1) & (y_pred == 1)),
        ("typical_true_negative", (y_true == 0) & (y_pred == 0)),
    ):
        rows = np.where(mask)[0]
        if len(rows):
            ordered = rows[np.argsort(scores[rows])]
            cases.append((name, int(ordered[len(ordered) // 2])))
    return cases


def describe_feature(name: str, encoded_value: float, raw_row: pd.Series, numeric: list[str]) -> str:
    if name in numeric:
        return f"{name} = {raw_row[name]:g}"
    return f"{name} = {'yes' if encoded_value > 0.5 else 'no'}"


def build_local_cases(
    cases: list[tuple[str, int]],
    data: PreparedData,
    encoded: np.ndarray,
    feature_names: list[str],
    scores: np.ndarray,
    model,
) -> list[dict]:
    rows = [row for _, row in cases]
    values, base_value = compute_shap_values(model, encoded[rows])

    records = []
    for position, (case_name, row) in enumerate(cases):
        contributions = values[position]
        order = np.argsort(-np.abs(contributions))[:TOP_LOCAL_FEATURES]
        raw_row = data.X_test.iloc[row]
        records.append(
            {
                "case": case_name,
                "test_row": row,
                "true_label": ">50K" if int(data.y_test.iloc[row]) == 1 else "<=50K",
                "predicted_probability": round(float(scores[row]), 4),
                "predicted_label": ">50K" if scores[row] >= DEFAULT_THRESHOLD else "<=50K",
                "sex": str(data.A_test["sex"].iloc[row]),
                "race": str(data.A_test["race"].iloc[row]),
                "base_value_log_odds": round(base_value, 4),
                "input_features": {column: raw_row[column] for column in data.X_test.columns},
                "top_contributions": [
                    {
                        "feature": feature_names[index],
                        "label": describe_feature(feature_names[index], encoded[row, index], raw_row, data.numeric_features),
                        "shap_value": round(float(contributions[index]), 4),
                    }
                    for index in order
                ],
            }
        )
    return records


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _save(fig: plt.Figure, filename: str) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path.name)
    return path


def _bar_colors(features: list[str]) -> list[str]:
    return ["crimson" if feature in config.PROTECTED_ATTRIBUTES else "steelblue" for feature in features]


def plot_permutation_importance(table: pd.DataFrame) -> Path:
    ordered = table.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(
        ordered["feature"],
        ordered["importance_mean"],
        xerr=ordered["importance_std"],
        color=_bar_colors(list(ordered["feature"])),
    )
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title("Permutation importance (test set) - protected attributes in red")
    return _save(fig, "permutation_importance.png")


def plot_shap_global(table: pd.DataFrame) -> Path:
    ordered = table.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(ordered["feature"], ordered["mean_abs_shap"], color=_bar_colors(list(ordered["feature"])))
    ax.set_xlabel("Mean |SHAP value| (log-odds of income > 50K)")
    ax.set_title("Global SHAP importance by original feature - protected attributes in red")
    return _save(fig, "shap_global_importance.png")


def plot_local_cases(records: list[dict]) -> Path:
    columns = 3
    rows = math.ceil(len(records) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(17, 4.6 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, record in zip(axes, records):
        contributions = record["top_contributions"][::-1]
        values = [item["shap_value"] for item in contributions]
        ax.barh(
            [item["label"] for item in contributions],
            values,
            color=["crimson" if value > 0 else "steelblue" for value in values],
        )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(
            f"{record['case']}\nP(>50K)={record['predicted_probability']:.2f} | true {record['true_label']} | "
            f"{record['sex']}, {record['race']}",
            fontsize=9,
        )
        ax.set_xlabel("SHAP value (red pushes toward >50K)")
        ax.tick_params(axis="y", labelsize=8)
    for ax in axes[len(records):]:
        ax.set_visible(False)
    return _save(fig, "shap_local_cases.png")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    configure_logging()
    pipeline = load_primary_pipeline()
    data = prepare_datasets(include_protected=True)
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    encoded = np.asarray(preprocessor.transform(data.X_test))
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    scores = pipeline.predict_proba(data.X_test)[:, 1]
    y_true = data.y_test.to_numpy()

    # Global: permutation importance
    permutation = compute_permutation_importance(pipeline, data)

    # Global: SHAP on a random sample of the test set
    rng = np.random.default_rng(config.RANDOM_STATE)
    sample_rows = rng.choice(len(encoded), size=min(SHAP_SAMPLE_SIZE, len(encoded)), replace=False)
    sample_values, _ = compute_shap_values(model, encoded[sample_rows])
    grouped = group_shap_by_feature(sample_values, feature_names, data.numeric_features, data.categorical_features)
    mean_abs = grouped.abs().mean().sort_values(ascending=False)
    shap_global = pd.DataFrame(
        {"feature": mean_abs.index, "mean_abs_shap": mean_abs.to_numpy(), "share": mean_abs.to_numpy() / mean_abs.sum()}
    ).round(5)
    encoded_mean_abs = pd.Series(np.abs(sample_values).mean(axis=0), index=feature_names).sort_values(ascending=False)
    shap_encoded = pd.DataFrame(
        {"encoded_feature": encoded_mean_abs.index[:15], "mean_abs_shap": encoded_mean_abs.to_numpy()[:15]}
    ).round(5)

    # Local: selected cases (false positives / negatives per sex + typical cases)
    cases = select_cases(y_true, scores, data.A_test["sex"])
    local_records = build_local_cases(cases, data, encoded, feature_names, scores, model)

    protected_share = {
        attribute: float(shap_global.loc[shap_global["feature"] == attribute, "share"].iloc[0])
        for attribute in config.PROTECTED_ATTRIBUTES
    }
    protected_share["total"] = float(sum(protected_share.values()))

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    permutation.to_csv(PERMUTATION_CSV, index=False)
    shap_global.to_csv(SHAP_GLOBAL_CSV, index=False)
    shap_encoded.to_csv(SHAP_ENCODED_CSV, index=False)
    save_json(local_records, LOCAL_CASES_JSON)
    save_json(
        {
            "model": PRIMARY_MODEL,
            "shap_sample_size": int(len(sample_rows)),
            "permutation_scoring": "roc_auc",
            "permutation_repeats": PERMUTATION_REPEATS,
            "top_permutation_features": permutation.head(5)[["feature", "importance_mean"]].to_dict("records"),
            "top_shap_features": shap_global.head(5)[["feature", "mean_abs_shap", "share"]].to_dict("records"),
            "protected_attribute_share_of_shap": protected_share,
            "top_encoded_shap_features": shap_encoded.head(8).to_dict("records"),
            "local_cases": [
                {
                    "case": record["case"],
                    "predicted_probability": record["predicted_probability"],
                    "true_label": record["true_label"],
                    "sex": record["sex"],
                    "race": record["race"],
                    "top_contributions": record["top_contributions"][:3],
                }
                for record in local_records
            ],
        },
        SUMMARY_JSON,
    )

    plot_permutation_importance(permutation)
    plot_shap_global(shap_global)
    plot_local_cases(local_records)

    print(f"\n=== Explainability for {PRIMARY_MODEL} ===")
    print("\nTop permutation importance (drop in ROC-AUC):")
    print(permutation.head(6).to_string(index=False))
    print("\nTop SHAP features (grouped by original feature):")
    print(shap_global.head(6).to_string(index=False))
    print(
        "\nShare of total mean |SHAP| from protected attributes: "
        f"sex={protected_share['sex']:.3f}, race={protected_share['race']:.3f}, total={protected_share['total']:.3f}"
    )
    print("\nSelected local cases:")
    for record in local_records:
        top = record["top_contributions"][0]
        print(
            f"  {record['case']:<26} P(>50K)={record['predicted_probability']:.2f} true={record['true_label']:<5} "
            f"{record['sex']}/{record['race']} | top: {top['label']} ({top['shap_value']:+.2f})"
        )
    print(f"\nSaved outputs to: {config.METRICS_DIR} and {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()