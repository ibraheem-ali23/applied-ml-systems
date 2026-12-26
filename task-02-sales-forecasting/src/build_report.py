"""Build the forecasting report and the task README from the saved metric files.

Every number in the generated Markdown is read from reports/metrics/ (JSON / CSV);
nothing is typed by hand. Re-running this script rebuilds both files completely:
  * reports/forecast_report.md   every table
  * README.md                    a shorter version with the main tables and all figures

Run (after error_analysis.py and visualize.py):
    python task-02-sales-forecasting\\src\\build_report.py
"""

from __future__ import annotations

import json
import logging

import pandas as pd

import config
from utils import configure_logging

logger = logging.getLogger(__name__)

README_PATH = config.TASK_DIR / "README.md"
REPORT_PATH = config.TASK_DIR / "reports" / "forecast_report.md"
README_FIGURES = "reports/figures"

FIGURES = [
    ("actual_vs_predicted_test.png", "Actual vs forecast on the test weeks"),
    ("model_comparison.png", "WAPE by model on validation and test weeks"),
    ("residual_diagnostics.png", "Residual diagnostics of the best ML model"),
    ("holiday_performance.png", "Holiday vs non-holiday error"),
    ("feature_importance.png", "Permutation importance of the best ML model"),
]
SEGMENT_TITLES = {
    "store_type": "Store type",
    "size_group": "Store size group (terciles of store size)",
    "week_type": "Holiday vs non-holiday weeks",
    "holiday_name": "Holiday week by name",
    "month": "Calendar month",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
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


def money(value: float) -> str:
    return f"{float(value):,.0f}"


def pct(value: float, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def signed(value: float, digits: int = 2) -> str:
    return f"{float(value):+.{digits}f}"


# --------------------------------------------------------------------------- #
# Sections (all numbers come from the metric files)
# --------------------------------------------------------------------------- #
def section_headline(ml_summary: dict, error_summary: dict, comparison: pd.DataFrame) -> str:
    ml, baseline = ml_summary["best_ml"], ml_summary["best_baseline"]
    improvement = ml_summary["test_wape_improvement_vs_best_baseline_pct"]
    verdict = "improves on" if improvement > 0 else "does not improve on"
    win_rate = error_summary["overall"]["ml_win_rate_pct"]
    return (
        "Models are selected on the **validation** weeks only and evaluated once on the held-out **test** weeks. "
        f"The best ML model, `{ml['model']}` (validation WAPE {pct(ml['validation_wape'])}%), {verdict} the best baseline, "
        f"`{baseline['model']}` (validation WAPE {pct(baseline['validation_wape'])}%): on the test weeks the WAPE is "
        f"**{pct(ml['test_wape'])}%** vs **{pct(baseline['test_wape'])}%** "
        f"({signed(improvement)}% relative change in WAPE; positive means the ML model is better). "
        f"The ML forecast is closer to the actual value than the baseline in {pct(win_rate, 1)}% of test store-weeks."
        + strongest_test_baseline_note(ml, baseline, comparison)
    )


def strongest_test_baseline_note(ml: dict, baseline: dict, comparison: pd.DataFrame) -> str:
    """The baseline chosen on validation is not always the strongest one on test; say so when that happens."""
    baselines = comparison[(comparison["split"] == "test") & (comparison["family"] == "baseline")].sort_values("wape")
    strongest = baselines.iloc[0]
    if strongest["model"] == baseline["model"]:
        return ""
    improvement = 100.0 * (strongest["wape"] - ml["test_wape"]) / strongest["wape"]
    rank = list(baselines["model"]).index(baseline["model"]) + 1
    position = f"is the weakest of the {len(baselines)}" if rank == len(baselines) else f"ranks {rank} of the {len(baselines)}"
    return (
        f"\n\n**Reading the comparison fairly:** the baseline that won on validation {position} baselines on the test weeks. "
        f"The strongest baseline there is `{strongest['model']}` (WAPE {pct(strongest['wape'])}%), and the improvement over it is "
        f"**{signed(improvement)}%**. Both numbers are given because the first one alone would overstate the gain."
    )


def section_data(cleaning: dict, split_summary: dict) -> str:
    split_rows = []
    for name in config.SPLIT_NAMES:
        info = split_summary["split"][name]
        split_rows.append(
            [name, info["start"], info["end"], info["weeks"], info["rows"], split_summary["complete_feature_rows"][name]]
        )
    split_table = md_table(["Split", "First week", "Last week", "Weeks", "Store-weeks", "Rows with all features"], split_rows)
    markdown_start = cleaning["missing_values"]["markdown_data_starts"]
    checks = cleaning["critical_checks"]
    return (
        f"- **Data:** {cleaning['rows']:,} store-weeks, {cleaning['stores']} stores, {cleaning['weeks']} weeks "
        f"({cleaning['date_min']} to {cleaning['date_max']}, weeks end on a {cleaning['week_ending_weekday']}).\n"
        f"- **Forecasting task:** {split_summary['forecasting_task']}; level = {cleaning['forecasting_level']}.\n"
        f"- **Features:** {split_summary['n_features']} causal features (calendar, holiday flags, store attributes, target lags, "
        "rolling statistics, one-week-lagged exogenous variables).\n"
        f"- **Temporal sanity checks:** {sum(checks.values())} of {len(checks)} critical checks passed "
        "(no duplicate store-weeks, all weeks on the same weekday, no gaps, same date range for every store, no missing values).\n"
        f"- **Markdowns:** promotional markdown data only exists from {markdown_start}; missing values are set to 0 and a "
        "`markdown_data_available` flag is added.\n\n"
        f"**Chronological split** (by calendar weeks: {config.TRAIN_FRACTION:.0%} train, {config.VALIDATION_FRACTION:.0%} "
        f"validation, the rest test; rows are never shuffled)\n\n{split_table}"
    )


def section_leakage(split_summary: dict) -> str:
    audit = split_summary["causality_audit"]
    return (
        "- Train, validation and test are separated by calendar weeks; every training week is earlier than every validation week, "
        "which is earlier than every test week (asserted in code).\n"
        "- Lags and rolling statistics are computed on the series shifted by at least one week, so week *t* never sees its own sales.\n"
        "- Temperature, fuel price, CPI, unemployment and total markdown enter only as last week's value; calendar and holiday "
        "flags are known in advance; store type and size are static.\n"
        "- Missing exogenous values are forward-filled within each store (never back-filled); markdown gaps become 0 plus an availability flag.\n"
        "- Imputers, scalers and encoders are fitted on training rows only; warm-up rows without a full history are dropped from training.\n"
        "- Target and level features are divided by the previous-13-week mean (past data only) so that models are scale-free across stores.\n"
        "- Hyper-parameters and the best baseline / best ML model are chosen on the validation weeks; the test weeks are evaluated once, "
        "and models are not refitted on validation data.\n"
        f"- **Automated causality audit:** perturbing the sales and exogenous values of week {audit['perturbation_pivot_week']} left every "
        f"row up to that week unchanged ({audit['rows_up_to_pivot_unchanged_by_perturbation']}) while later rows reacted "
        f"({audit['rows_after_pivot_react_to_perturbation']}); {audit['manual_recompute_rows_checked']} rows recomputed by hand gave "
        f"{audit['manual_recompute_mismatches']} mismatches."
    )


def comparison_table(comparison: pd.DataFrame, split: str, ml_summary: dict) -> str:
    selected = {ml_summary["best_baseline"]["model"]: "best baseline", ml_summary["best_ml"]["model"]: "best ML"}
    subset = comparison[comparison["split"] == split].sort_values("wape")
    rows = [
        [
            f"`{row.model}`",
            row.family,
            money(row.mae),
            money(row.rmse),
            pct(row.wape),
            pct(row.smape),
            signed(row.bias_pct),
            selected.get(row.model, ""),
        ]
        for row in subset.itertuples()
    ]
    return md_table(["Model", "Family", "MAE", "RMSE", "WAPE %", "sMAPE %", "Bias %", "Selected on validation"], rows)


def section_comparison(comparison: pd.DataFrame, ml_summary: dict) -> str:
    best_params = comparison[comparison["family"] == "ml"].drop_duplicates("model")
    params_rows = [[f"`{row.model}`", f"`{row.best_params}`"] for row in best_params.itertuples()]
    return (
        "WAPE = sum of absolute errors / sum of actual sales; sMAPE and bias in %; MAE and RMSE in USD per store-week.\n\n"
        f"**Validation weeks**\n\n{comparison_table(comparison, 'validation', ml_summary)}\n\n"
        f"**Test weeks (held out)**\n\n{comparison_table(comparison, 'test', ml_summary)}\n\n"
        f"**Selected hyper-parameters (lowest validation WAPE)**\n\n{md_table(['Model', 'Parameters'], params_rows)}"
    )


def section_holiday(breakdown: pd.DataFrame, error_summary: dict) -> str:
    parts = []
    for split in ("validation", "test"):
        subset = breakdown[breakdown["split"] == split].sort_values(["week_type", "wape"])
        rows = [
            [f"`{row.model}`", row.family, row.week_type, row.n, money(row.mae), pct(row.wape), signed(row.bias_pct)]
            for row in subset.itertuples()
        ]
        parts.append(f"**{split.capitalize()} weeks**\n\n" + md_table(["Model", "Family", "Week type", "n", "MAE", "WAPE %", "Bias %"], rows))
    names = ", ".join(error_summary["holidays_in_test"]) or "none"
    note = (
        f"Holiday rows are few (test: {error_summary['holiday_rows']} store-weeks; holiday weeks in the test period: {names}), "
        "so holiday conclusions are indicative only."
    )
    return "\n\n".join(parts) + f"\n\n{note}"


def section_segments(segments: pd.DataFrame, error_summary: dict) -> str:
    models = error_summary["models"]
    intro = (
        f"Test weeks, best ML model `{models['ml']}` vs best baseline `{models['baseline']}`. "
        f"Groups with fewer than {error_summary['low_sample_threshold_rows']} store-weeks are marked *low n*. "
        "Improvement = relative WAPE reduction vs the baseline (negative = worse); win rate = share of store-weeks where the ML forecast is closer."
    )
    blocks = [intro]
    ranges = error_summary["size_group_ranges"]
    for column, title in SEGMENT_TITLES.items():
        subset = segments[segments["segment"] == column]
        if subset.empty:
            continue
        rows = [
            [
                row.value,
                row.n,
                pct(row.ml_wape),
                pct(row.baseline_wape),
                signed(row.ml_wape_improvement_pct),
                signed(row.ml_bias_pct),
                pct(row.ml_win_rate_pct, 1),
                "low n" if row.low_sample else "",
            ]
            for row in subset.itertuples()
        ]
        table = md_table(["Group", "n", "ML WAPE %", "Baseline WAPE %", "Improvement %", "ML bias %", "ML win rate %", "Note"], rows)
        extra = ""
        if column == "size_group":
            extra = "\n\nStore size ranges: " + ", ".join(f"{label} = {low:,}-{high:,}" for label, (low, high) in ranges.items()) + "."
        blocks.append(f"**{title}**\n\n{table}{extra}")
    return "\n\n".join(blocks)


def section_worst(by_store: pd.DataFrame, cases: pd.DataFrame, error_summary: dict) -> str:
    store_rows = [
        [row.store, row.store_type, f"{row.store_size:,}", pct(row.ml_wape), pct(row.baseline_wape)]
        for row in by_store.head(5).itertuples()
    ]
    case_rows = [
        [row.store, row.date, row.week_type, money(row.weekly_sales), money(row.ml_forecast), signed(row.ml_pct_error, 1)]
        for row in cases.head(5).itertuples()
    ]
    dist = error_summary["ml_abs_pct_error"]
    return (
        f"Absolute percentage error of the ML model on the test weeks: median {pct(dist['median'])}%, 90th percentile {pct(dist['p90'])}%, "
        f"95th percentile {pct(dist['p95'])}%, maximum {pct(dist['max'])}%; {pct(dist['share_over_10pct'], 1)}% of store-weeks are off by more than 10% "
        f"and {pct(dist['share_over_20pct'], 1)}% by more than 20%.\n\n"
        f"**Five hardest stores (by ML WAPE)**\n\n{md_table(['Store', 'Type', 'Size', 'ML WAPE %', 'Baseline WAPE %'], store_rows)}\n\n"
        f"**Five largest misses of the ML model**\n\n{md_table(['Store', 'Week', 'Week type', 'Actual', 'ML forecast', 'Error %'], case_rows)}"
    )


def section_importance(importance: pd.DataFrame, ml_summary: dict) -> str:
    rows = [[f"`{row.feature}`", money(row.importance_mean), money(row.importance_std)] for row in importance.head(10).itertuples()]
    return (
        f"Model: `{ml_summary['importance_model']}`; {ml_summary['importance_measured_on']}.\n\n"
        f"{md_table(['Feature', 'Increase in MAE', 'Std'], rows)}\n\n{ml_summary['importance_note']}"
    )


def section_limitations(cleaning: dict, split_summary: dict, error_summary: dict, ml_summary: dict) -> str:
    test = split_summary["split"]["test"]
    covered = set(error_summary["holidays_in_test"])
    missing_holidays = ", ".join(name for name in config.HOLIDAY_DATES if name not in covered) or "none"
    return "\n".join(
        [
            f"- **One test window:** the test set is a single stretch of {test['weeks']} weeks ({test['start']} to {test['end']}); a rolling-origin backtest would give a more robust estimate. No confidence intervals are reported.",
            f"- **Few holiday weeks:** the test weeks contain {error_summary['holiday_rows']} holiday store-weeks; holiday weeks not covered by the test period: {missing_holidays}.",
            "- **One-step-ahead only:** forecasts assume actual sales are known up to the previous week; multi-week horizons would need recursive or direct multi-step models.",
            "- **Store-level aggregation:** department-level effects are summed away; negative department sales (returns) are netted inside store totals.",
            f"- **Markdown data starts late:** promotional markdowns exist only from {cleaning['missing_values']['markdown_data_starts']}, so their effect is learned from a short history and enters only with a one-week lag.",
            "- **Lagged exogenous data:** weather, fuel price, CPI and unemployment are used as last week's values; real future values are not assumed to be known.",
            f"- **Small segments:** groups with fewer than {error_summary['low_sample_threshold_rows']} store-weeks are flagged and should not be over-interpreted.",
            f"- **Tuning scope:** hyper-parameters were tuned on one validation window with small grids, and the models were not refitted on validation data ({ml_summary['training_rows_used']:,} training rows were used after dropping {ml_summary['warmup_rows_dropped']:,} warm-up rows).",
            "- **Importance caveat:** permutation importance describes model behaviour, not causal effects; the 13-week mean is also the scale reference of the models.",
            "- **Data scope:** a single retailer, 2010-2012; results do not transfer automatically to other periods or businesses.",
        ]
    )


def figure(filename: str, prefix: str) -> str:
    """Markdown image with its caption; a missing file is logged instead of dropped silently."""
    if not (config.FIGURES_DIR / filename).exists():
        logger.warning("Figure not found, run visualize.py first: %s", filename)
        return ""
    return f"![{dict(FIGURES)[filename]}]({prefix}/{filename})"


def section_figures(prefix: str) -> str:
    lines = [link for link in (figure(filename, prefix) for filename, _ in FIGURES) if link]
    return "\n\n".join(lines) if lines else "_No figures found. Run visualize.py first._"


def readme_results(comparison: pd.DataFrame, ml_summary: dict, error_summary: dict) -> str:
    """Headline, test table and the two main figures."""
    return "\n\n".join(
        [
            section_headline(ml_summary, error_summary, comparison),
            figure("actual_vs_predicted_test.png", README_FIGURES),
            "**Test weeks (held out).** WAPE = sum of absolute errors / sum of actual sales; MAE and RMSE in USD per store-week.",
            comparison_table(comparison, "test", ml_summary),
            figure("model_comparison.png", README_FIGURES),
        ]
    )


def readme_errors(segments: pd.DataFrame, by_store: pd.DataFrame, cases: pd.DataFrame, error_summary: dict) -> str:
    """Where the model works and where it does not, in short form."""
    dist = error_summary["ml_abs_pct_error"]
    types = segments[segments["segment"] == "store_type"]
    type_rows = [[row.value, row.n, pct(row.ml_wape), pct(row.baseline_wape), signed(row.ml_wape_improvement_pct)] for row in types.itertuples()]
    hardest = by_store.iloc[0]
    worse = by_store[by_store["ml_wape"] > by_store["baseline_wape"]]
    largest = cases.head(5)
    if largest["store"].nunique() == 1:
        largest_text = f"The five largest misses all come from store {largest['store'].iloc[0]}"
    else:
        largest_text = "The five largest misses come from stores " + ", ".join(str(store) for store in largest["store"].unique())
    weeks = segments[segments["segment"] == "week_type"].set_index("value")
    holiday, normal = weeks.loc["holiday"], weeks.loc["non_holiday"]
    names = ", ".join(error_summary["holidays_in_test"]) or "none"
    return "\n\n".join(
        [
            md_table(["Store type", "Store-weeks", "ML WAPE %", "Baseline WAPE %", "Improvement %"], type_rows),
            f"- **Typical error:** the median absolute error is {pct(dist['median'])}% and the 95th percentile is {pct(dist['p95'])}%.\n"
            f"- **Hardest store:** store {hardest['store']} (ML WAPE {pct(hardest['ml_wape'])}%, baseline {pct(hardest['baseline_wape'])}%). {largest_text}.\n"
            f"- **Where the baseline wins:** the seasonal baseline has a lower test WAPE than the ML model in {len(worse)} of {len(by_store)} stores.\n"
            f"- **Holiday weeks:** ML WAPE {pct(holiday['ml_wape'])}% vs {pct(normal['ml_wape'])}% in normal weeks, based on {holiday['n']} holiday store-weeks only ({names}).",
            figure("holiday_performance.png", README_FIGURES),
            figure("residual_diagnostics.png", README_FIGURES),
            "Tables by store size, month and holiday, the hardest stores and the largest misses are in the "
            "[full report](reports/forecast_report.md#error-analysis-by-segment).",
        ]
    )


def readme_importance(importance: pd.DataFrame, ml_summary: dict) -> str:
    top = ", ".join(f"`{row.feature}`" for row in importance.head(3).itertuples())
    return (
        f"The three features the model depends on most are {top} (permutation importance on the validation weeks). {ml_summary['importance_note']}\n\n"
        + figure("feature_importance.png", README_FIGURES)
    )


def readme_limitations(full: str) -> str:
    """The limitations that change how the results are read; the report lists all of them."""
    keep = ("One test window", "Few holiday weeks", "One-step-ahead only", "Tuning scope", "Data scope")
    lines = [line for line in full.split("\n") if line.startswith(tuple(f"- **{title}:**" for title in keep))]
    if len(lines) != len(keep):
        raise ValueError("A limitation shown in the README is missing from section_limitations().")
    return "\n".join(lines) + "\n\nThe complete list is in the [full report](reports/forecast_report.md#limitations)."


# --------------------------------------------------------------------------- #
# Document assembly
# --------------------------------------------------------------------------- #
def build_documents() -> tuple[str, str]:
    """Return the body of the full report and the body of the shorter README."""
    ml_summary = read_json("ml_summary.json")
    error_summary = read_json("error_analysis_summary.json")
    split_summary = read_json("split_and_feature_summary.json")
    cleaning = read_json("data_cleaning_report.json")
    comparison = read_csv("model_comparison.csv").fillna({"best_params": ""})
    breakdown = read_csv("holiday_breakdown.csv")
    segments = read_csv("error_segments.csv")
    by_store = read_csv("error_by_store.csv")
    cases = read_csv("error_worst_cases.csv")
    importance = read_csv("feature_importance.csv")

    sections = [
        ("Headline result", section_headline(ml_summary, error_summary, comparison)),
        ("Data and chronological split", section_data(cleaning, split_summary)),
        ("Leakage safeguards", section_leakage(split_summary)),
        ("Baselines vs ML models", section_comparison(comparison, ml_summary)),
        ("Holiday vs non-holiday weeks", section_holiday(breakdown, error_summary)),
        ("Error analysis by segment", section_segments(segments, error_summary)),
        ("Hardest stores and largest misses", section_worst(by_store, cases, error_summary)),
        ("Feature importance", section_importance(importance, ml_summary)),
        ("Figures", section_figures("figures")),
        ("Limitations", section_limitations(cleaning, split_summary, error_summary, ml_summary)),
    ]
    readme_sections = [
        ("Results", readme_results(comparison, ml_summary, error_summary)),
        ("Data and chronological split", section_data(cleaning, split_summary)),
        ("Leakage safeguards", section_leakage(split_summary)),
        ("Where the model works and where it does not", readme_errors(segments, by_store, cases, error_summary)),
        ("Feature importance", readme_importance(importance, ml_summary)),
        ("Limitations", readme_limitations(section_limitations(cleaning, split_summary, error_summary, ml_summary))),
    ]
    return join_sections(sections), join_sections(readme_sections)


def join_sections(sections: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"## {title}\n\n{content}" for title, content in sections)


README_HEADER = """# Task 2: Sales Forecasting (Walmart weekly sales)

![Status](https://img.shields.io/badge/status-complete-brightgreen) ![Task](https://img.shields.io/badge/task-time--series%20forecasting-blue)

One-step-ahead forecasting of weekly store sales with a strictly chronological train / validation / test split and strictly causal features (no future leakage). Simple time-series baselines are compared with feature-based ML models, followed by a segment-level error analysis. This page shows the main results; every table is in the full report, [`reports/forecast_report.md`](reports/forecast_report.md).
"""

README_FOOTER = """## Quick start

1. Download the [Walmart Sales Forecast](https://www.kaggle.com/datasets/aslanahmedov/walmart-sales-forecast) dataset from Kaggle (free account needed) and put `train.csv`, `features.csv` and `stores.csv` in `task-02-sales-forecasting/data/raw/`.
2. Run from the repository root. Tested with Python 3.14 on Windows; the paths use forward slashes, so the same commands should also work on Linux and macOS.

```bash
pip install -r task-02-sales-forecasting/requirements.txt
python task-02-sales-forecasting/src/data_loader.py
python task-02-sales-forecasting/src/eda.py
python task-02-sales-forecasting/src/prepare.py
python task-02-sales-forecasting/src/baselines.py
python task-02-sales-forecasting/src/train_models.py
python task-02-sales-forecasting/src/error_analysis.py
python task-02-sales-forecasting/src/visualize.py
python task-02-sales-forecasting/src/build_report.py
```

## Project structure

```text
task-02-sales-forecasting/
|-- data/                    # raw + processed data and saved forecasts (git-ignored)
|-- models/                  # trained models (git-ignored)
|-- reports/
|   |-- forecast_report.md   # generated report
|   |-- figures/             # charts
|   `-- metrics/             # JSON / CSV metrics
|-- src/
|   |-- config.py            # paths, schema, split and feature settings
|   |-- utils.py             # logging + JSON helpers
|   |-- data_loader.py       # loading, cleaning, temporal sanity checks
|   |-- split.py             # chronological split
|   |-- features.py          # causal features + leakage audit
|   |-- prepare.py           # split + features pipeline
|   |-- eda.py               # train-only EDA
|   |-- metrics.py           # MAE / RMSE / WAPE / sMAPE / bias
|   |-- forecasting.py       # forecast storage helpers
|   |-- baselines.py         # naive, seasonal naive, moving averages
|   |-- relative_forecaster.py  # scale-free model wrapper
|   |-- train_models.py      # Ridge, RandomForest, HistGradientBoosting, LightGBM
|   |-- error_analysis.py    # segment diagnostics
|   |-- visualize.py         # figures
|   `-- build_report.py      # this report and README
|-- requirements.txt
`-- README.md
```

## Reproducibility

Random seed 42 everywhere. This README and `reports/forecast_report.md` are generated by `src/build_report.py` from the files in `reports/metrics/`.
"""


def main() -> None:
    configure_logging()
    report_body, readme_body = build_documents()
    report = "# Forecast Report: Walmart weekly store sales\n\n" + report_body + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    logger.info("Wrote %s", REPORT_PATH)

    readme = README_HEADER + "\n" + readme_body + "\n\n" + README_FOOTER
    README_PATH.write_text(readme, encoding="utf-8")
    logger.info("Wrote %s", README_PATH)

    print(f"\nReport: {REPORT_PATH}")
    print(f"README: {README_PATH}")


if __name__ == "__main__":
    main()