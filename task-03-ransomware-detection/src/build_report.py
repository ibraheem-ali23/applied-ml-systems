"""Generate the Markdown report and the project README from ``reports/metrics/`` only.

Every number in the generated documents is read from the metric artifacts written by the
pipeline scripts; nothing is typed in by hand, so re-running the pipeline and then this script
keeps the documents consistent with the results.

Outputs
  reports/ransomware_report.md
  README.md   (task folder)

Run from the repo root (last step of the pipeline):
    python task-03-ransomware-detection\\src\\build_report.py
"""

from __future__ import annotations

import logging

import pandas as pd

import config
from utils import configure_logging, load_json, require_file

logger = logging.getLogger(__name__)

MODEL_NAMES = {
    "dummy_prior": "Dummy (train prior)",
    "logreg_balanced": "Logistic Regression (class-balanced)",
    "hgb_weighted": "HistGradientBoosting (cost-weighted)",
    "lgbm_weighted": "LightGBM (cost-weighted)",
}
FIGURES = [
    ("pr_curves.png", "Precision-recall curves on validation and test"),
    ("roc_low_fpr.png", "ROC and the low-FPR operating region on test"),
    ("temporal_drift.png", "Monthly ransomware share and monthly PR-AUC (drift)"),
    ("feature_importance.png", "Permutation importance and logistic-regression coefficients"),
    ("family_recall.png", "Test recall per ransomware family, seen vs unseen in train"),
    ("alert_budget.png", "Precision and recall under a top-K alert budget"),
]


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def intc(x: float) -> str:
    return f"{int(x):,}"


def name(model: str) -> str:
    return MODEL_NAMES.get(model, model)


def md_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    sep = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def fpr_key(target: float) -> str:
    return f"{target * 100:g}pct_fpr".replace(".", "p")


# --------------------------------------------------------------------------- #
# Load artifacts
# --------------------------------------------------------------------------- #
def load_all() -> dict:
    m = config.METRICS_DIR
    files = {
        "data": "data_summary.json", "split": "split_summary.json", "eda": "eda_summary.json",
        "selection": "model_selection.json", "errors": "error_analysis_summary.json",
    }
    csvs = {
        "yearly": "yearly_distribution.csv", "families": "family_distribution.csv",
        "balance": "split_class_balance.csv", "univariate": "eda_univariate_auc.csv",
        "comparison": "model_comparison.csv", "search": "model_search.csv",
        "logreg_search": "logreg_search.csv", "importance": "feature_importance.csv",
        "coefficients": "logreg_coefficients.csv", "ci": "bootstrap_ci.csv",
        "family_groups": "seen_unseen_family.csv", "per_family": "error_by_family.csv",
        "recurring": "recurring_address_check.csv", "topk": "alert_budget_topk.csv",
        "daily": "alert_budget_daily.csv", "monthly": "monthly_metrics.csv",
        "train_families": "eda_train_family_counts.csv",
        "date_only": "model_comparison_date_only_split.csv",   # frozen results of the first protocol
    }
    hint = "Run the full pipeline first (see README: How to reproduce)."
    out = {k: load_json(require_file(m / f, hint)) for k, f in files.items()}
    out.update({k: pd.read_csv(require_file(m / f, hint)) for k, f in csvs.items()})
    return out


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def results_table(a: dict, split: str) -> str:
    comp = a["comparison"][a["comparison"]["split"] == split].copy()
    lo, hi = (fpr_key(t) for t in sorted(config.FPR_TARGETS)[:2])
    rows = []
    for r in comp.sort_values("pr_auc", ascending=False).itertuples(index=False):
        r = r._asdict()
        rows.append({
            "Model": name(r["model"]) + (" **(selected)**" if r["selected"] else ""),
            "PR-AUC": num(r["pr_auc"]), "ROC-AUC": num(r["roc_auc"]),
            "Precision": num(r["precision"]), "Recall": num(r["recall"]), "F1": num(r["f1"]),
            f"Recall@{min(config.FPR_TARGETS):.0%} FPR": num(r[f"recall_at_{lo}"]),
            f"Recall@{max(config.FPR_TARGETS):.0%} FPR": num(r[f"recall_at_{hi}"]),
        })
    return md_table(pd.DataFrame(rows))


def operating_point_table(a: dict) -> str:
    comp = a["comparison"][a["comparison"]["split"] == "test"]
    rows = []
    for r in comp.itertuples(index=False):
        r = r._asdict()
        row = {"Model": name(r["model"]),
               "Max-F1 thr. (val)": f"{r['threshold']:.4g}",
               "Test precision": num(r["precision"]), "Test recall": num(r["recall"]),
               "Test FPR": pct(r["fpr"], 2), "Test alert rate": pct(r["alert_rate"], 2)}
        for t in config.FPR_TARGETS:
            k = fpr_key(t)
            row[f"{t:.0%}-FPR thr.: test recall / realised FPR"] = (
                f"{num(r[f'op_{k}_recall'])} / {pct(r[f'op_{k}_realised_fpr'], 2)}")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def ci_table(a: dict) -> str:
    ci = a["ci"]
    rows = []
    for model in ci["model"].unique():
        sub = ci[ci["model"] == model].set_index("metric")
        row = {"Model": name(model)}
        for metric, label in (("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"),
                              ("recall_at_primary_fpr", f"Recall@{min(config.FPR_TARGETS):.0%} FPR")):
            row[f"{label} 95% CI"] = f"{num(sub.loc[metric, 'ci_low'])} – {num(sub.loc[metric, 'ci_high'])}"
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def split_table(a: dict) -> str:
    b = a["balance"]
    return md_table(pd.DataFrame({
        "Split": b["split"], "Period": b["start_date"] + " → " + b["end_date"],
        "Days": b["n_days"].map(intc), "Rows": b["n_rows"].map(intc),
        "Ransomware": b["n_ransomware"].map(intc), "Positive rate": b["positive_rate"].map(lambda x: pct(x, 2)),
        "White : ransomware": b["imbalance_ratio"].map(lambda x: f"{x:.0f} : 1"),
        "Ransomware labels": b["n_ransomware_labels"],
    }))


def address_audit_table(a: dict) -> str:
    """Shared addresses per pair of splits: what the date cut alone gives vs the final partitions."""
    ov = a["split"]["address_overlap"]
    pairs = (("train_val", "train ∩ validation"), ("train_test", "train ∩ test"), ("val_test", "validation ∩ test"))
    before, after = ov["date_only_split"], ov["final_partitions"]
    return md_table(pd.DataFrame([{
        "Pair": label,
        "Shared addresses, date cut only": intc(before["shared_addresses"][key]),
        "of which ransomware": intc(before["shared_ransomware_addresses"][key]),
        "Shared addresses, final partitions": f"**{intc(after['shared_addresses'][key])}**",
    } for key, label in pairs]))


def excluded_table(a: dict) -> str:
    rows = []
    for window, info in a["split"]["excluded_recurring_rows"]["by_window"].items():
        rows.append({"Window": {"val": "validation", "test": "test"}[window],
                     "Rows in window": intc(info["rows_in_window"]), "Rows excluded": intc(info["rows_excluded"]),
                     "Share": pct(info["share_of_window"], 2),
                     "Ransomware rows excluded": intc(info["ransomware_rows_excluded"]),
                     "Addresses excluded": intc(info["addresses_excluded"])})
    return md_table(pd.DataFrame(rows))


def protocol_change_table(a: dict) -> str:
    """Validation / test metrics of every model under the first protocol and the current one."""
    keys = ["model", "split"]
    lo = f"recall_at_{fpr_key(min(config.FPR_TARGETS))}"
    old, new = a["date_only"].set_index(keys), a["comparison"].set_index(keys)
    order = a["comparison"][a["comparison"]["split"] == "test"].sort_values("pr_auc", ascending=False)["model"]
    rows = []
    for model in order:
        row = {"Model": name(model)}
        for split, metric, label in (("val", "pr_auc", "Validation PR-AUC"), ("test", "pr_auc", "Test PR-AUC"),
                                     ("test", "roc_auc", "Test ROC-AUC"),
                                     ("test", lo, f"Test recall@{min(config.FPR_TARGETS):.0%} FPR")):
            row[label] = f"{num(old.loc[(model, split), metric])} → {num(new.loc[(model, split), metric])}"
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def review_section(a: dict) -> list[str]:
    """What the external technical review asked for, what changed and what it did to the results."""
    ov = a["split"]["address_overlap"]
    excluded = a["split"]["excluded_recurring_rows"]
    test_info = excluded["by_window"]["test"]
    shared = ov["date_only_split"]["shared_addresses"]
    old_sel = a["date_only"].loc[a["date_only"]["selected"], "model"].iloc[0]
    new_sel = a["selection"]["selected_model"]
    selection_note = (f"The selected model is still {name(new_sel)}." if old_sel == new_sel else
                      f"The selected model changed from {name(old_sel)} to {name(new_sel)}.")
    return [
        "This task was revised after the technical review of the Elevvo Pathways Program "
        "(Machine Learning Level 3).",
        "",
        "| Finding | Priority | What changed |",
        "| --- | --- | --- |",
        f"| The chronological split let the same Bitcoin address appear in more than one partition "
        f"({intc(shared['train_test'])} addresses shared by train and test). | High | Each address now belongs to "
        "one partition only, the window in which it is first observed. Its rows in later windows are excluded, so "
        "the split stays chronological. |",
        "",
        "- **Assertions:** `prepare.py` stops before saving if any two partitions share an address, and the "
        "training scripts repeat that check on the files they load.",
        f"- **Cost of the change:** {intc(excluded['n_rows'])} rows are excluded, {intc(test_info['rows_excluded'])} of "
        f"them from the test window ({pct(test_info['share_of_window'], 2)} of it). The train partition is unchanged, "
        "because the rule removes rows only from the later windows.",
        "- **Re-run:** the partitions, the model search, the thresholds, the model comparison, the error analysis and "
        f"the figures were all regenerated. {selection_note}",
        "",
        "Results under the first protocol (date cut only) → current protocol (address-disjoint):",
        "",
        protocol_change_table(a),
    ]


def recurring_table(a: dict) -> str:
    d = a["recurring"]
    labels = {"test_partition": "Test partition (reported result)",
              "excluded_known_addresses": "Excluded rows of known addresses",
              "date_only_window": "Both together (date cut only)"}
    return md_table(pd.DataFrame({
        "Group": d["group"].map(labels), "Rows": d["n_rows"].map(intc),
        "Ransomware": d["n_ransomware"].map(intc), "Base rate": d["base_rate"].map(lambda x: pct(x, 2)),
        "PR-AUC": d["pr_auc"].map(num), "ROC-AUC": d["roc_auc"].map(num),
        "Precision@thr": d["precision_max_f1"].map(num), "Recall@thr": d["recall_max_f1"].map(num),
    }))


def family_group_table(a: dict) -> str:
    d = a["family_groups"]
    key = f"recall_fpr_{fpr_key(min(config.FPR_TARGETS))}"
    labels = {"seen_family": "Family seen in train", "unseen_family": "Family unseen in train"}
    rows = []
    for r in d.to_dict(orient="records"):
        has = r["n_ransomware"] > 0
        rows.append({
            "Group": labels[r["group"]], "Labels": r["n_labels"], "Ransomware rows": intc(r["n_ransomware"]),
            "PR-AUC (vs all white)": num(r["pr_auc"]) if has else "–",
            "ROC-AUC": num(r["roc_auc"]) if has else "–",
            "Recall@max-F1 thr": num(r["recall_max_f1"]) if has else "–",
            f"Recall@{min(config.FPR_TARGETS):.0%}-FPR thr": num(r[key]) if has else "–",
        })
    return md_table(pd.DataFrame(rows))


def topk_table(a: dict, selected: str) -> str:
    t = a["topk"]
    models = [m for m in t["model"].unique()]
    rows = []
    for k in sorted(t["k"].unique()):
        row = {"K": intc(k)}
        for m in models:
            r = t[(t["model"] == m) & (t["k"] == k)].iloc[0]
            row[f"{name(m)} precision / recall"] = f"{num(r['precision_at_k'])} / {num(r['recall_at_k'])}"
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def daily_table(a: dict, selected: str) -> str:
    d = a["daily"][a["daily"]["model"] == selected]
    return md_table(pd.DataFrame({
        "Daily budget": d["daily_budget"], "Alerts": d["n_alerts"].map(intc), "Hits": d["hits"].map(intc),
        "Precision": d["precision"].map(num), "Recall": d["recall"].map(num),
        "Share of rows reviewed": d["share_of_rows_reviewed"].map(lambda x: pct(x, 2)),
    }))


def per_family_table(a: dict) -> str:
    d = a["per_family"]
    key = f"recall_fpr_{fpr_key(min(config.FPR_TARGETS))}"
    return md_table(pd.DataFrame({
        "Label": d["label"], "Seen in train": d["seen_in_train"].map({True: "yes", False: "**no**"}),
        "Test rows": d["n_rows"].map(intc), "Recall@max-F1 thr": d["recall_max_f1"].map(num),
        f"Recall@{min(config.FPR_TARGETS):.0%}-FPR thr": d[key].map(num),
    }))


def search_table(a: dict) -> str:
    s = a["search"]
    param_cols = [c for c in s.columns if c.startswith("param_")]
    rows = []
    for r in s.to_dict(orient="records"):
        params = ", ".join(f"{c.removeprefix('param_')}={r[c]:g}" for c in param_cols if pd.notna(r[c]))
        rows.append({"Family": name(r["family"]), "Params": params, "Pos. weight": f"{r['pos_weight']:.1f}",
                     "Rounds": intc(r["n_iter"]), "Val PR-AUC": num(r["val_pr_auc"]),
                     "Val ROC-AUC": num(r["val_roc_auc"]), "Fit (s)": f"{r['fit_seconds']:.0f}",
                     "Chosen": "✓" if r["selected"] else ""})
    return md_table(pd.DataFrame(rows))


def drift_findings(a: dict) -> list[str]:
    """Data-driven explanation of the validation -> test gap (family mix, label coverage, top-K)."""
    sel = a["selection"]["selected_model"]
    per_family = a["per_family"].sort_values("n_rows", ascending=False)
    train_fam = a["train_families"].set_index("label")
    top = per_family.iloc[0]
    test_share = top["n_rows"] / per_family["n_rows"].sum()
    train_share = float(train_fam["share"].get(top["label"], 0.0))
    lo = fpr_key(min(config.FPR_TARGETS))
    out = [
        f"**Family-mix shift.** `{top['label']}` makes up {pct(test_share)} of test ransomware rows but "
        f"only {pct(train_share)} of train ransomware rows; the model flags {pct(top['recall_max_f1'])} of "
        f"its test rows at the validation max-F1 threshold ({pct(top[f'recall_fpr_{lo}'])} at the "
        f"{min(config.FPR_TARGETS):.0%}-FPR threshold). A family seen in train is therefore not a solved "
        "family: its on-chain behaviour moved after the training window.",
    ]
    month = a["monthly"]
    tm = month[(month["split"] == "test") & (month["model"] == sel)].sort_values("month")
    n_months = len(tm)
    empty = int((tm["n_ransomware"] == 0).sum())
    sparse = int((tm["n_ransomware"] < 10).sum())
    head = tm.head(max(1, n_months // 4))
    head_share = head["n_ransomware"].sum() / max(tm["n_ransomware"].sum(), 1)
    out.append(
        f"**Label coverage fades inside the test window.** {sparse} of {n_months} test months carry fewer "
        f"than 10 labelled ransomware rows ({empty} carry none), and the first {len(head)} test months hold "
        f"{pct(head_share)} of all test positives. Monthly test PR-AUC falls from "
        f"{num(tm['pr_auc'].dropna().iloc[0])} in {tm['month'].iloc[0]} as both the base rate and the family "
        "mix move away from the training period; late-period \"white\" rows are also the least verified.")
    tk = a["topk"]
    k_min = int(tk["k"].min())
    k_max = int(tk["k"].max())
    sel_tk = tk[tk["model"] == sel].set_index("k")
    dum_tk = tk[tk["model"] == "dummy_prior"].set_index("k")
    out.append(
        f"**Alert budgets.** The {k_min:,} highest-scored test rows of the selected model contain "
        f"{intc(sel_tk.loc[k_min, 'hits'])} ransomware rows; at K = {k_max:,} precision is "
        f"{pct(sel_tk.loc[k_max, 'precision_at_k'], 2)} (lift {sel_tk.loc[k_max, 'lift_at_k']:.1f}×) vs "
        f"{pct(dum_tk.loc[k_max, 'precision_at_k'], 2)} for random review (random tie-breaking)."
        + (" The most confident alerts are all white rows, so a fixed review queue built from a stale "
           "model would be dominated by false positives without periodic retraining."
           if sel_tk.loc[k_min, "hits"] == 0 else ""))
    return out


def key_findings(a: dict) -> list[str]:
    comp = a["comparison"].set_index(["model", "split"])
    sel = a["selection"]["selected_model"]
    test = comp.xs("test", level="split")
    val = comp.xs("val", level="split")
    dummy = test.loc["dummy_prior"]
    s = test.loc[sel]
    lr = test.loc["logreg_balanced"]
    lo = fpr_key(min(config.FPR_TARGETS))
    ci = a["ci"][(a["ci"]["model"] == sel) & (a["ci"]["metric"] == "pr_auc")].iloc[0]
    fam = a["family_groups"].set_index("group")
    recurring = a["recurring"].set_index("group")
    errors = a["errors"]
    findings = [
        f"**{name(sel)}** was selected on validation PR-AUC ({num(val.loc[sel, 'pr_auc'])}). On the "
        f"held-out test period it reaches PR-AUC **{num(s['pr_auc'])}** (day-block bootstrap 95% CI "
        f"{num(ci['ci_low'])}–{num(ci['ci_high'])}) against a no-skill base rate of "
        f"{num(dummy['pr_auc'])}, i.e. {s['pr_auc'] / dummy['pr_auc']:.1f}× the base rate; the class-balanced "
        f"logistic regression reaches {num(lr['pr_auc'])}"
        f"{' (no better than the base rate)' if lr['pr_auc'] <= dummy['pr_auc'] * 1.05 else ''}.",
        f"Test ROC-AUC is {num(s['roc_auc'])}, while at a {min(config.FPR_TARGETS):.0%} false-positive rate the "
        f"selected model recovers {pct(s[f'recall_at_{lo}'])} of test ransomware rows. On a "
        f"{pct(dummy['base_rate'], 2)} base rate, flagging {min(config.FPR_TARGETS):.0%} of white rows already "
        f"produces {min(config.FPR_TARGETS) * (1 - dummy['base_rate']) / dummy['base_rate']:.2f} false alerts "
        "for every ransomware row that exists, so ROC-AUC alone overstates operational usefulness.",
        f"Validation → test PR-AUC for the selected model: {num(val.loc[sel, 'pr_auc'])} → "
        f"{num(s['pr_auc'])} ({(s['pr_auc'] - val.loc[sel, 'pr_auc']) / val.loc[sel, 'pr_auc']:+.0%}). "
        "The validation-chosen max-F1 threshold yields test precision "
        f"{num(s['precision'])} and recall {num(s['recall'])} (F1 {num(s['f1'])}).",
    ]
    n_unseen = fam.loc["unseen_family", "n_ransomware"]
    n_seen = fam.loc["seen_family", "n_ransomware"]
    fpr_rec = f"recall_at_{lo}"
    if n_unseen > 0 and n_seen > 0:
        findings.append(
            f"{pct(errors['unseen_family_share_of_test_ransomware'])} of test ransomware rows belong to "
            f"{intc(errors['n_unseen_test_families'])} family label(s) never seen in train. Because the two "
            "groups have very different prevalence, PR-AUC is not comparable between them; at a fixed "
            f"{min(config.FPR_TARGETS):.0%} FPR the model recovers {pct(fam.loc['unseen_family', fpr_rec])} "
            f"of unseen-family rows vs {pct(fam.loc['seen_family', fpr_rec])} of seen-family rows.")
    elif n_unseen > 0:
        findings.append(
            "All test ransomware rows come from family labels never seen in train; the test score is "
            "therefore entirely an unseen-family (concept drift) result.")
    else:
        findings.append("Every ransomware family in the test period was already present in train, so the "
                        "family-drift audit has no unseen-family subgroup.")
    findings += drift_findings(a)
    findings.append(
        "**Address-disjoint evaluation.** No Bitcoin address appears in more than one partition, so every test "
        f"score is for an address never observed before the test window. {pct(errors['share_of_test_window_excluded'])} "
        "of the rows in the test window belonged to already-known addresses and are excluded. Adding them back "
        f"would give PR-AUC {num(recurring.loc['date_only_window', 'pr_auc'], 4)} instead of "
        f"{num(recurring.loc['test_partition', 'pr_auc'], 4)}.")
    return findings


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
def build_report(a: dict) -> str:
    d, sp, eda, sel, err = a["data"], a["split"], a["eda"], a["selection"], a["errors"]
    selected = sel["selected_model"]
    trim = sp["labeled_window_trim"]
    fo = sp["family_overlap"]
    cut = sp["cutoffs_inclusive"]
    top_uni = eda["top_univariate_features"]
    imp = a["importance"][a["importance"]["model"] == selected] if selected in set(a["importance"]["model"]) \
        else a["importance"][a["importance"]["model"] == a["importance"]["model"].iloc[0]]
    top_imp = imp.sort_values("importance_mean", ascending=False).head(3)
    month = a["monthly"]
    sel_month = month[month["model"] == selected] if selected in set(month["model"]) else month
    checks = sp["leakage_checks"]

    lines = [
        "# Time-Aware Ransomware Address Classification — Results Report",
        "",
        "_Generated by `src/build_report.py` from the artifacts in `reports/metrics/`. "
        "Do not edit by hand; re-run the pipeline instead._",
        "",
        "## 1. Key findings",
        "",
        *[f"- {f}" for f in key_findings(a)],
        "",
        "## Changes after the technical review",
        "",
        *review_section(a),
        "",
        "## 2. Data audit",
        "",
        f"- Source: UCI BitcoinHeist (`{d['dataset']['file']}`, {d['dataset']['file_size_mb']} MB), "
        f"{intc(d['cleaning']['rows_before_dedup'])} raw rows, "
        f"{intc(d['cleaning']['exact_duplicates_dropped'])} exact duplicates dropped, "
        f"{intc(d['cleaning']['unique_addresses'])} unique addresses "
        f"({d['cleaning']['address_hash_collisions']} hash collisions after 64-bit hashing).",
        f"- Overall: {intc(d['n_rows'])} rows, {intc(d['n_ransomware'])} ransomware "
        f"({pct(d['positive_rate'], 2)}), white : ransomware ≈ "
        f"{d['imbalance_ratio_white_per_ransomware']:.0f} : 1, dates {d['date_range'][0]} → {d['date_range'][1]}.",
        f"- {d['n_ransomware_labels']} ransomware labels from {len(d['ransomware_by_study'])} labelling studies "
        f"({', '.join(f'{k}: {intc(v)}' for k, v in d['ransomware_by_study'].items())}).",
        f"- Labelled ransomware only exists between {d['daily_audit']['first_ransomware_date']} and "
        f"{d['daily_audit']['last_ransomware_date']}; years without any ransomware label: "
        f"{', '.join(map(str, d['years_without_ransomware'])) or 'none'}. Outside that window \"white\" is not a "
        f"verified negative, so {intc(trim.get('rows_dropped', 0))} rows outside it were dropped before splitting.",
        f"- Validation: {sum(d['validation']['missing_values'].values())} missing values, "
        f"{d['validation']['invalid_dates']} invalid (year, day) pairs, "
        f"{intc(d['validation']['duplicate_address_year_day_keys'])} duplicate (address, year, day) keys, "
        f"{intc(d['validation']['addresses_with_conflicting_labels'])} addresses with conflicting labels.",
        "",
        "## 3. Chronological, address-disjoint split and leakage audit",
        "",
        f"Strategy `{sp['split_strategy']}`: the timeline is cut where the cumulative ransomware count reaches "
        f"{pct(sp['target_positive_fractions']['train'], 0)} and "
        f"{pct(sp['target_positive_fractions']['train'] + sp['target_positive_fractions']['val'], 0)} of all "
        f"positives (train ends {cut['train_end']}, validation ends {cut['val_end']}). Rows are ordered by the "
        "calendar date built from `(year, day)` and never shuffled across time. The cut dates are the same as in "
        "the first version of this project. The address rule below was added later, after the technical review, and "
        "not in response to a model score.",
        "",
        split_table(a),
        "",
        f"Leakage checks: {sum(checks.values())}/{len(checks)} passed "
        f"({', '.join(f'`{k}`' for k, v in checks.items() if v)}).",
        "",
        f"**Address groups.** {sp['address_rule']} The rule uses only information available at the time of each "
        "row. Address identifiers are also excluded from the features.",
        "",
        address_audit_table(a),
        "",
        "Rows excluded from the later windows:",
        "",
        excluded_table(a),
        "",
        "The excluded rows are never used to fit, tune or select a model. §6 scores the ones from the test window "
        "separately.",
        "",
        f"**Family overlap.** Test ransomware rows from labels unseen in train: "
        f"{intc(fo['test']['ransomware_rows_unseen_label'])} "
        f"({', '.join(fo['test']['unseen_labels']) or 'none'}); validation: "
        f"{intc(fo['val']['ransomware_rows_unseen_label'])} "
        f"({', '.join(fo['val']['unseen_labels']) or 'none'}).",
        "",
        "## 4. Train-only EDA",
        "",
        f"EDA reads the train split only ({intc(eda['n_rows'])} rows, positive rate {pct(eda['positive_rate'], 2)}). "
        f"Raw features are heavily skewed (max |skew| {eda['max_abs_skew_raw']:.1f}, "
        f"{eda['max_abs_skew_log1p']:.1f} after log1p), which motivates the log features. "
        "Strongest single features by train ROC-AUC: "
        + ", ".join(f"`{f['feature']}` ({num(f['roc_auc'])})" for f in top_uni)
        + f". Monthly positive rate inside train ranges {pct(eda['monthly_positive_rate_range'][0], 2)} – "
        f"{pct(eda['monthly_positive_rate_range'][1], 2)}, so the base rate itself drifts.",
        "",
        "## 5. Models and results",
        "",
        f"Features: {len(config.MODEL_FEATURES)} row-wise transforms of the six graph features "
        "(log1p, ratios, flags). `year`, `day`, the address and the family label are never features. "
        f"Selection metric: {sel['selection_metric']}. {sel['refit_note']}",
        "",
        "- Baselines: a prior-only Dummy and a class-balanced Logistic Regression (StandardScaler fitted on "
        "train; C chosen on validation PR-AUC).",
        f"- Boosting: HistGradientBoosting and LightGBM with {sel['class_weighting']}; "
        f"{sel['early_stopping']}. Candidates evaluated: "
        + ", ".join(f"{name(k)} {v}" for k, v in sel["candidates_evaluated"].items())
        + f" (total fit time {sel['total_fit_seconds'] / 60:.1f} min on CPU).",
        "",
        "### Test split (thresholds chosen on validation)",
        "",
        results_table(a, "test"),
        "",
        "### Validation split",
        "",
        results_table(a, "val"),
        "",
        "Precision / Recall / F1 use the validation max-F1 threshold. Recall@FPR is read off each split's own "
        "ROC curve (ranking quality); the table below instead applies the *validation* FPR thresholds to test "
        "and reports the FPR actually realised, which is what a deployed system would see.",
        "",
        operating_point_table(a),
        "",
        f"### Uncertainty (day-block bootstrap, {err['bootstrap_reps']} resamples of test days)",
        "",
        ci_table(a),
        "",
        "### Hyper-parameter search (validation only)",
        "",
        search_table(a),
        "",
        "Top features of the selected model by permutation importance (drop in validation PR-AUC): "
        + ", ".join(f"`{r.feature}` ({r.importance_mean:.4f})" for r in top_imp.itertuples())
        + ".",
        "",
        "## 6. Error analysis",
        "",
        "### Seen vs unseen ransomware families",
        "",
        family_group_table(a),
        "",
        per_family_table(a),
        "",
        "### Recurring addresses",
        "",
        "The reported test result covers new addresses only. For comparison, the selected model also scores the "
        "test-window rows that were excluded because their address was already in train or validation:",
        "",
        recurring_table(a),
        "",
        "### Alert budgets",
        "",
        "Global top-K over the whole test period (precision / recall):",
        "",
        topk_table(a, selected),
        "",
        f"Daily review budget for {name(selected)} (top-B rows per calendar day):",
        "",
        daily_table(a, selected),
        "",
        "### Temporal drift",
        "",
        f"Monthly test PR-AUC of {name(selected)} ranges {num(err['monthly_test_pr_auc_range'][0])} – "
        f"{num(err['monthly_test_pr_auc_range'][1])} (validation months "
        f"{num(err['monthly_val_pr_auc_range'][0])} – {num(err['monthly_val_pr_auc_range'][1])}), while the monthly "
        f"test base rate ranges {pct(err['monthly_test_base_rate_range'][0], 2)} – "
        f"{pct(err['monthly_test_base_rate_range'][1], 2)} over {sel_month[sel_month['split'] == 'test']['month'].nunique()} "
        "test months.",
        "",
        "## 7. Figures",
        "",
        *[f"### {caption}\n\n![{caption}](figures/{fname})\n" for fname, caption in FIGURES],
        "## 8. Limitations",
        "",
        "- \"White\" addresses are not verified benign; the negative class contains label noise, so measured "
        "precision is a lower bound on true precision.",
        "- Each row is an (address, day) observation; ransomware addresses can recur across days, so row-level "
        "metrics weight long-lived addresses more heavily.",
        "- The six graph features are coarse; positives that look like ordinary payments cannot be separated "
        "without richer transaction-graph context.",
        "- Thresholds were tuned on a single validation period; the realised test FPR shows how far they "
        "drift when the base rate changes.",
        "- Remediation for deployment: rolling (e.g. monthly) retraining on the most recent labelled window, "
        "monitoring of the score distribution and alert rate for drift, and richer graph features "
        "(multi-hop neighbourhoods, temporal activity) that are less tied to one campaign's payment pattern.",
        "",
    ]
    return "\n".join(lines)


def headline(a: dict) -> str:
    """Plain-language summary of the main result, placed before the README table."""
    selected = a["selection"]["selected_model"]
    comp = a["comparison"].set_index(["model", "split"])
    val, test = comp.loc[(selected, "val")], comp.loc[(selected, "test")]
    base = comp.loc[("dummy_prior", "test"), "pr_auc"]
    top = a["per_family"].sort_values("n_rows", ascending=False).iloc[0]
    share = top["n_rows"] / a["per_family"]["n_rows"].sum()
    return (
        f"**In short:** the selected model looks useful on validation (PR-AUC {num(val['pr_auc'])}) but not on the later "
        f"test period (PR-AUC {num(test['pr_auc'])}, {test['pr_auc'] / base:.1f} times the base rate). The data changed over "
        "time: labelled ransomware almost disappears during the test period, and one family, "
        f"`{top['label']}`, makes up {pct(share)} of the test ransomware rows while the model flags only "
        f"{pct(top['recall_max_f1'])} of them (threshold chosen on validation). A chronological split makes this drop "
        "visible; a random split would mix the two periods. In this form the model is not ready for real use."
    )


def readme_figure(filename: str) -> str:
    """Markdown image with the caption used in the report."""
    return f"![{dict(FIGURES)[filename]}](reports/figures/{filename})"


def build_readme(a: dict) -> str:
    d, sp, sel = a["data"], a["split"], a["selection"]
    selected = sel["selected_model"]
    comp = a["comparison"]
    test = comp[comp["split"] == "test"].set_index("model")
    lo = fpr_key(min(config.FPR_TARGETS))
    summary = md_table(pd.DataFrame([
        {"Model": name(m) + (" **(selected)**" if m == selected else ""),
         "Test PR-AUC": num(r["pr_auc"]), "Test ROC-AUC": num(r["roc_auc"]),
         "Test F1": num(r["f1"]), f"Recall@{min(config.FPR_TARGETS):.0%} FPR": num(r[f"recall_at_{lo}"])}
        for m, r in test.sort_values("pr_auc", ascending=False).iterrows()
    ]))
    lines = [
        "# Task 03 — Time-Aware Ransomware Address Classification",
        "",
        "Binary classification of Bitcoin addresses as ransomware-related or not, using the UCI "
        "**BitcoinHeist** transaction-graph dataset. The project is built around realistic deployment "
        "conditions: a chronological train / validation / test split in which no Bitcoin address belongs to more than "
        "one split, "
        "train-only preprocessing and EDA, imbalance-appropriate metrics (PR-AUC first, never accuracy), "
        "validation-only model and threshold selection, and a drift audit on unseen ransomware families.",
        "",
        "Full results: [`reports/ransomware_report.md`](reports/ransomware_report.md) "
        "(generated from `reports/metrics/`).",
        "",
        "## Results at a glance",
        "",
        headline(a),
        "",
        f"Test period {sp['splits']['test']['date_range'][0]} → {sp['splits']['test']['date_range'][1]}, "
        f"{intc(sp['splits']['test']['n_rows'])} rows, positive rate "
        f"{pct(sp['splits']['test']['positive_rate'], 2)}. Thresholds and model choice use validation only.",
        "",
        summary,
        "",
        "**How the data and the scores change over time.** Top: monthly share of ransomware rows. Bottom: monthly "
        "PR-AUC on validation and test.",
        "",
        readme_figure("temporal_drift.png"),
        "",
        "**Which families the model finds.** Share of each family's test rows that the model flags. Families in bold "
        "never appear in the training data.",
        "",
        readme_figure("family_recall.png"),
        "",
        "**Ranking quality on validation and test.**",
        "",
        readme_figure("pr_curves.png"),
        "",
        "The ROC, feature-importance and alert-budget figures are in the "
        "[full report](reports/ransomware_report.md).",
        "",
        "### Detailed findings",
        "",
        *[f"- {f}" for f in key_findings(a)],
        "",
        "## Changes after the technical review",
        "",
        *review_section(a),
        "",
        "## Dataset",
        "",
        "- Source: [UCI BitcoinHeist Ransomware Address Dataset]"
        f"({config.DATASET_PAGE}).",
        f"- {intc(d['cleaning']['rows_before_dedup'])} rows; columns `address`, `year`, `day`, `length`, "
        "`weight`, `count`, `looped`, `neighbors`, `income`, `label`.",
        "- Target: `is_ransomware = (label != \"white\")`. The family `label` is used only for post-hoc error "
        "analysis, never as a feature.",
        "",
        "### Getting the data",
        "",
        "Automatic download (~110 MB zip), from the repo root:",
        "",
        "```bash",
        "python task-03-ransomware-detection/src/data_loader.py --download",
        "```",
        "",
        "Or download the zip manually from the UCI page and extract `BitcoinHeistData.csv` into "
        "`task-03-ransomware-detection/data/raw/`. Raw and processed data are git-ignored.",
        "",
        "## Methodology",
        "",
        "1. **Audit** (`data_loader.py`): schema, ranges, valid `(year, day)` dates, duplicates, conflicting "
        "labels; addresses replaced by collision-checked 64-bit hashes.",
        "2. **Chronological, address-disjoint split** (`prepare.py`): rows outside the labelled-ransomware window "
        "are dropped; cut dates are placed at fixed quantiles of the cumulative ransomware count so each split has "
        "positives; each address goes to the window of its first observation and its later rows in other windows "
        "are excluded; assertions on temporal order, pairwise address disjointness and feature leakage.",
        "3. **Train-only EDA** (`eda.py`).",
        "4. **Baselines** (`train_baseline.py`): prior Dummy and class-balanced Logistic Regression.",
        "5. **Boosting** (`train_models.py`): cost-weighted HistGradientBoosting and LightGBM, tuned and "
        "early-stopped on validation; thresholds (max-F1 and fixed-FPR) chosen on validation.",
        "6. **Error analysis** (`error_analysis.py`): day-block bootstrap CIs, seen vs unseen families, "
        "recurring addresses, top-K and daily alert budgets, monthly drift.",
        "7. **Figures and report** (`visualize.py`, `build_report.py`).",
        "",
        "## How to reproduce",
        "",
        "Tested with Python 3.14 on Windows; the paths use forward slashes, so the same commands should also work on Linux and macOS.",
        "",
        "```bash",
        "pip install -r task-03-ransomware-detection/requirements.txt",
        "python task-03-ransomware-detection/src/data_loader.py --download",
        "python task-03-ransomware-detection/src/prepare.py",
        "python task-03-ransomware-detection/src/eda.py",
        "python task-03-ransomware-detection/src/train_baseline.py",
        "python task-03-ransomware-detection/src/train_models.py",
        "python task-03-ransomware-detection/src/error_analysis.py",
        "python task-03-ransomware-detection/src/visualize.py",
        "python task-03-ransomware-detection/src/build_report.py",
        "```",
        "",
        "## Project structure",
        "",
        "```",
        "task-03-ransomware-detection/",
        "├── data/raw/            # BitcoinHeistData.csv (git-ignored)",
        "├── data/processed/      # cleaned data, splits and model scores (git-ignored)",
        "├── models/              # trained models (git-ignored, reproducible)",
        "├── reports/metrics/     # JSON / CSV metric and audit artifacts",
        "├── reports/figures/     # PNG diagnostic plots",
        "├── reports/ransomware_report.md",
        "└── src/                 # pipeline scripts (config.py holds every setting)",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    configure_logging()
    artifacts = load_all()
    report_path = config.REPORTS_DIR / "ransomware_report.md"
    report_path.write_text(build_report(artifacts), encoding="utf-8")
    logger.info("Wrote %s", report_path)
    readme_path = config.TASK_DIR / "README.md"
    readme_path.write_text(build_readme(artifacts), encoding="utf-8")
    logger.info("Wrote %s", readme_path)


if __name__ == "__main__":
    main()
