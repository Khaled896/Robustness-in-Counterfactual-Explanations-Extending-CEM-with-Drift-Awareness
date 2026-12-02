"""
One file with every run so far: the mean over the 5 folds of each
cross-validation overview file, one row per run. Runs in about a second.

Reads (never changes) the overview files and writes summary.csv:
  cv_overview_phase1_baseline.csv          Phase 1 baseline, no time steps
  cv_overview_phase2_drift.csv             Phase 2, vanilla CEM made at step 1
  cv_overview_phase2_temporal_step{t}.csv  Phase 2, vanilla CEM vs the temporal
                                           ensemble term, made at step t
Columns that do not apply to a run stay blank. The std over the folds and the
per-fold rows are in the source files.

gain_vs_vanilla_<direction>: % still valid on M_7 of the method minus that of
vanilla CEM made at the same step in the same scenario, in percentage points
(blank for the vanilla rows and for Phase 1 / step 1).
For readability, one name differs from the source files (user decision):
A_no_drift -> A_No_label_Drift.
"""

import os

import pandas as pd

from cem_prototype import CSV_FLOAT_FORMAT

GEN_STEPS = (2, 4, 6)  # as in drift_cf_temporal.py
DIRECTIONS = ("mal_to_ben", "ben_to_mal")
RENAME = {"scenario": {"A_no_drift": "A_No_label_Drift"}}
COLUMNS = [
    "phase", "scenario", "gen_step", "method",
    "n_found", "accuracy", "malignant_recall",
    "mean_proximity_l2", "mean_sparsity", "mean_plausibility",
    "pct_valid_step7",
    "n_found_mal_to_ben", "pct_valid_step7_mal_to_ben", "gain_vs_vanilla_mal_to_ben",
    "n_found_ben_to_mal", "pct_valid_step7_ben_to_mal", "gain_vs_vanilla_ben_to_mal",
]


def mean_rows(path, **labels):
    table = pd.read_csv(path, dtype={"fold": str})
    return table[table["fold"] == "mean"].assign(**labels)


if __name__ == "__main__":
    parts = [
        mean_rows("cv_overview_phase1_baseline.csv", phase="1_baseline", scenario="", method="vanilla"),
        mean_rows("cv_overview_phase2_drift.csv", phase="2_drift", gen_step=1, method="vanilla"),
    ]
    for t in GEN_STEPS:
        path = f"cv_overview_phase2_temporal_step{t}.csv"
        if os.path.exists(path):
            parts.append(mean_rows(path, phase="2_temporal", gen_step=t))

    phase1, rest = parts[0], pd.concat(parts[1:])
    rest = rest.sort_values(["scenario", "gen_step"], kind="stable")  # methods keep their file order

    # gain over vanilla made at the same step, in the same scenario (round 1 rows only)
    vanilla = rest[(rest["phase"] == "2_temporal") & (rest["method"] == "vanilla")]
    for name in DIRECTIONS:
        col = f"pct_valid_step7_{name}"
        reference = rest.merge(vanilla[["scenario", "gen_step", col]], on=["scenario", "gen_step"],
                               how="left", suffixes=("", "_vanilla"))[f"{col}_vanilla"]
        gain = rest[col].to_numpy() - reference.to_numpy()
        is_method = (rest["phase"] == "2_temporal") & (rest["method"] != "vanilla")
        rest[f"gain_vs_vanilla_{name}"] = pd.Series(gain, index=rest.index).where(is_method)

    summary = pd.concat([phase1, rest]).reindex(columns=COLUMNS).replace(RENAME)
    summary["gen_step"] = summary["gen_step"].astype("Int64")
    summary.to_csv("summary.csv", index=False, float_format=CSV_FLOAT_FORMAT)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaved: summary.csv ({len(summary)} rows)")
