"""
Phase 2, step 2: do counterfactuals stay valid when the model is retrained?

Vanilla CEM, unchanged (find_counterfactual from cem_prototype.py). For every
fold and both scenarios of drift_simulation.py:
  1. Build the 7 time-step models M_1..M_7 exactly as in drift_simulation.py.
  2. Create one counterfactual per test row with M_1 and an autoencoder
     trained on chunk 1 (only the data that exists at step 1). Chunk 1 is
     shared, so these are identical in A and B.
  3. Check every counterfactual found on M_2..M_7: it is still valid on a
     model if that model does not predict the original class.

Full reasoning in THESIS_documentation.txt, Chapter 4.
Outputs:
  drift_cf_results.csv          one row per (scenario, fold, test row)
  cv_overview_phase2_drift.csv  per fold + mean/std: the columns of
                                cv_overview_phase1_baseline.csv, then the
                                percentage still valid on each later model
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from cem_prototype import (
    CHANGE_THRESHOLD, CSV_FLOAT_FORMAT, N_FOLDS, _predicted_class, find_counterfactual,
    load_raw_data, make_folds, save_cv_overview, train_autoencoder,
)
from drift_simulation import (
    MALIGNANT, N_TIME_STEPS, SCENARIOS, _to_tensor, make_time_chunks, train_time_step_models,
)

FUTURE_STEPS = list(range(2, N_TIME_STEPS + 1))
VALID_COLS = [f"valid_step{s}" for s in FUTURE_STEPS]
RUN_LABEL = "phase2_drift"
SUMMARY_ONLY_COLS = [  # filled in the mean and std rows only
    "avg_n_still_valid", "avg_n_invalid", "avg_pct_still_valid",
]
# Direction of the flip, named after t0 = M_1's prediction (the class the patient is moved away from)
DIRECTIONS = {"mal_to_ben": MALIGNANT, "ben_to_mal": 1 - MALIGNANT}
DIRECTION_COUNT_COLS = [f"n_found_{name}" for name in DIRECTIONS]


def run_fold_scenario(job):
    """All test rows of one (scenario, fold). Seeds are set inside, so the
    result does not depend on which job runs first or where."""
    scenario, fold_no = job
    torch.set_num_threads(1)

    X, y, _ = load_raw_data()
    train_idx, test_idx = make_folds(y)[fold_no - 1]
    chunks = make_time_chunks(train_idx, y, scenario)
    scaler = StandardScaler().fit(X[chunks[0]])  # chunk 1 only, then fixed
    models = train_time_step_models(X, y, chunks, scaler)
    torch.manual_seed(0)
    ae = train_autoencoder(_to_tensor(scaler, X[chunks[0]]), X.shape[1])

    clf = models[0]
    X_test = _to_tensor(scaler, X[test_idx])
    with torch.no_grad():
        preds = clf(X_test).argmax(1)

    records = []
    for idx in range(len(test_idx)):
        x0, t0 = X_test[idx], int(preds[idx].item())
        delta = find_counterfactual(x0, clf, ae, t0)
        rec = {
            "scenario": scenario, "fold": fold_no, "instance_idx": idx,
            "true_label": int(y[test_idx][idx]), "predicted_class": t0,
            "found": delta is not None, "new_predicted_class": np.nan,
            "proximity_l2": np.nan, "sparsity_n_features": np.nan,
            "plausibility_ae_mse": np.nan,
            **{col: np.nan for col in VALID_COLS},
        }
        if delta is not None:  # failed searches stay NaN, never 0
            x_cf = x0 + delta
            with torch.no_grad():
                recon = ae(x_cf.unsqueeze(0)).squeeze(0)
            rec["new_predicted_class"] = _predicted_class(clf, x_cf)
            rec["proximity_l2"] = float(torch.sqrt(torch.sum(delta ** 2)))
            rec["sparsity_n_features"] = int(np.sum(np.abs(delta.numpy()) > CHANGE_THRESHOLD))
            rec["plausibility_ae_mse"] = float(torch.mean((x_cf - recon) ** 2))
            valid = [float(_predicted_class(models[s - 1], x_cf) != t0) for s in FUTURE_STEPS]
            rec.update(zip(VALID_COLS, valid))
        records.append(rec)
    return records


def print_results(df):
    """Per fold, then mean and std over the folds. Distance-style averages
    and validity are over successful searches only."""
    fmt = lambda v: f"{v:.3f}"
    keys = ["scenario", "fold"]
    # future_validity: share of the later models on which a counterfactual is still valid
    found = df[df["found"]].assign(future_validity=lambda d: d[VALID_COLS].mean(axis=1))
    per_fold = pd.concat([
        df.groupby(keys).agg(n_test=("found", "size"), search_success_rate=("found", "mean")),
        found.groupby(keys).agg(
            n_found=("found", "size"),
            mean_proximity_l2=("proximity_l2", "mean"),
            mean_sparsity=("sparsity_n_features", "mean"),
            mean_plausibility=("plausibility_ae_mse", "mean"),
            mean_future_validity=("future_validity", "mean"),
            share_valid_all_future=("future_validity", lambda s: (s == 1.0).mean()),
        ),
        found.groupby(keys)[VALID_COLS].mean(),
    ], axis=1)

    for scenario in SCENARIOS:
        part = per_fold.loc[scenario]
        print("\n" + "=" * 70)
        print(f"{scenario}: per fold, then mean and std over the {N_FOLDS} folds")
        print("=" * 70)
        print(part.to_string(float_format=fmt))
        print("-" * 70)
        print(part.drop(columns=["n_test", "n_found"]).agg(["mean", "std"]).to_string(float_format=fmt))

    print("\n" + "=" * 70)
    print("BY DIRECTION OF THE FLIP, pooled over folds")
    print("(predicted_class 0 = malignant -> benign, 1 = benign -> malignant)")
    print("=" * 70)
    print(found.groupby(["scenario", "predicted_class"]).agg(
        n_found=("found", "size"),
        mean_future_validity=("future_validity", "mean"),
        validity_at_step7=(f"valid_step{N_TIME_STEPS}", "mean"),
    ).to_string(float_format=fmt))


def fold_overview(df, future_steps=FUTURE_STEPS):
    """One row per (scenario, fold) for save_cv_overview. accuracy and
    malignant_recall belong to the model being explained (M_1 here).
    `future_steps`: the later models the counterfactuals are checked on
    (drift_cf_temporal.py makes them at a later step, so fewer follow);
    pct_valid_step columns of other steps stay blank."""
    future_cols = [f"valid_step{s}" for s in future_steps]
    rows = []
    for (scenario, fold), part in df.groupby(["scenario", "fold"], sort=False):
        found = part[part["found"]]
        malignant = part[part["true_label"] == MALIGNANT]
        n_still_valid = found[future_cols].sum().mean()  # averaged over the later models
        rows.append({
            "scenario": scenario,
            "fold": fold,
            "n_test": len(part),
            "n_found": len(found),
            "accuracy": (part["predicted_class"] == part["true_label"]).mean(),
            "malignant_recall": (malignant["predicted_class"] == MALIGNANT).mean(),
            "mean_proximity_l2": found["proximity_l2"].mean(),
            "mean_sparsity": found["sparsity_n_features"].mean(),
            "mean_plausibility": found["plausibility_ae_mse"].mean(),
            **{f"pct_valid_step{s}": 100 * found[f"valid_step{s}"].mean() for s in FUTURE_STEPS},
            "avg_n_still_valid": n_still_valid,
            "avg_n_invalid": len(found) - n_still_valid,
            "avg_pct_still_valid": 100 * n_still_valid / len(found),
        })
        for name, t0 in DIRECTIONS.items():
            part_dir = found[found["predicted_class"] == t0]
            rows[-1].update({
                f"n_found_{name}": len(part_dir),
                f"pct_valid_step{N_TIME_STEPS}_{name}": 100 * part_dir[f"valid_step{N_TIME_STEPS}"].mean(),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    jobs = [(scenario, fold_no) for scenario in SCENARIOS for fold_no in range(1, N_FOLDS + 1)]
    records = []
    with ProcessPoolExecutor() as pool:  # the jobs are independent, so run them side by side
        for job, job_records in zip(jobs, pool.map(run_fold_scenario, jobs)):
            records += job_records
            print(f"Done: {job[0]}, fold {job[1]}", flush=True)

    df = pd.DataFrame.from_records(records)
    int_cols = ["new_predicted_class", "sparsity_n_features"] + VALID_COLS
    out_path = "drift_cf_results.csv"
    df.astype({col: "Int64" for col in int_cols}).to_csv(out_path, index=False, float_format=CSV_FLOAT_FORMAT)
    print(f"\nSaved: {out_path} ({len(df)} rows x {df.shape[1]} columns)")
    print_results(df)

    overview_path = f"cv_overview_{RUN_LABEL}.csv"
    overview = save_cv_overview(fold_overview(df), overview_path,
                                summary_only=SUMMARY_ONLY_COLS,
                                summarized_counts=["n_found"] + DIRECTION_COUNT_COLS)
    print(f"\nSaved: {overview_path} ({len(overview)} rows)")
