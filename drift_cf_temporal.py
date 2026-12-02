"""
Phase 2, step 3: the temporal ensemble term (round 1).

Vanilla CEM only asks the CURRENT model M_t to flip. With the new term the
counterfactual must also flip the weighted average of all models available
at step t (M_1..M_t), written in logits:

    L = c*f_kappa + beta*L1 + L2 + gamma*AE  +  lam * max(g_avg(x0 + delta), 0)

    g_k(x)   = logit_k(t0) - logit_k(other)   (> 0: model k still says t0)
    g_avg(x) = sum_k w_k * g_k(x),  w_k proportional to rho^(t - k)
               rho = 1 (the only setting used): plain average of M_1..M_t.
               Other weightings that were tried are in the documentation.
    lam      = c: f_kappa is in logits too (option c, doc 4.8), so the new
               term pushes exactly as hard as the existing validity term

For every fold, both scenarios and the generation steps 2, 4 and 6:
  1. Build M_1..M_7 exactly as in drift_simulation.py.
  2. At step t, explain M_t: one counterfactual per test row, with an
     autoencoder trained on chunks 1..t (only the data that exists at step t),
     once with vanilla CEM and once with the new term.
  3. Check every counterfactual found on the later models M_{t+1}..M_7.

Full reasoning in THESIS_documentation.txt, Chapter 4.
Outputs:
  drift_cf_temporal_results.csv                one row per (scenario, step, method, fold, test row)
  cv_overview_phase2_temporal_step{2,4,6}.csv  per generation step: per fold + mean/std per
                                               scenario and method; the columns of
                                               cv_overview_phase2_drift.csv plus `method`,
                                               without avg_n_still_valid / avg_n_invalid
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
from drift_cf_experiment import (
    DIRECTION_COUNT_COLS, DIRECTIONS, SUMMARY_ONLY_COLS, VALID_COLS, fold_overview,
)
from drift_simulation import (
    N_TIME_STEPS, SCENARIOS, _to_tensor, make_time_chunks, train_time_step_models,
)

GEN_STEPS = (2, 4, 6)
LAM = 150.0  # = c, see the module docstring
# method name -> rho; temporal_mean = rho 1, the plain average (user decisions, doc 4.9)
METHODS = {"vanilla": None, "temporal_mean": 1.0}
# not written to the temporal overview files (user decision, doc 4.9)
DROPPED_OVERVIEW_COLS = ["avg_n_still_valid", "avg_n_invalid"]


class TemporalEnsembleTerm:
    """lam * max(g_avg(x), 0), for find_counterfactual(..., drift_term=...)."""

    def __init__(self, models, t0, rho, lam=LAM):
        t = len(models)
        w = [rho ** (t - k) for k in range(1, t + 1)]  # newest model: rho^0 = 1
        self.weights = torch.tensor(w) / sum(w)  # rho = 1: 1/t each, a plain average
        self.models = list(models)
        self.t0, self.lam = t0, lam

    def gap(self, x):
        """Weighted average over the models of logit(t0) - logit(other).
        > 0: on average the models still predict t0."""
        logits = torch.stack([m(x.unsqueeze(0)).squeeze(0) for m in self.models])
        return torch.sum(self.weights * (logits[:, self.t0] - logits[:, 1 - self.t0]))

    def loss(self, x):
        return self.lam * torch.clamp(self.gap(x), min=0.0)

    def satisfied(self, x):
        if self.lam == 0:  # weight 0 must be vanilla CEM, so no extra criterion
            return True
        with torch.no_grad():
            return self.gap(x).item() < 0


def run_job(job):
    """All test rows of one (scenario, fold, generation step, method). Seeds
    are set inside, so the result does not depend on the job order."""
    scenario, fold_no, t, method = job
    torch.set_num_threads(1)

    X, y, _ = load_raw_data()
    train_idx, test_idx = make_folds(y)[fold_no - 1]
    chunks = make_time_chunks(train_idx, y, scenario)
    scaler = StandardScaler().fit(X[chunks[0]])  # chunk 1 only, then fixed
    models = train_time_step_models(X, y, chunks, scaler)
    torch.manual_seed(0)
    ae = train_autoencoder(_to_tensor(scaler, X[np.concatenate(chunks[:t])]), X.shape[1])
    for net in [*models, ae]:  # only delta is optimised; same result, faster
        net.requires_grad_(False)

    clf, rho = models[t - 1], METHODS[method]
    X_test = _to_tensor(scaler, X[test_idx])
    with torch.no_grad():
        preds = clf(X_test).argmax(1)

    records = []
    for idx in range(len(test_idx)):
        x0, t0 = X_test[idx], int(preds[idx].item())
        term = None if rho is None else TemporalEnsembleTerm(models[:t], t0, rho)
        delta = find_counterfactual(x0, clf, ae, t0, drift_term=term)
        rec = {
            "scenario": scenario, "gen_step": t, "method": method, "fold": fold_no,
            "instance_idx": idx, "true_label": int(y[test_idx][idx]), "predicted_class": t0,
            "found": delta is not None, "new_predicted_class": np.nan,
            "proximity_l2": np.nan, "sparsity_n_features": np.nan,
            "plausibility_ae_mse": np.nan,
            **{col: np.nan for col in VALID_COLS},  # steps <= t stay blank
        }
        if delta is not None:  # failed searches stay NaN, never 0
            x_cf = x0 + delta
            with torch.no_grad():
                recon = ae(x_cf.unsqueeze(0)).squeeze(0)
            rec["new_predicted_class"] = _predicted_class(clf, x_cf)
            rec["proximity_l2"] = float(torch.sqrt(torch.sum(delta ** 2)))
            rec["sparsity_n_features"] = int(np.sum(np.abs(delta.numpy()) > CHANGE_THRESHOLD))
            rec["plausibility_ae_mse"] = float(torch.mean((x_cf - recon) ** 2))
            for s in range(t + 1, N_TIME_STEPS + 1):
                rec[f"valid_step{s}"] = float(_predicted_class(models[s - 1], x_cf) != t0)
        records.append(rec)
    return records


def print_results(df):
    """Mean over the folds per step, scenario and method, then the paired view:
    only test rows for which vanilla AND the method found a counterfactual."""
    found = df[df["found"]]
    keys = ["gen_step", "scenario", "method"]
    per_fold = pd.concat([
        df.groupby(keys + ["fold"], sort=False)["found"].mean().rename("success"),
        found.groupby(keys + ["fold"], sort=False).agg(
            l2=("proximity_l2", "mean"), sparsity=("sparsity_n_features", "mean"),
            plausibility=("plausibility_ae_mse", "mean")),
        *[found[found["predicted_class"] == t0].groupby(keys + ["fold"], sort=False)
          [f"valid_step{N_TIME_STEPS}"].mean().mul(100).rename(f"valid7_{name}")
          for name, t0 in DIRECTIONS.items()],
    ], axis=1)
    print("\n" + "=" * 70)
    print("MEAN OVER THE FOLDS (all counterfactuals found by each method)")
    print("=" * 70)
    print(per_fold.groupby(keys, sort=False).mean().to_string(float_format=lambda v: f"{v:.3f}"))

    ids = ["scenario", "gen_step", "fold", "instance_idx"]
    v7 = f"valid_step{N_TIME_STEPS}"
    pairs = [("vanilla", m) for m in list(METHODS)[1:]]
    rows = []
    for ref, method in pairs:
        pair = found[found["method"] == ref].merge(found[found["method"] == method], on=ids,
                                                   suffixes=("_r", "_m"))
        for (t, scenario, fold), part in pair.groupby(["gen_step", "scenario", "fold"]):
            for name, t0 in DIRECTIONS.items():
                d = part[part["predicted_class_r"] == t0]
                rows.append({"gen_step": t, "scenario": scenario, "reference": ref,
                             "method": method, "direction": name, "n_pairs": len(d),
                             "ref_valid7": 100 * d[f"{v7}_r"].mean(),
                             "method_valid7": 100 * d[f"{v7}_m"].mean(),
                             "l2_ratio": d["proximity_l2_m"].mean() / d["proximity_l2_r"].mean()})
    paired = pd.DataFrame(rows).groupby(
        ["gen_step", "scenario", "reference", "method", "direction"], sort=False).mean()
    print("\n" + "=" * 70)
    print("PAIRED: same test rows, found by the reference and by the method (mean over folds)")
    print("=" * 70)
    print(paired.to_string(float_format=lambda v: f"{v:.2f}"))


def main():
    # longest jobs (late steps, new term) first, so the pool stays busy
    jobs = [(scenario, fold_no, t, method)
            for t in sorted(GEN_STEPS, reverse=True) for method in reversed(METHODS)
            for scenario in SCENARIOS for fold_no in range(1, N_FOLDS + 1)]
    records = []
    with ProcessPoolExecutor() as pool:  # the jobs are independent, so run them side by side
        for job, job_records in zip(jobs, pool.map(run_job, jobs)):
            records += job_records
            print(f"Done: {job[0]}, fold {job[1]}, step {job[2]}, {job[3]}", flush=True)

    save_outputs(pd.DataFrame.from_records(records))


def save_outputs(df):
    """Sort the per-row records, write the results file and one overview per
    generation step, then print the comparison."""
    df["method"] = pd.Categorical(df["method"], categories=list(METHODS))
    df = df.sort_values(["scenario", "gen_step", "method", "fold", "instance_idx"],
                        kind="stable", ignore_index=True)
    df["method"] = df["method"].astype(str)
    int_cols = ["new_predicted_class", "sparsity_n_features"] + VALID_COLS
    out_path = "drift_cf_temporal_results.csv"
    df.astype({col: "Int64" for col in int_cols}).to_csv(out_path, index=False, float_format=CSV_FLOAT_FORMAT)
    print(f"\nSaved: {out_path} ({len(df)} rows x {df.shape[1]} columns)")

    for t in GEN_STEPS:
        future = range(t + 1, N_TIME_STEPS + 1)
        per_fold = pd.concat([
            fold_overview(df[(df["gen_step"] == t) & (df["method"] == m)], future_steps=future)
            .assign(method=m) for m in METHODS
        ]).sort_values("scenario", kind="stable").drop(columns=DROPPED_OVERVIEW_COLS)
        overview_path = f"cv_overview_phase2_temporal_step{t}.csv"
        overview = save_cv_overview(per_fold, overview_path,
                                    summary_only=[c for c in SUMMARY_ONLY_COLS
                                                  if c not in DROPPED_OVERVIEW_COLS],
                                    summarized_counts=["n_found"] + DIRECTION_COUNT_COLS,
                                    group_cols=("scenario", "method"))
        print(f"Saved: {overview_path} ({len(overview)} rows)")
    print_results(df)


if __name__ == "__main__":
    main()
