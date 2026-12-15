"""
Phase 2, measurement before round 2: how far past the border do the
counterfactuals land, vanilla vs temporal_mean? (THESIS_documentation.txt 4.11)

Re-runs drift_cf_temporal.run_job unchanged for every (scenario, fold, step,
method) and measures each counterfactual it finds. Two small wrappers only
look at what run_job does, they do not change it:
  - train_time_step_models is wrapped to keep M1..M7
  - find_counterfactual is wrapped to measure every counterfactual it returns
So the counterfactuals are exactly those of drift_cf_temporal_results.csv.

Measured for each counterfactual x_cf = x0 + delta, all on the logits:
  margin_today = logit(new class) - logit(t0) of today's model Mt at x_cf
                 (0 = on the border, > 0 = past it; the same unit as kappa)
  margin_jury  = the same for the average of M1..Mt (> 0 = jury convinced)
  share_past   = share of delta that lies beyond Mt's border, along the
                 straight line from x0 to x_cf (found by bisection)
  dist_past    = share_past * ||delta||, in L2 units

Output: margins.csv, one row per (scenario, gen_step, method, fold, test row):
the columns of drift_cf_temporal_results.csv plus the four above.
Run time: about 65 min with 8 workers (PYTHON_CPU_COUNT=8). Resumable:
finished jobs are kept in margin_parts/ and skipped after a restart; the
folder is deleted once margins.csv is written.
"""

import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import torch

import drift_cf_temporal as dct
from cem_prototype import CSV_FLOAT_FORMAT, N_FOLDS
from drift_cf_experiment import VALID_COLS
from drift_simulation import SCENARIOS

MARGIN_COLS = ["margin_today", "margin_jury", "share_past", "dist_past"]
PARTS_DIR = "margin_parts"
OUT_PATH = "margins.csv"

_train_models, _find_cf = dct.train_time_step_models, dct.find_counterfactual
_state = {"models": None, "t": None, "rows": []}


def _keep_models(*args, **kwargs):
    """train_time_step_models, unchanged, but remembers M1..M7."""
    _state["models"] = _train_models(*args, **kwargs)
    return _state["models"]


def _gap(model, x, t0):
    """logit(t0) - logit(other): > 0 means the model still says t0."""
    z = model(x.unsqueeze(0)).squeeze(0)
    return float(z[t0] - z[1 - t0])


def _measure(x0, clf, ae, t0, drift_term=None, **kwargs):
    """find_counterfactual, unchanged, plus the measurement of its result."""
    delta = _find_cf(x0, clf, ae, t0, drift_term=drift_term, **kwargs)
    row = dict.fromkeys(MARGIN_COLS, float("nan"))  # failed search: blank, never 0
    if delta is not None:
        with torch.no_grad():
            x_cf = x0 + delta
            jury = _state["models"][:_state["t"]]
            lo, hi = 0.0, 1.0  # Mt still says t0 at x0 (s = 0), no longer at x_cf (s = 1)
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if _gap(clf, x0 + mid * delta, t0) > 0 else (lo, mid)
            row = {
                "margin_today": -_gap(clf, x_cf, t0),
                "margin_jury": -sum(_gap(m, x_cf, t0) for m in jury) / len(jury),
                "share_past": 1 - hi,
                "dist_past": (1 - hi) * float(torch.sqrt(torch.sum(delta ** 2))),
            }
    _state["rows"].append(row)
    return delta


dct.train_time_step_models = _keep_models
dct.find_counterfactual = _measure


def measure_job(job):
    """drift_cf_temporal.run_job for one job, plus the margin columns."""
    _state["rows"], _state["t"] = [], job[2]
    records = dct.run_job(job)
    return [{**rec, **row} for rec, row in zip(records, _state["rows"], strict=True)]


def part_path(job):
    return os.path.join(PARTS_DIR, "{}_fold{}_step{}_{}.csv".format(*job))


def save_margins(df):
    """Same row order and number format as drift_cf_temporal_results.csv."""
    df["method"] = pd.Categorical(df["method"], categories=list(dct.METHODS))
    df = df.sort_values(["scenario", "gen_step", "method", "fold", "instance_idx"],
                        kind="stable", ignore_index=True)
    df["method"] = df["method"].astype(str)
    int_cols = ["new_predicted_class", "sparsity_n_features"] + VALID_COLS
    df.astype({col: "Int64" for col in int_cols}).to_csv(OUT_PATH, index=False,
                                                         float_format=CSV_FLOAT_FORMAT)
    return df


def print_summary(df):
    """Mean per method, and what temporal_mean adds on the same patients."""
    print(df.groupby("method", sort=False)[MARGIN_COLS + ["proximity_l2"]].mean()
          .to_string(float_format=lambda v: f"{v:.3f}"))
    keys = ["scenario", "gen_step", "fold", "instance_idx"]
    pair = df[df["method"] == "vanilla"].merge(df[df["method"] == "temporal_mean"], on=keys,
                                               suffixes=("_v", "_m"))
    added = pair["margin_today_m"] - pair["margin_today_v"]
    print(f"\nAdded past today's border by temporal_mean: mean {added.mean():.3f}, "
          f"median {added.median():.3f} logits")


def main():
    os.makedirs(PARTS_DIR, exist_ok=True)
    jobs = [(scenario, fold_no, t, method)
            for t in sorted(dct.GEN_STEPS, reverse=True) for method in reversed(dct.METHODS)
            for scenario in SCENARIOS for fold_no in range(1, N_FOLDS + 1)]
    todo = [job for job in jobs if not os.path.exists(part_path(job))]
    print(f"{len(jobs) - len(todo)} of {len(jobs)} jobs already done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor() as pool:  # the jobs are independent, so run them side by side
        futures = {pool.submit(measure_job, job): job for job in todo}
        for future in as_completed(futures):
            job = futures[future]
            pd.DataFrame(future.result()).to_csv(part_path(job), index=False)  # full precision
            print(f"Done: {job[0]}, fold {job[1]}, step {job[2]}, {job[3]}", flush=True)

    df = save_margins(pd.concat([pd.read_csv(part_path(job)) for job in jobs], ignore_index=True))
    shutil.rmtree(PARTS_DIR)
    print(f"\nSaved: {OUT_PATH} ({len(df)} rows x {df.shape[1]} columns)")
    print_summary(df)


if __name__ == "__main__":
    main()
