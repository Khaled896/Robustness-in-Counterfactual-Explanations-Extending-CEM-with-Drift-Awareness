"""
Phase 2, step 1: simulating data drift over time steps.

No counterfactual search happens here yet. This script only builds the
time-step data and the retrained classifiers, and prints how they change,
so the drift simulation can be checked on its own before CEM is run on it.

Setup (decided with the user, full reasoning in THESIS_documentation.txt,
Chapter 4):
  - Same 5 folds as Phase 1 (make_folds). Inside every fold, the TRAINING
    rows are split into N_TIME_STEPS chunks; the fold's test rows stay
    untouched and are later the instances that get explained.
  - A "time step" is one retraining of the classifier, not real time.
    At step t the classifier is trained on chunks 1..t (all data so far,
    cumulative). It is NOT a new network: it starts from the weights of the
    step t-1 model and continues training (warm start), so the model keeps
    what it learned before.
  - Two scenarios, built by the same code and differing only in the planned
    malignant share per chunk:
      A_no_drift    -- every chunk has the fold's overall malignant share
                       (control: only the amount of data grows)
      B_label_drift -- malignant share rises along a convex (roughly
                       exponential) curve, LABEL_SHARES_B: slowly at first,
                       steeply in the last chunks. Within a class, rows are
                       assigned at random, so P(x | y) stays the same and
                       only P(y) drifts.
  - No class balancing for the time-step models: oversampling to 50/50
    would cancel the label drift being simulated.
  - The scaler is fitted on chunk 1 only (the data available at the first
    step) and kept fixed for every later step and for the test rows, so all
    models of a fold share one input space.
  - torch seed 0 before the step-1 model, so its initial weights are the
    same in every fold and scenario. Later steps take no new random weights.
"""

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, recall_score
from sklearn.preprocessing import StandardScaler

from cem_prototype import load_raw_data, make_folds, train_classifier

N_TIME_STEPS = 7
# Planned malignant share of chunks 1..7 in scenario B. Convex instead of the
# earlier linear 15% -> 60%; it averages 37.4%, the dataset's own share, so
# every training row is still used exactly once.
LABEL_SHARES_B = (0.10, 0.12, 0.16, 0.24, 0.40, 0.70, 0.90)
SCENARIOS = ("A_no_drift", "B_label_drift")
MALIGNANT = 0

 
def malignant_schedule(chunk_sizes, n_malignant, scenario):
    """Number of malignant rows in every chunk. The planned shares are
    rescaled so the counts add up to exactly the fold's malignant training
    rows (no row is invented or dropped); rounding uses largest remainders."""
    sizes = np.asarray(chunk_sizes)
    if scenario == "A_no_drift":
        shares = np.full(len(sizes), n_malignant / sizes.sum())
    else:
        shares = np.asarray(LABEL_SHARES_B)
    raw = shares * sizes
    raw = raw * n_malignant / raw.sum()
    counts = np.floor(raw).astype(int)
    for i in np.argsort(raw - counts)[::-1][: n_malignant - counts.sum()]:
        counts[i] += 1
    assert counts.sum() == n_malignant and np.all(counts <= sizes)
    return counts


def make_time_chunks(train_idx, y, scenario, n_steps=N_TIME_STEPS, seed=0):
    """Split one fold's training rows into `n_steps` disjoint chunks of
    (nearly) equal size, following the scenario's malignant schedule.
    Returns a list of row-index arrays, chunk 1 first."""
    rng = np.random.RandomState(seed)
    mal = rng.permutation(train_idx[y[train_idx] == MALIGNANT])
    ben = rng.permutation(train_idx[y[train_idx] != MALIGNANT])
    sizes = [len(part) for part in np.array_split(np.arange(len(train_idx)), n_steps)]
    n_mal = malignant_schedule(sizes, len(mal), scenario)

    chunks, m_pos, b_pos = [], 0, 0
    for size, m in zip(sizes, n_mal):
        b = size - m
        chunks.append(np.concatenate([mal[m_pos:m_pos + m], ben[b_pos:b_pos + b]]))
        m_pos, b_pos = m_pos + m, b_pos + b
    assert m_pos == len(mal) and b_pos == len(ben)  # every training row used exactly once
    return chunks


def _to_tensor(scaler, X_rows):
    return torch.tensor(scaler.transform(X_rows), dtype=torch.float32)


def train_time_step_models(X, y, chunks, scaler):
    """One classifier per time step, trained on chunks 1..t without class
    balancing. Step 1 is a new network; every later step starts from a copy
    of the previous step's model and continues training on all data so far
    (the copy keeps each step's model unchanged in the returned list)."""
    models = []
    torch.manual_seed(0)
    for t in range(len(chunks)):
        idx = np.concatenate(chunks[: t + 1])
        previous = copy.deepcopy(models[-1]) if models else None
        models.append(train_classifier(
            _to_tensor(scaler, X[idx]), torch.tensor(y[idx], dtype=torch.long), X.shape[1],
            clf=previous,
        ))
    return models


def describe_time_steps(fold_no, scenario, chunks, models, X_test, y_test, y):
    """Per time step: the data the model saw, and how the model behaves on
    the fold's (unchanged) test rows. Returns one record per step."""
    records, prev_preds, n_seen, mal_seen = [], None, 0, 0
    for t, (chunk, clf) in enumerate(zip(chunks, models), start=1):
        n_seen += len(chunk)
        mal_seen += int(np.sum(y[chunk] == MALIGNANT))
        with torch.no_grad():
            probs = torch.softmax(clf(X_test), dim=1).numpy()
        preds = probs.argmax(1)
        records.append({
            "fold": fold_no,
            "scenario": scenario,
            "step": t,
            "chunk_malignant_share": float(np.mean(y[chunk] == MALIGNANT)),
            "rows_seen": n_seen,
            "seen_malignant_share": mal_seen / n_seen,
            "test_accuracy": accuracy_score(y_test, preds),
            "test_malignant_recall": recall_score(y_test, preds, pos_label=MALIGNANT),
            "test_benign_recall": recall_score(y_test, preds, pos_label=1 - MALIGNANT),
            "test_predicted_malignant_share": float(np.mean(preds == MALIGNANT)),
            "test_preds_changed_vs_prev": (
                np.nan if prev_preds is None else float(np.mean(preds != prev_preds))
            ),
        })
        prev_preds = preds
    return records


if __name__ == "__main__":
    X, y, _ = load_raw_data()
    folds = make_folds(y)

    records = []
    for fold_no, (train_idx, test_idx) in enumerate(folds, start=1):
        for scenario in SCENARIOS:
            chunks = make_time_chunks(train_idx, y, scenario)
            scaler = StandardScaler().fit(X[chunks[0]])  # chunk 1 only, then fixed
            models = train_time_step_models(X, y, chunks, scaler)
            records += describe_time_steps(
                fold_no, scenario, chunks, models, _to_tensor(scaler, X[test_idx]), y[test_idx], y
            )
        print(f"Fold {fold_no} / {len(folds)} done.", flush=True)

    df = pd.DataFrame.from_records(records)
    pd.set_option("display.width", 250)
    shown = ["step", "rows_seen", "chunk_malignant_share", "seen_malignant_share", "test_accuracy",
             "test_malignant_recall", "test_benign_recall",
             "test_predicted_malignant_share", "test_preds_changed_vs_prev"]
    for (fold_no, scenario), part in df.groupby(["fold", "scenario"]):
        print(f"\nFOLD {fold_no}, scenario {scenario}")
        print(part[shown].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n" + "=" * 70)
    print(f"MEAN OVER THE {len(folds)} FOLDS, per scenario and time step")
    print("=" * 70)
    mean_df = df.groupby(["scenario", "step"])[shown[1:]].mean()
    print(mean_df.to_string(float_format=lambda v: f"{v:.3f}"))

    out_path = "drift_time_steps_overview.csv"
    df.to_csv(out_path, index=False, float_format="%.5f")
    print(f"\nSaved: {out_path} ({len(df)} rows = {len(folds)} folds x {len(SCENARIOS)} scenarios "
          f"x {N_TIME_STEPS} steps)")
