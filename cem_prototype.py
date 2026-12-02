"""
A from-scratch, minimal reimplementation of CEM (Dhurandhar et al., 2018)
"Explanations based on the Missing: Towards Contrastive Explanations with
Pertinent Negatives" -- built to be extended later with a drift-robustness
term, which is why the loss is written as clearly separable pieces.

Dataset: sklearn's built-in Breast Cancer Wisconsin dataset. Real, tabular,
binary classification (malignant=0 / benign=1) -- a stand-in for a real
"decision" dataset (like credit approval) until the thesis dataset is
finalised. No download needed, no synthetic data involved at this stage.

Objective being minimized (the "pertinent negative" search), matching the
paper's structure:

    L(delta) = c * f_kappa(x, delta)      <- validity term
             + beta * ||delta||_1         <- sparsity term
             + ||delta||_2^2              <- proximity term
             + gamma * ||AE(x+delta) - (x+delta)||_2^2   <- plausibility term

    f_kappa(x, delta) = max( z_t0(x+delta) - max_{i != t0} z_i(x+delta), -kappa )

    z = the classifier's logits (the scores before softmax), as in the paper.
    Earlier versions used softmax probabilities here; their gradient is almost
    zero for rows the model is very sure about, so most searches failed
    (THESIS_documentation.txt, 4.8).

Optimization: plain Adam on the *entire* combined loss (all four terms
together), which is a common, simpler stand-in for the paper's FISTA
procedure. FISTA handles the non-smooth L1 term with an explicit proximal
(soft-thresholding) step; Adam-on-the-combined-loss instead relies on
gradient descent to shrink small components -- less exact, much easier to
reason about and debug, and adequate for a first working prototype.

Because Adam alone only shrinks components, it rarely zeroes them out
completely. To get an actually sparse result, we add a simple, honest
post-processing step after optimization: greedily try setting the smallest
remaining changes to exactly zero, one at a time, keeping each zero only if
the counterfactual is still valid (the prediction still flips). This is a
standard, easy-to-verify trick used in many practical CE implementations.

NOTE ON THIS DATASET: several of the 30 breast-cancer features are close to
redundant (radius, perimeter, and area all measure almost the same thing,
each reported as mean/error/worst). Under that kind of correlation, L1
penalties are well known to spread the change across the whole correlated
group instead of picking one representative feature -- this is a real,
documented property of L1 regularization (not a bug), and it means the
counterfactuals found here may still involve a moderate number of features
rather than just one or two. Datasets with less redundant features (credit
or income data, for instance) typically show cleaner sparsity.

THE DRIFT TERM (Phase 2):
  `find_counterfactual(..., drift_term=...)` adds an optional penalty to
  `total_loss` and an extra validity criterion to the best-delta selection
  and the pruning. The default (None) is vanilla CEM, unchanged. The term
  itself lives in drift_cf_temporal.py.

EVALUATION METHODOLOGY ADDITIONS (class balance, metrics, resampling, full
test-set run): full reasoning is in THESIS_documentation.txt, Chapter 3. In
short: (1) class balance of the target is printed before/after resampling
so imbalance is never silently hidden; (2) oversampling to balance classes
is applied to the TRAINING split only, never the test split; (3)
precision/recall/F1/support (sklearn's precision_recall_fscore_support) are
reported alongside accuracy; (4) n_iter is a hard cap and the *only*
stopping criterion in `find_counterfactual` -- a failed search (delta is
None) has its proximity/sparsity/plausibility excluded, not zeroed, from
aggregate statistics.

5-FOLD CROSS-VALIDATION (everything below is done once PER FOLD):
  The 569 rows are split into 5 disjoint, stratified test folds. Fold 1 is
  exactly the original 80/20 hold-out test split (so its results equal the
  earlier single-split run); folds 2-5 split the remaining 80% into four
  stratified chunks. For each fold the scaler, the class balancing, the
  classifier and the autoencoder are fitted on that fold's TRAINING rows
  only, and the counterfactual search runs on that fold's held-out rows.

FULL TEST-SET RUN OUTPUT (one CSV per fold, counterfactual_results_fold<k>.csv):
  One row per test instance (all of them, found or not): summary columns
  followed by `<feature> | current`, `<feature> | required` and
  `<feature> | difference` for every feature. Features that did not change,
  and every feature of a failed search, are blank (never 0).
"""

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

torch.manual_seed(0)
np.random.seed(0)

# A feature counts as "changed" in a counterfactual if |delta| (in
# STANDARDIZED units, i.e. standard deviations) is larger than this. 1e-6 is
# just a floating-point "is it really non-zero" tolerance, not a domain
# decision -- _greedy_prune() already sets removable features to exactly 0.0.
CHANGE_THRESHOLD = 1e-6


# 1. Data
# later use datasets German Credit, HELOC, or Adult yourself

N_FOLDS = 5

# Number format of every CSV file the project writes: calculated values with
# 3 decimals; whole numbers (folds, counts, indices, 0/1 flags) stay whole
# because they are stored as integers (user decision, documentation 4.9.4).
CSV_FLOAT_FORMAT = "%.3f"

# Label for THIS run, used only in the filename of the saved cross-validation
# overview (see print_cv_overview). Change this before running a different
# version of the method (e.g. after adding the drift term) so the new
# overview file does not overwrite the old one -- the two files can then be
# compared directly for a before/after comparison.
RUN_LABEL = "phase1_baseline"


def load_raw_data():
    data = load_breast_cancer()
    return data.data, data.target, data.feature_names  # y: 0 = malignant, 1 = benign


def make_folds(y, n_folds=N_FOLDS, seed=0):
    """Stratified partition of ALL rows into `n_folds` disjoint test folds.
    Fold 1 is the original 80/20 hold-out split (same random_state, same row
    order); folds 2..n split the remaining rows into n-1 stratified chunks.
    Returns a list of (train_idx, test_idx), one entry per fold."""
    idx = np.arange(len(y))
    rest_idx, first_test = train_test_split(
        idx, test_size=1 / n_folds, random_state=seed, stratify=y
    )
    folds = [(rest_idx, first_test)]
    splitter = StratifiedKFold(n_splits=n_folds - 1, shuffle=True, random_state=seed)
    for tr, te in splitter.split(rest_idx, y[rest_idx]):
        folds.append((np.concatenate([rest_idx[tr], first_test]), rest_idx[te]))
    return folds


def scale_split(X, y, train_idx, test_idx):
    """Standardize with mean/std learned from THIS fold's training rows only."""
    scaler = StandardScaler().fit(X[train_idx])
    return (
        torch.tensor(scaler.transform(X[train_idx]), dtype=torch.float32),
        torch.tensor(scaler.transform(X[test_idx]), dtype=torch.float32),
        torch.tensor(y[train_idx], dtype=torch.long),
        torch.tensor(y[test_idx], dtype=torch.long),
        scaler,
    )


def check_class_balance(y, name="dataset", class_names=None):
    """Print class counts/proportions so target imbalance is visible rather
    than silently hidden. Returns the counts as a dict for further use."""
    y_np = y.numpy() if torch.is_tensor(y) else np.asarray(y)
    classes, counts = np.unique(y_np, return_counts=True)
    total = int(counts.sum())
    print(f"\nClass balance in {name} (n={total}):")
    for cls, cnt in zip(classes, counts):
        label = class_names[cls] if class_names else str(cls)
        print(f"  class {cls} ({label:<10}): {cnt:4d}  ({cnt / total:5.1%})")
    ratio = counts.max() / counts.min()
    print(f"  Imbalance ratio (majority:minority): {ratio:.2f} : 1")
    return dict(zip(classes.tolist(), counts.tolist()))


def balance_training_set(X_train, y_train, random_state=0):
    """Randomly oversample the minority class(es) so the TRAINING set has
    equal class counts. Must only ever be called on the training split --
    see THESIS_documentation.txt, Chapter 3, for why the test set must
    never be resampled."""
    X_np, y_np = X_train.numpy(), y_train.numpy()
    classes, counts = np.unique(y_np, return_counts=True)
    majority_count = int(counts.max())

    X_parts, y_parts = [], []
    for cls, cnt in zip(classes, counts):
        X_cls, y_cls = X_np[y_np == cls], y_np[y_np == cls]
        if cnt < majority_count:
            X_cls, y_cls = resample(
                X_cls, y_cls, replace=True, n_samples=majority_count,
                random_state=random_state,
            )
        X_parts.append(X_cls)
        y_parts.append(y_cls)

    X_bal, y_bal = np.vstack(X_parts), np.concatenate(y_parts)
    perm = np.random.RandomState(random_state).permutation(len(y_bal))
    X_bal, y_bal = X_bal[perm], y_bal[perm]

    return (
        torch.tensor(X_bal, dtype=torch.float32),
        torch.tensor(y_bal, dtype=torch.long),
    )


# 2. The classifier being explained

class Classifier(nn.Module):
    def __init__(self, n_features, n_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, n_classes),
        )

    def forward(self, x):
        return self.net(x)  # logits


def train_classifier(X_train, y_train, n_features, epochs=200, lr=1e-3, clf=None):
    # clf=None: a new network (Phase 1). Given a trained clf, training continues from its weights.
    if clf is None:
        clf = Classifier(n_features) #Instantiate neural network
    opt = torch.optim.Adam(clf.parameters(), lr=lr)#Adam optimizer
    loss_fn = nn.CrossEntropyLoss() # Define loss function
    for _ in range(epochs):
        opt.zero_grad() #Clearing out old gradients from the previous iteration
        logits = clf(X_train)#Passes the training data through the model to get predictions
        loss = loss_fn(logits, y_train)
        #Computes the error by comparing the model's predictions (logits) against the ground truth labels
        loss.backward()#backpropagation
        opt.step()#Updates the model parameters
    return clf


def evaluate_classifier_metrics(clf, X, y, class_names):
    """Precision/recall/F1/support per class (via sklearn's
    precision_recall_fscore_support) plus overall accuracy. Reported
    because accuracy alone can hide poor minority-class performance."""
    with torch.no_grad():
        preds = clf(X).argmax(1).numpy()
    y_np = y.numpy()

    labels = sorted(class_names.keys())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_np, preds, labels=labels, zero_division=0
    )
    acc = accuracy_score(y_np, preds)

    print(f"\nClassifier metrics (accuracy = {acc:.3f}):")
    print(f"  {'class':<12}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for i, cls in enumerate(labels):
        print(
            f"  {class_names[cls]:<12}{precision[i]:>10.3f}"
            f"{recall[i]:>10.3f}{f1[i]:>10.3f}{support[i]:>10d}"
        )

    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1, "support": support}


# 3. The autoencoder used for the plausibility term

class AutoEncoder(nn.Module):
    def __init__(self, n_features, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 16), nn.ReLU(),
            nn.Linear(16, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16), nn.ReLU(),
            nn.Linear(16, n_features),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_autoencoder(X_train, n_features, epochs=300, lr=1e-3):
    ae = AutoEncoder(n_features)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        recon = ae(X_train)
        loss = loss_fn(recon, X_train)
        loss.backward()
        opt.step()
    return ae


# 4. CEM's pertinent-negative counterfactual search

def _predicted_class(clf, x):
    with torch.no_grad():
        return int(torch.argmax(clf(x.unsqueeze(0)), dim=1).item())


def _is_valid(clf, x, t0, drift_term=None):
    """A counterfactual is valid if the classifier no longer predicts t0 and,
    when a drift term is used, that term's own criterion holds as well."""
    return _predicted_class(clf, x) != t0 and (drift_term is None or drift_term.satisfied(x))


def find_counterfactual(
    x0, clf, ae, t0, kappa=0.0, c=150.0, beta=1.5, gamma=0.2,
    lr=0.02, n_iter=2500, prune_passes=3, drift_term=None,
):
    """
    Find the smallest, sparsest, most plausible perturbation `delta` to `x0`
    that flips the classifier's prediction away from class `t0`.

    `n_iter` is a hard cap and the only stopping criterion: the loop below
    always runs exactly n_iter steps (no proximity- or loss-based early
    exit), so this function is guaranteed to terminate even when no
    counterfactual exists for `x0`. If none is found by then, it returns
    None -- callers must treat that as a failed search and exclude it from
    any distance-based aggregate statistic, not record it as proximity 0
    

    Returns delta (a tensor), or None if no valid counterfactual was found
    within n_iter iterations.

    drift_term (optional, Phase 2): an object with .loss(x) (a weighted,
    differentiable penalty added to the total loss) and .satisfied(x) (an
    extra validity criterion used in the best-delta selection and in the
    pruning). None (the default) is vanilla CEM, unchanged.
    """
    delta = torch.zeros_like(x0, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=lr)
    best_delta, best_score = None, float("inf")

    for _ in range(n_iter):
        optimizer.zero_grad()
        x_pert = x0 + delta # original data plus the current perturbation. Fed into the classifier each step.
        logits = clf(x_pert.unsqueeze(0)).squeeze(0)  # scores before softmax, as in the CEM paper
        other_idx = [i for i in range(logits.shape[0]) if i != t0]
        other_max = torch.max(logits[other_idx])  # the score of the "competing" class
        f_score = torch.clamp(logits[t0] - other_max, min=-kappa)  # validity term
        # logits[t0] - other_max > 0: the model still predicts t0. Logits, not
        # probabilities, because the softmax gradient vanishes for confident rows (doc 4.8).
        l1_term = torch.sum(torch.abs(delta))  # sparsity term, sum of |change| across all 30 features
        l2_term = torch.sum(delta ** 2)  # proximity term, sum of squared change across all 30 features

        recon = ae(x_pert.unsqueeze(0)).squeeze(0)
        ae_term = torch.sum((x_pert - recon) ** 2)  # plausibility term

        total_loss = c * f_score + beta * l1_term + l2_term + gamma * ae_term
        if drift_term is not None:  # drift-robustness term (Phase 2, drift_cf_temporal.py)
            total_loss = total_loss + drift_term.loss(x_pert)

        total_loss.backward()
        optimizer.step()

        with torch.no_grad():
            if _is_valid(clf, x0 + delta, t0, drift_term):
                objective = beta * torch.sum(torch.abs(delta)).item() + torch.sum(delta ** 2).item()
                if objective < best_score:
                    best_score = objective
                    best_delta = delta.detach().clone()

    if best_delta is None:
        return None

    return _greedy_prune(x0, best_delta, clf, t0, passes=prune_passes, drift_term=drift_term)


def _greedy_prune(x0, delta, clf, t0, passes=3, drift_term=None):
    """Zero out the smallest changes one at a time, keeping each zero only
    if the counterfactual is still valid. Repeats a few passes since
    removing one feature can make another one prunable too."""
    delta = delta.clone()
    for _ in range(passes):
        changed_any = False
        order = torch.argsort(delta.abs())
        for i in order:
            if delta[i].item() == 0.0:
                continue
            trial = delta.clone()
            trial[i] = 0.0
            if _is_valid(clf, x0 + trial, t0, drift_term):
                delta = trial
                changed_any = True
        if not changed_any:
            break
    return delta


# 4b. Full test-set evaluation: one search per test instance, results stored
# in TWO linked tables (joined on `instance_idx`):
#
#   summary_df  -- one row per test instance (found or not, plus the
#                  proximity / sparsity / plausibility numbers)
#   changes_df  -- one row per (instance, changed feature) showing
#                  current / required / difference, exactly like the table
#                  printed for the single-instance demo
#
# Why two tables instead of one very wide one: with 30 features x
# (current, required, difference) a wide table has 90+ columns and is mostly
# zeros, because a counterfactual only changes some of the features. The
# long format only stores features that actually changed, is easy to filter
# or pivot in pandas/Excel, and still reproduces the wide view on demand.
# At the very end of the run combine_into_single_table() merges the two back
# into ONE per-instance table, which is the only file written to disk per fold.

def evaluate_all_instances(X_test, y_test, clf, ae, scaler, feature_names, class_names, **cf_kwargs):
    """
    Run the counterfactual search on every test instance. The class to move
    AWAY from is the classifier's own prediction for that instance (same
    convention as the single-instance demo), so malignant-predicted rows are
    pushed towards benign and benign-predicted rows towards malignant.

    Per the supervisor's rule: if a search hits n_iter without finding a
    valid counterfactual (`find_counterfactual` returns None), that
    instance's proximity / sparsity / plausibility are left as NaN (never 0)
    so they are automatically excluded from any mean/median computed over
    the table, and it contributes NO rows to `changes_df`. Only
    `found=False` records the failure itself.

    Returns (summary_df, changes_df).
    """
    n = X_test.shape[0]
    with torch.no_grad():
        preds = clf(X_test).argmax(1)

    X_test_orig = scaler.inverse_transform(X_test.numpy())

    summary_records, change_records = [], []
    start = time.time()

    for idx in range(n):
        x0 = X_test[idx]
        t0 = int(preds[idx].item())

        delta = find_counterfactual(x0, clf, ae, t0, **cf_kwargs)
        found = delta is not None

        record = {
            "instance_idx": idx,
            "true_label": int(y_test[idx].item()),
            "found": found,
            "new_predicted_class": np.nan,
            "proximity_l2": np.nan,
            "sparsity_n_features": np.nan,
            "plausibility_ae_mse": np.nan,
        }

        if found:
            x_cf = x0 + delta
            record["new_predicted_class"] = _predicted_class(clf, x_cf)
            record["proximity_l2"] = float(torch.sqrt(torch.sum(delta ** 2)))
            with torch.no_grad():
                recon = ae(x_cf.unsqueeze(0)).squeeze(0)
                record["plausibility_ae_mse"] = float(torch.mean((x_cf - recon) ** 2))

            xcf_orig = scaler.inverse_transform(x_cf.detach().numpy().reshape(1, -1))[0]
            delta_np = delta.detach().numpy()
            changed = np.where(np.abs(delta_np) > CHANGE_THRESHOLD)[0]
            record["sparsity_n_features"] = len(changed)

            for i in changed:
                change_records.append({
                    "instance_idx": idx,
                    "feature": feature_names[i],
                    "current": float(X_test_orig[idx][i]),
                    "required": float(xcf_orig[i]),
                    "difference": float(xcf_orig[i] - X_test_orig[idx][i]),
                })

        summary_records.append(record)
        if (idx + 1) % 10 == 0 or (idx + 1) == n:
            print(f"  Processed {idx + 1}/{n} instances "
                  f"({time.time() - start:.0f}s elapsed)...", flush=True)

    summary_df = pd.DataFrame.from_records(summary_records)
    changes_df = pd.DataFrame.from_records(
        change_records,
        columns=["instance_idx", "feature", "current", "required", "difference"],
    )
    return summary_df, changes_df


def combine_into_single_table(summary_df, changes_df, feature_names):
    """One row per test instance: the summary columns, then current / required /
    difference for every feature (feature-major order). Blank means "no change
    reported" -- `found` tells a failed search apart from an unchanged feature."""
    kinds = ["current", "required", "difference"]
    wide = changes_df.pivot(index="instance_idx", columns="feature", values=kinds)
    wide = wide.swaplevel(axis=1).reindex(
        columns=pd.MultiIndex.from_product([list(feature_names), kinds])
    )
    wide.columns = [f"{feat} | {kind}" for feat, kind in wide.columns]

    combined = summary_df.merge(wide, left_on="instance_idx", right_index=True, how="left")
    # NaN (failed search) forces these to float; Int64 keeps 17 / 0 instead of 17.0 / 0.0.
    for col in ("new_predicted_class", "sparsity_n_features"):
        combined[col] = combined[col].astype("Int64")
    return combined


def print_evaluation_summary(summary_df, class_names, predicted_classes=None):
    """Aggregate view of the full run. Search success rate is reported as its
    own metric; every distance-style average is computed over found=True rows
    only (failed searches are NaN and never averaged in)."""
    n = len(summary_df)
    found_df = summary_df[summary_df["found"]]

    
    print("FULL TEST-SET SUMMARY")
    print("=" * 50)
    print(f"Test instances attempted:        {n}")
    print(f"Counterfactual found:            {len(found_df)}")
    print(f"Search failed (n_iter reached):  {n - len(found_df)}")
    print(f"SEARCH SUCCESS RATE:             {len(found_df) / n:.1%}")

    if predicted_classes is not None:
        # The predicted class is no longer a column in the table, so it is
        # passed in separately (rows of summary_df are in test-set order).
        print("\nSuccess rate by class the instance is moved AWAY from:")
        pc = np.asarray(predicted_classes)
        found_arr = summary_df["found"].to_numpy()
        for cls, name in class_names.items():
            mask = pc == cls
            if mask.sum():
                print(f"  predicted {name:<10}: {int(found_arr[mask].sum()):3d} / {int(mask.sum()):3d} "
                      f"({found_arr[mask].mean():.1%})")

    if len(found_df):
        print(f"\nAverages over the {len(found_df)} successful searches only:")
        print(f"  Proximity (L2, standardized):       {found_df['proximity_l2'].mean():.3f}")
        print(f"  Sparsity (features changed):        {found_df['sparsity_n_features'].mean():.1f}")
        print(f"  Plausibility (AE MSE, counterfact.): {found_df['plausibility_ae_mse'].mean():.3f}")
    else:
        print("\nNo successful searches -- nothing to average.")


# 5. Single-instance demo, per-fold run, and the 5-fold driver

def run_single_instance_demo(X_test, clf, ae, scaler, feature_names, class_names):
    """Explain ONE malignant-predicted test instance and print its current /
    required / difference table (run once per fold, on that fold's test rows)."""
    n_features = X_test.shape[1]

    # Walk malignant-predicted test instances in order and use the first one
    # for which a counterfactual actually exists within n_iter -- the
    # balanced-training classifier is confidently correct on some of them,
    # so simply taking the first malignant row can land on a failed search.
    with torch.no_grad():
        preds = clf(X_test).argmax(1)
    malignant_idxs = (preds == 0).nonzero().flatten().tolist()

    idx, x0, t0, delta = None, None, 0, None
    for attempt, candidate in enumerate(malignant_idxs, start=1):
        candidate_delta = find_counterfactual(X_test[candidate], clf, ae, 0)
        if candidate_delta is not None:
            idx, x0, delta = candidate, X_test[candidate], candidate_delta
            print(f"\n(Tried {attempt} malignant instance(s) before finding one with a counterfactual.)")
            break

    if idx is None:
        print("\nNo malignant test instance found a counterfactual within n_iter -- try more iterations.")
    else:
        print(f"Explaining test instance #{idx}, predicted class: {class_names[t0]}")
        x_cf = x0 + delta
        new_pred = _predicted_class(clf, x_cf)
        print(f"Counterfactual found -- new predicted class: {class_names[new_pred]}")

        x0_orig = scaler.inverse_transform(x0.numpy().reshape(1, -1))[0]
        xcf_orig = scaler.inverse_transform(x_cf.detach().numpy().reshape(1, -1))[0]
        changed = np.where(np.abs(delta.detach().numpy()) > CHANGE_THRESHOLD)[0]

        print(f"\nFeatures changed ({len(changed)} out of {n_features} -- sparsity):")
        header = f"  {'feature':<25} {'current':>10} {'required':>10} {'difference':>12}"
        print(header)
        for i in changed:
            diff = xcf_orig[i] - x0_orig[i]
            print(f"  {feature_names[i]:<25} {x0_orig[i]:10.5f} {xcf_orig[i]:10.5f} {diff:12.5f}")

        if len(changed) > 10:
            print(
                "\nNote: several breast-cancer features are near-duplicates of each "
                "other (radius/perimeter/area, each as mean/error/worst), so L1 "
                "spreads the change across the whole correlated group rather than "
                "picking one. This is expected L1-under-correlation behaviour, not "
                "a bug -- the thesis dataset is likely to show cleaner sparsity."
            )

        l2_dist = float(torch.sqrt(torch.sum(delta ** 2)))
        print(f"\nTotal change size in standardized space (proximity, L2): {l2_dist:.3f}")

        # Per-instance plausibility: AE reconstruction error of THIS counterfactual,
        # not the aggregate test-set number printed earlier (that one never changes
        # per instance since it is computed once, before the search, on unperturbed x).
        with torch.no_grad():
            recon_cf = ae(x_cf.unsqueeze(0)).squeeze(0)
            plausibility_cf = float(torch.mean((x_cf - recon_cf) ** 2))
        print(f"Autoencoder reconstruction MSE for this counterfactual (standardized space): {plausibility_cf:.3f}")


def run_fold(fold_no, n_folds, X, y, train_idx, test_idx, feature_names, class_names):
    """The whole single-split pipeline for ONE fold: scale (train rows only),
    balance (train rows only), train classifier + autoencoder, run the
    counterfactual search on every held-out row, write
    counterfactual_results_fold<k>.csv. Returns this fold's headline numbers."""
    torch.manual_seed(0)  # every fold starts from the same seed, so a fold's result does not depend on which folds ran before it

    print("\n" + "#" * 50)
    print(f"FOLD {fold_no} / {n_folds}: {len(train_idx)} training rows, {len(test_idx)} test rows")
    

    X_train, X_test, y_train, y_test, scaler = scale_split(X, y, train_idx, test_idx)
    n_features = X_train.shape[1]

    # --- class balance, shown before any resampling happens ---
    check_class_balance(y_train, name="training set (raw)", class_names=class_names)
    check_class_balance(y_test, name="test set", class_names=class_names)

    # --- resample the TRAINING set only; test set is never touched ---
    X_train_bal, y_train_bal = balance_training_set(X_train, y_train)
    check_class_balance(y_train_bal, name="training set (after resampling)", class_names=class_names)

    clf = train_classifier(X_train_bal, y_train_bal, n_features)
    clf_metrics = evaluate_classifier_metrics(clf, X_test, y_test, class_names)

    # Autoencoder trains on the original (non-resampled) training data --
    # it should model the true data manifold, not a duplicated-sample one.
    ae = train_autoencoder(X_train, n_features)
    with torch.no_grad():
        recon_err = torch.mean((ae(X_test) - X_test) ** 2).item()
    print(f"\nAutoencoder reconstruction MSE on test data: {recon_err:.3f}")

    run_single_instance_demo(X_test, clf, ae, scaler, feature_names, class_names)

    print(f"\n\nRunning the counterfactual search on all {len(test_idx)} test instances of fold {fold_no}...")
    summary_df, changes_df = evaluate_all_instances(
        X_test, y_test, clf, ae, scaler, feature_names, class_names
    )
    with torch.no_grad():
        test_preds = clf(X_test).argmax(1)
    print_evaluation_summary(summary_df, class_names, test_preds)

    results_df = combine_into_single_table(summary_df, changes_df, feature_names)
    out_path = f"counterfactual_results_fold{fold_no}.csv"
    results_df.to_csv(out_path, index=False, float_format=CSV_FLOAT_FORMAT)
    print(f"\nSaved: {out_path} ({len(results_df)} rows x {results_df.shape[1]} columns)")

    found_df = summary_df[summary_df["found"]]
    return {
        "fold": fold_no,
        "n_test": len(test_idx),
        "n_found": len(found_df),
        "accuracy": clf_metrics["accuracy"],
        "malignant_recall": clf_metrics["recall"][0],
        "mean_proximity_l2": found_df["proximity_l2"].mean(),
        "mean_sparsity": found_df["sparsity_n_features"].mean(),
        "mean_plausibility": found_df["plausibility_ae_mse"].mean(),
    }


# The columns shared by every cross-validation overview file, so Phase 1 and
# the drift runs can be compared column by column.
OVERVIEW_COLUMNS = [
    "scenario", "fold", "n_test", "n_found", "accuracy", "malignant_recall",
    "mean_proximity_l2", "mean_sparsity", "mean_plausibility",
]
OVERVIEW_COUNT_COLUMNS = ["n_test", "n_found"]


def save_cv_overview(per_fold, out_path, summary_only=(), summarized_counts=(),
                     group_cols=("scenario",)):
    """Write one row per (group, fold), followed by a mean and a sample-std
    row per group. A group is a scenario by default; `group_cols` can add
    more (e.g. the method), and those columns come first in the file.
    Columns beyond OVERVIEW_COLUMNS are added after them.
    Blank, never 0, for what does not apply: the counts in the mean and std
    rows (except the `summarized_counts`, which get their mean and std there),
    and the `summary_only` columns in the per-fold rows. Returns the written
    table."""
    group_cols = list(group_cols)
    columns = list(dict.fromkeys(group_cols + OVERVIEW_COLUMNS + list(per_fold.columns)))
    count_cols = list(dict.fromkeys(OVERVIEW_COUNT_COLUMNS + list(summarized_counts)))
    metric_cols = [c for c in per_fold.columns
                   if c not in ("scenario", "fold", *group_cols, *count_cols)] + list(summarized_counts)
    blocks = []
    for key, part in per_fold.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        summary = part[metric_cols].agg(["mean", "std"])
        blocks += [
            part.drop(columns=list(summary_only)),
            summary.rename_axis("fold").reset_index().assign(**dict(zip(group_cols, key))),
        ]
    table = pd.concat(blocks, ignore_index=True).reindex(columns=columns)
    is_summary = table["fold"].isin(["mean", "std"])
    for col in count_cols:  # NaN forces float; Int64 keeps 114 instead of 114.00000
        counts = table[col].where(~is_summary).astype("Int64").astype(object)
        if col in summarized_counts:  # whole numbers per fold, CSV_FLOAT_FORMAT for mean and std
            counts = counts.where(~is_summary, table[col].map(lambda v: CSV_FLOAT_FORMAT % v))
        table[col] = counts
    table.to_csv(out_path, index=False, float_format=CSV_FLOAT_FORMAT)
    return table


def print_cv_overview(fold_stats):
    """One row per fold, then mean / sample std across folds: how much do the
    numbers move when the held-out data changes? Distance averages are over
    successful searches only (failed searches are never averaged in).

    Also SAVES this exact table (per-fold rows, then a mean row and a std
    row) to cv_overview_<RUN_LABEL>.csv. Nothing here is computed freshly --
    it is the same numbers already printed below, just persisted so a later
    run (e.g. after adding the drift term, with RUN_LABEL changed) can be
    compared against this one without re-reading console output."""
    df = pd.DataFrame(fold_stats).set_index("fold")
    fmt = lambda v: f"{v:.3f}"
    print("\n" + "=" *50)
    print(f"{len(df)}-FOLD CROSS-VALIDATION OVERVIEW")
    print("=" * 50)
    print(df.to_string(float_format=fmt))
    print("-" * 70)
    summary = df.drop(columns=OVERVIEW_COUNT_COLUMNS).agg(["mean", "std"])
    print(summary.to_string(float_format=fmt))

    out_path = f"cv_overview_{RUN_LABEL}.csv"
    table = save_cv_overview(pd.DataFrame(fold_stats).assign(scenario=RUN_LABEL), out_path,
                             summarized_counts=["n_found"])
    print(f"\nSaved: {out_path} ({len(table)} rows) -- to compare before/after "
          f"a method change, run again with a different RUN_LABEL and diff the two files.")


if __name__ == "__main__":
    class_names = {0: "malignant", 1: "benign"}

    X, y, feature_names = load_raw_data()
    folds = make_folds(y)

    fold_stats = []
    for fold_no, (train_idx, test_idx) in enumerate(folds, start=1):
        fold_stats.append(run_fold(
            fold_no, len(folds), X, y, train_idx, test_idx,
            feature_names, class_names,
        ))
    print_cv_overview(fold_stats)