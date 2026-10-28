# Handoff: Master Thesis CEM Project

Written 2026-10-24 so a new chat can continue without the old context window.
Everything below reflects the state AFTER the user undid the last experiment step
(see "Housekeeping"). Treat that discarded step as if it never happened.

---

## 0. How the next assistant should use this file

- Read sections 1-3 first (goal, user, working rules), then 7-8 (code and docs state).
- Do not re-do anything listed under "Decided" without the user asking.
- Do not start Phase 2 or any new experiment until the user confirms the next step
  (section 13). The user wants step-by-step work with confirmation before advancing.
- Before editing `cem_prototype.py` or `THESIS_documentation.txt`, read the current
  file contents: the user edits both by hand and sometimes undoes edits.
- File editing and running code need Agent mode; Ask mode is read-only.

---

## 1. Goal

Master thesis, University of Bielefeld. Student: Khaled Hesham Elsayed Saber.

Title: **Robustness in Counterfactual Explanations: Extending the Optimization
Objectives of Counterfactual Generation Methods**.

Problem: a counterfactual ("raise income by X to get the loan") can silently become
invalid when the model is later retrained. Three robustness notions:

1. **Data drift** (PRIMARY deliverable): will a counterfactual stay valid across
   plausible future/retrained models?
2. **Sensitivity**: counterfactuals that land just barely over the decision boundary
   are fragile; how far past the boundary must they be, without an arbitrary number?
3. **Fuzziness / arbitrariness**: similar inputs, or the same input with a different
   seed / fold / architecture, get different explanations.

Planned approach: extend the CEM (Contrastive Explanation Method, Dhurandhar et al.
2018) objective with one modular term per notion, each with its own weight
(switchable). The drift term checks a candidate counterfactual against an ensemble
of retrained models (bootstrapped resampling, seed change, or a shift of the data).
Primary research question: how can CEM's objective be extended so counterfactuals
stay valid under data/model drift, and what is the trade-off with proximity,
sparsity and plausibility? Sensitivity and arbitrariness are secondary, only if time
permits.

Expected contribution: an empirically evaluated extension of CEM with drift
robustness (plus metrics for each notion).

Professor / supervisor guidance (must be respected):

- Simulate drift by reorganising an EXISTING real dataset (shuffling rows, custom fold
  splits, quantiles, optionally a gradual synthetic shift of a real variable), not by
  generating a synthetic dataset.
- `pip install alibi` cannot customise the objective; so CEM was implemented FROM
  SCRATCH (in PyTorch) from the paper.
- Supervisor rule: if the search hits the max iterations without a counterfactual,
  throw away its distance/proximity (do not score it as 0). The iteration count is
  the stopping criterion.

---

## 2. Working with this user

- Preferred style (stored in user memory): step-by-step mentoring, explain
  why / what / how for each milestone, wait for confirmation before advancing, short
  quizzes to check understanding, prioritise debugging help when stuck. Do not
  generate the whole project at once.
- Responses: short, impersonal, no emojis.
- Documentation (`THESIS_documentation.txt`) is NOT the thesis text. It is an outline
  in simple bullet points that the user rewrites in their own words. Keep bullets
  clear and simple; explain what each number means and how it was computed.
- Headings are plain numbers: `3.9.1: Title` (never the word "SECTION"/"SUBSECTION").
- The user sometimes undoes edits they do not want. Never assume a previous edit
  survived; re-read the file.
- Be honest in documentation: no claims of tuning that was not done, label
  hypotheses as hypotheses.

---

## 3. Environment

- Windows, PowerShell, Python 3.13, PyTorch, scikit-learn, pandas, NumPy.
- Workspace: `d:\Desktop-D\UNI Bielefeld\Thesis\CEM_Thesis_code`.
- PowerShell has no `head`; use `Select-Object -First N`.
- Runtime: one counterfactual search on 114 test instances takes about 7 minutes
  (about 3.6 s per instance, always runs the full 2500 iterations). Full 5-fold run:
  about 35-40 minutes. Run long jobs asynchronously.

---

## 4. Files in the workspace

| File | Status |
|---|---|
| `cem_prototype.py` | Main code (actively edited). Current state: section 7 |
| `THESIS_documentation.txt` | Main documentation outline (actively edited). State: section 8 |
| `counterfactual_results_fold1.csv` ... `fold5.csv` | Outputs of the last accepted full run (97 columns each) |
| `THESIS_documentation.md` | Older markdown copy of the documentation; probably stale, not maintained |
| `__pycache__/` | Python cache |

Files from earlier sessions that NO LONGER exist (do not rely on them): `cem.py`,
`PROTOTYPE_REPORT.md`, `PHASE_2_PLAN.md`, `PHASE_2_RESULTS.md`, `COMPLETE_SUMMARY.md`,
`SCOPE_INTEGRATION_GUIDE.md`, `THESIS_OUTLINE.md`, `THESIS_OUTLINE_CLEAN.txt`,
`cem_prototype_phase2.py`, `cem_phase2_comparison.py`, `cem_phase2_analysis.py`,
`phase1_full_test_results.csv`, `counterfactual_summary.csv`,
`counterfactual_feature_changes.csv`, `counterfactual_results.csv`.

---

## 5. What has been done (chronological)

### 5.1 Phase 1 baseline (CEM from scratch)

- Wrote a minimal CEM in PyTorch on sklearn's Breast Cancer Wisconsin dataset
  (569 rows, 30 features, malignant = 0, benign = 1). Temporary stand-in dataset;
  later candidates mentioned in code: German Credit, HELOC, Adult, or the thesis
  dataset.
- Loss (four separable terms): validity `c * f_kappa` + sparsity `beta * L1` +
  proximity `L2^2` + plausibility `gamma * ||AE(x+delta) - (x+delta)||^2`.
- Optimiser: plain Adam on the whole loss (simpler than the paper's FISTA), then a
  greedy pruning step that zeroes the smallest changes if the prediction still flips.
- Early validation (single unbalanced split): classifier accuracy 0.956, AE MSE 0.279,
  test instance #0 got a counterfactual with 16/30 features changed, L2 1.321.

### 5.2 Documentation workflow

- Created a long writing outline, merged the user's Master Thesis Scope into it,
  converted it to a plain-text file for Google Docs, and renamed it to
  `THESIS_documentation.txt`.
- Several rounds of corrections to the Chapter 3 text (see section 10).

### 5.3 Evaluation methodology improvements (all in the code, all documented)

1. Class-balance reporting (`check_class_balance`).
2. Oversampling of the minority class in the TRAINING set only
   (`balance_training_set`), never the test set.
3. Precision / recall / F1 / support plus accuracy (`evaluate_classifier_metrics`).
4. `n_iter` documented as the only stopping criterion; failed searches give NaN, never 0.
5. Printed feature table: current / required / difference, 5 decimals.
6. Full test-set evaluation: one search per test instance, one result row per instance.
7. Per-instance plausibility (AE MSE at the counterfactual) shown separately from the
   one-off test-set AE MSE.
8. Scaling clarified: StandardScaler (mean and std), fitted on training rows only;
   everything runs in standardized space; reverse scaling is used only to display or
   store feature values.
9. `CHANGE_THRESHOLD = 1e-6` (standardized units) defines "feature changed".
10. 5-fold cross-validation (section 6, decision D11).

### 5.4 Latest accepted run

5 folds completed; results in section 9. Fold 1 is identical to the earlier
single-split run (verified: same scaled tensors, accuracy 0.965, AE MSE 0.279, and
byte-for-byte identical CSV).

---

## 6. Decisions made (and why)

| ID | Decision | Why |
|---|---|---|
| D1 | Implement CEM from scratch in PyTorch | Alibi cannot customise the objective (professor) |
| D2 | Adam instead of FISTA + greedy pruning | Simpler to extend and debug; documented trade-off |
| D3 | Hyperparameters: kappa 0.0, c 150, beta 1.5, gamma 0.2, lr 0.02, n_iter 2500, prune_passes 3; classifier 200 epochs lr 1e-3; AE 300 epochs lr 1e-3 | Starting defaults. NOT tuned; documentation says so |
| D4 | Balance only the training rows, after the split | Test set must keep the real class distribution; avoids leakage |
| D5 | Autoencoder trained on the NON-resampled training data | It should model the true data manifold, not duplicated minority rows |
| D6 | All metrics computed in STANDARDIZED space; reverse-scale only for display/storage | Otherwise large-scale features (e.g. worst area) dominate L2 |
| D7 | `n_iter` is the only stopping rule; failed search => NaN, excluded from averages | Supervisor rule |
| D8 | Counterfactual direction: t0 = the classifier's own prediction, so both directions are searched | Every instance gets a counterfactual attempt |
| D9 | One result file per fold with 97 columns: 7 summary + 30 features x (current, required, difference); unchanged features and failed searches are blank (never 0); values written with 5 decimals | User rejected the wide "delta" CSV, then asked to merge the two linked files into one |
| D10 | Demo (single explained instance) runs in every fold: first malignant-predicted instance of that fold that has a counterfactual | Instance #0 often has none after balancing; user asked for a demo in every fold |
| D11 | 5-fold CV built in two stages: fold 1 = original 80/20 split, folds 2-5 = stratified chunks of the remaining 80%; seed reset to 0 at the start of every fold | Keeps the old results valid as fold 1; user said matching the old file is not required, I recommended keeping it (no runtime cost, one extra sentence in the thesis) and the user kept it |
| D12 | Runs are deterministic (fixed seeds, no randomness in the search) | Same files every run on this setup; tiny float differences possible on other hardware or library versions |

---

## 7. Current state of `cem_prototype.py`

Run: `python cem_prototype.py` (about 35-40 min, prints progress every 10 instances,
writes 5 CSVs, ends with a cross-validation overview table).

Module-level: seeds `torch.manual_seed(0)`, `np.random.seed(0)`;
`CHANGE_THRESHOLD = 1e-6`; `N_FOLDS = 5`.

Functions in order:

- `load_raw_data()` -> `X, y, feature_names`.
- `make_folds(y, n_folds=5, seed=0)` -> list of `(train_idx, test_idx)`. Fold 1 uses
  `train_test_split(idx, test_size=1/5, random_state=0, stratify=y)`; folds 2-5 use
  `StratifiedKFold(4, shuffle=True, random_state=0)` on the remaining rows; training
  indices of folds 2-5 are `rest_idx[tr]` + fold 1's test rows.
- `scale_split(X, y, train_idx, test_idx)` -> scaled float32 tensors + fitted scaler
  (fit on that fold's training rows only).
- `check_class_balance`, `balance_training_set` (random oversampling, `random_state=0`).
- `Classifier` (30 -> 32 -> 16 -> 2, ReLU), `train_classifier`,
  `evaluate_classifier_metrics` (prints table, returns dict with accuracy, precision,
  recall, f1, support).
- `AutoEncoder` (30 -> 16 -> 8 -> 16 -> 30), `train_autoencoder`.
- `_predicted_class(clf, x)`.
- `find_counterfactual(x0, clf, ae, t0, kappa=0.0, c=150.0, beta=1.5, gamma=0.2,
  lr=0.02, n_iter=2500, prune_passes=3)`: delta starts at zero; each of n_iter steps
  computes the four loss terms and one Adam step; after every step, if the class has
  flipped, keep the delta with the smallest `beta*L1 + L2`; afterwards `_greedy_prune`
  (up to 3 passes). Returns delta or `None`. A marked comment block shows where a drift
  term would be added.
- `evaluate_all_instances(X_test, y_test, clf, ae, scaler, feature_names, class_names,
  **cf_kwargs)` -> `(summary_df, changes_df)`. Summary columns: `instance_idx`,
  `true_label`, `found`, `new_predicted_class`, `proximity_l2`,
  `sparsity_n_features`, `plausibility_ae_mse`. `changes_df`: one row per
  (instance, changed feature) with `current`, `required`, `difference` in original units.
- `combine_into_single_table(summary_df, changes_df, feature_names)`: pivots to
  `<feature> | current/required/difference` columns and merges on `instance_idx`;
  `new_predicted_class` and `sparsity_n_features` stored as nullable Int64.
- `print_evaluation_summary(summary_df, class_names, predicted_classes)`: attempted /
  found / failed, SEARCH SUCCESS RATE, success rate by predicted class, averages over
  successful searches only.
- `run_single_instance_demo(X_test, clf, ae, scaler, feature_names, class_names)`.
- `run_fold(fold_no, n_folds, X, y, train_idx, test_idx, feature_names, class_names)`:
  seed 0, scale, balance, train classifier + AE, demo, full search, summary, write
  `counterfactual_results_fold<k>.csv` (`float_format="%.5f"`), return a stats dict
  (fold, n_test, accuracy, malignant_recall, search_success_rate, mean_proximity_l2,
  mean_sparsity, mean_plausibility).
- `print_cv_overview(fold_stats)`: per-fold table, then mean and sample std.

Known small issues (not fixed, none affect results):

- The `find_counterfactual` docstring has a cut-off sentence ("...not record it as
  proximity 0" with no period or reference).
- `evaluate_all_instances` takes `class_names` but does not use it.
- The demo repeats searches that the full run does again (deterministic, about 1 minute
  of duplicated work per fold).
- The original predicted class is not a CSV column; for found rows it is the opposite
  of `new_predicted_class`.
- `instance_idx` is the row position inside that fold's test set, not a row of the
  original dataset; the same number in two fold files is a different patient.

---

## 8. Current state of `THESIS_documentation.txt`

About 3000 lines. Chapters:

- Chapter 1 Introduction (1.1-1.5): built from the user's Master Thesis Scope.
- Chapter 2 Background (2.1-2.4): explainability, CEM, drift types, robustness.
- Chapter 3 Methodology Phase 1 (baseline CEM):
  - 3.1 from scratch, 3.2 architecture, 3.3 loss, 3.4 optimisation (3.4.3
    hyperparameters), 3.5 greedy pruning, 3.6 implementation details,
    3.7 Results - example instance walkthrough (3.7.1-3.7.4),
    3.8 Summary of Phase 1,
    3.9 Evaluation Methodology Enhancements:
    - 3.9.1 class balance, 3.9.2 resampling train only, 3.9.3 precision/recall/F1,
      3.9.4 n_iter as sole stopping criterion, 3.9.5 before/after/difference table,
      3.9.6 full test-set evaluation and output file (three versions),
      3.9.7 choosing a demo instance, 3.9.8 scaling and reverse-scaling,
      3.9.9 computation lifecycle (numbered steps 1-19),
      3.9.10 interpreting the numbers (these are FOLD 1 numbers),
      3.9.11 5-fold cross-validation (construction, outputs, results table,
      interpretation bullets, caveats).
- Chapter 4 Phase 2 drift-robust extension (4.1-4.8): a DESIGN written before any
  experiment (ensemble strategies, boundary-distance metric, extended loss,
  progressive lambda tuning, comparison). Not validated by any run.
- Chapter 5 (results) and Chapter 6 (discussion) are NOT written (only a placeholder
  note at the end of the file).

Caveats about the documentation:

- Chapter 4 has no measured results. Its "expected trade-offs" and sweet-spot values
  are hypotheses. The line "For naturally robust instances: Zero additional cost" in
  4.6.2 came from an earlier wrong interpretation (see section 10) and is unsupported.
- The honest wording already in 3.4.3: hyperparameters are defaults, not tuned.

---

## 9. Results so far (5-fold cross-validation, vanilla CEM, kappa = 0)

Per fold (each fold: about 455 training rows, 114 test rows; fold 5: 456 / 113):

| fold | accuracy | malignant recall | success rate | mean L2 | mean sparsity | mean plausibility |
|---|---|---|---|---|---|---|
| 1 | 0.965 | 0.929 | 0.307 | 1.091 | 15.8 | 0.195 |
| 2 | 0.982 | 1.000 | 0.281 | 1.042 | 14.4 | 0.168 |
| 3 | 0.982 | 0.977 | 0.368 | 0.931 | 13.4 | 0.185 |
| 4 | 0.965 | 0.929 | 0.281 | 0.899 | 10.4 | 0.240 |
| 5 | 0.982 | 0.952 | 0.345 | 0.963 | 14.3 | 0.231 |
| mean | 0.975 | 0.957 | 0.316 | 0.985 | 13.6 | 0.204 |
| std | 0.010 | 0.031 | 0.039 | 0.079 | 2.0 | 0.031 |

Averages over successful searches only; failed searches are NaN and never averaged.

Pooled: 180 of 569 searches succeeded (31.6%). Direction of successes: 125 benign ->
malignant, 55 malignant -> benign. Pooled means over successes: L2 0.983, sparsity
13.7, plausibility 0.204; ranges L2 0.006-1.997, sparsity 2-22, plausibility
0.022-2.795 (5 counterfactuals above 1).

Success rate by the class the instance is moved away from:

| fold | predicted malignant | predicted benign |
|---|---|---|
| 1 | 9/40 (22.5%) | 26/74 (35.1%) |
| 2 | 11/45 (24.4%) | 21/69 (30.4%) |
| 3 | 19/43 (44.2%) | 23/71 (32.4%) |
| 4 | 9/40 (22.5%) | 23/74 (31.1%) |
| 5 | 7/40 (17.5%) | 32/73 (43.8%) |
| all | 55/208 (26.4%) | 125/361 (34.6%) |

Other facts:

- Autoencoder reconstruction MSE on test rows per fold: 0.279, 0.251, 0.280, 0.240, 0.213.
  Per-fold counterfactual plausibility is below that in folds 1-3, equal in fold 4,
  above in fold 5: counterfactuals are about as plausible as ordinary data on average.
- Fold 1 demo: instance #19, 18 of 30 features changed, L2 1.333, plausibility 1.126
  (one of the least plausible counterfactuals, not typical).
- Class balance (fold 1): training 170 malignant / 285 benign (1.68:1), after
  resampling 285/285; test 42/72.

Interpretation caveats (already in the documentation): each fold is one model with seed
0, folds overlap heavily, so the std is not a confidence interval.

---

## 10. What failed, was wrong, or was corrected

- **First Phase-2 prototype (since deleted) was wrong in two ways.**
  1. The drift penalty was computed under `torch.no_grad()` / `.item()` and wrapped in
     `torch.tensor(..., requires_grad=True)`, so no gradient reached `delta`: the drift
     weight had no effect (identical results for every lambda).
  2. I misread the metric: "drift robustness 0.0%" meant 0 of 10 ensemble models kept
     the flipped class (fully fragile), but was reported as "excellent / 100% robust".
  Any new drift implementation must keep the penalty inside the autograd graph
  (no `.item()`, no `no_grad`, no numpy) and define the robustness metric clearly
  (share of ensemble models whose prediction at the counterfactual is not the original
  class; higher = better).
- A full-test-set scan script timed out (too slow); long jobs now run asynchronously.
- Wide `delta_<feature>` CSV: rejected (mostly zeros, differences only).
- Two linked CSVs (summary + long changes): replaced by one merged file per fold.
- 2-decimal "a -> b" printout hid small changes; replaced by current / required /
  difference at 5 decimals.
- Instance #0 has no counterfactual after class balancing; demo now walks to the first
  malignant-predicted instance that has one.
- Corrections made to earlier documentation text:
  - removed claims that hyperparameters were "empirically tuned" / "enough for
    convergence" (69% of instances hit the cap in fold 1);
  - removed Phase-2 ensemble rows from the Phase-1 results table;
  - removed the claim that counterfactual plausibility is expected to be worse than
    ordinary data (not supported by the data);
  - "42 malignant instances" corrected to malignant-PREDICTED instances;
  - the balancing/boundary explanation is labelled a hypothesis.

---

## 11. Open questions and hypotheses (not tested)

- Why is the search success rate only about 31%? Untested ideas: effect of class
  balancing on the decision boundary (instance #0 succeeded with the unbalanced
  classifier, fails with the balanced one); saturated softmax gradients; too few
  iterations; weights `c`, `beta`, `lr`. A fair first test: run the full evaluation
  with the un-resampled classifier and compare success rates. Do not tune quietly;
  report it as a finding.
- Why do malignant-predicted rows succeed less often (4 of 5 folds; fold 3 reversed)?
- Hyperparameter sensitivity (c, beta, gamma, lr, n_iter, kappa) has never been studied.
- `kappa` is in probability units here, not logit units as in the original paper; it
  only enters the loss (validity of a candidate is a plain class flip), so with
  kappa = 0 counterfactuals end up right at the decision boundary. This is directly
  relevant to the sensitivity notion.

---

## 12. Housekeeping (action needed from the user)

- A later experiment step was tried and then discarded by the user. Do NOT redo it
  unless asked. Its code and documentation edits were undone.
- That step launched a background `python cem_prototype.py` that was still running in a
  terminal when last checked (fold 3). The process runs the discarded code from memory
  and keeps writing files named `counterfactual_results_vanilla_fold*.csv` and
  `counterfactual_results_large_kappa_fold*.csv`. At the last check one such file
  existed: `counterfactual_results_large_kappa_fold2.csv`.
  Action: stop that terminal process (Ctrl+C) and delete those files. The accepted
  results `counterfactual_results_fold1.csv` ... `fold5.csv` are not touched by it.
- `THESIS_documentation.md` is an old copy; ignore or delete.

---

## 13. Next step

No next step was agreed in this chat. Confirm with the user first. Context:

- The user explicitly postponed Phase 2 earlier ("ignore data drift and phase 2 for
  now, we will work on it later when I give a new prompt"). Phase 2 (the drift
  extension) is the thesis's primary deliverable, so it is the natural next milestone.
- If the user chooses Phase 2, suggested order (propose, then wait for confirmation at
  each step):
  1. Fix the definition of "drift" with the user/professor: simulate drift by
     reorganising the real data (shuffle, custom fold splits, quantiles, gradual shift
     of a real variable), and decide how "future models" are generated (seeds,
     bootstrap, folds, shifted data).
  2. Build the ensemble of retrained models per CV fold (train after everything else
     that uses random numbers so vanilla results stay unchanged).
  3. Implement a differentiable drift term inside the marked block in
     `find_counterfactual` (see the failure in section 10).
  4. Evaluate: validity of each counterfactual on held-out retrained models (the
     metric the thesis needs), plus proximity / sparsity / plausibility trade-offs,
     with the Phase-1 numbers in section 9 as the baseline.
  5. Only then lambda tuning and the secondary notions (sensitivity, arbitrariness).
- Documentation still to write: Chapters 5 and 6, and the results of whatever is built
  next; keep the bullets-in-simple-language format.
- Possible smaller follow-ups the user may want: investigate the low success rate
  (section 11), tidy the small code issues (section 7).