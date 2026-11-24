# Handoff: CEM drift-robustness thesis (state on 2026-11-19)

Read this whole file before doing anything. It describes the project as it is NOW.
Things that were tried and then undone are listed only in section 8, so they are not repeated.

The next task is **extending the CEM loss function so that counterfactuals stay valid under data drift** (section 10).

---

## 1. Working rules from the user (they must be followed)

1. **No change without approval, reviewed through git.**
   - The repo is a git repo on branch `main`.
   - Make your changes, but **do not commit them**. The user reviews them in VS Code Source Control (green = added, red = removed), then commits or undoes them.
   - Only commit when the user explicitly says so. End every commit message with:
     `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
   - For anything non-trivial, first propose the plan in chat and wait for an OK.
2. **After every change, explain it simply, step by step:** what was changed, how, and why.
3. **Document everything in `THESIS_documentation.txt`:** every code change, decision and consideration, in the right section and order.
   - Style: a plain bullet outline in simple language. The user rewrites it in their own words.
   - Use headings like `4.5.6: Title`.
   - Explain what each number means and how it was computed.
   - Label hypotheses as hypotheses ("not tested").
   - Record decisions the user made as "(user decision)".
   - When something is removed, the user usually wants a short note that it existed and was removed (user decision). Exception: when the user says "remove everything related to it, as if it was never there", remove it with no trace.
4. **When the user writes "question(s)" and "no action", answer only.** Don't touch any files.
5. **Report honestly** (supervisor stance, see 2). A result where the extension does not help is still a valid result.
6. **Don't add columns, files or extras that weren't asked for.** The user has removed many such additions (section 8). Suggest them in chat instead.
7. **Practical things on this machine (Windows):**
   - Tools: Git Bash via the Bash tool, plus PowerShell.
   - Project files use **CRLF** line endings. When editing with a script, normalize to LF, assert that the old text occurs exactly once, replace it, then write back as CRLF.
   - A bash heredoc that contains Python triple quotes fails. Write the script with the Write tool into the scratchpad and run it with `python <file>`.
   - Run the long scripts in the background.
8. **Memory files** are in `C:\Users\khale\.claude\projects\D--Desktop-D-UNI-Bielefeld-Thesis-CEM-Thesis-code\memory\`.

---

## 2. The thesis

- **What:** a Master's thesis at the University of Bielefeld: "Robustness in Counterfactual Explanations: Extending the Optimization Objectives of Counterfactual Generation Methods".
- **Primary research question:** how can CEM's objective be extended so that counterfactuals stay valid when the model is retrained under data drift, and what does that cost in proximity, sparsity and plausibility?
  - Sensitivity and fuzziness (notions 2 and 3) are secondary and optional.
- **Dataset:** sklearn Breast Cancer Wisconsin. 569 rows, 30 features, 0 = malignant (37%), 1 = benign (63%). It's a stand-in dataset.
- **Supervisor guidance:**
  - Drift must be simulated by **reorganising the real data**, not by generating synthetic data.
  - The aim is **not** to beat baselines. The aim is to show the method applied and extended with sound research practice: a fixed baseline, the same folds and metrics, one change at a time, honest reporting , overall methodology and Critical assessment of the findings.
  - Before/after comparisons use the cv_overview CSVs (mean and std over 5 folds).
  - A difference smaller than about one fold-to-fold std counts as normal variation (a rough guide, not a statistical test).
- **Naming conflict to be aware of:** the docs (Chapter 1) call the drift work "Phase 1". The code and Chapters 3–4 use "Phase 1 = baseline CEM" and "Phase 2 = drift". Use the code's naming.

---

## 3. Files

| File | What it is | Run time |
|---|---|---|
| `cem_prototype.py` | Phase 1. CEM from scratch in PyTorch, 5-fold CV, plus shared helpers (`load_raw_data`, `make_folds`, `Classifier`, `train_classifier(..., clf=None)`, `train_autoencoder`, `find_counterfactual`, `_greedy_prune`, `_predicted_class`, `save_cv_overview`, `OVERVIEW_COLUMNS`). `python cem_prototype.py` | ~35–40 min |
| `counterfactual_results_fold1..5.csv` | Phase 1 per-instance results (97 columns) | |
| `cv_overview_phase1_baseline.csv` | Phase 1 baseline: 5 folds plus mean and std, 10 columns | |
| `drift_simulation.py` | Phase 2 step 1: builds the time-step chunks and models M_1..M_7, writes `drift_time_steps_overview.csv` (70 rows) | ~50 s |
| `drift_cf_experiment.py` | Phase 2 step 2: vanilla CEM at step 1, then checks validity on M_2..M_7. Writes `drift_cf_results.csv` (1138 rows × 16 columns) and `cv_overview_phase2_drift.csv` (14 rows × 23 columns). Uses `ProcessPoolExecutor`, `torch.set_num_threads(1)` | ~10 min |
| `THESIS_documentation.txt` | The user's thesis notes (~2900 lines). Chapters 1–2 are outline/template text; Chapter 3 = Phase 1; Chapter 4 = Phase 2 (real, current) | |
| `Handoff.md` | This file | |

All runs are deterministic: re-running gives byte-identical CSVs.

---

## 4. Phase 1: baseline CEM (committed, approved; don't change it)

**Loss**, in standardized feature space, with `t0` = the classifier's own prediction:

```
L(δ) = c·f_κ + β·‖δ‖₁ + ‖δ‖₂² + γ·Σ(AE(x+δ) − (x+δ))²
f_κ = max(p_t0 − max_{i≠t0} p_i, −κ)        # p = SOFTMAX PROBABILITIES (not logits)
```

**Settings:** κ=0, c=150, β=1.5, γ=0.2, Adam lr=0.02, n_iter=2500 (the only stopping rule), prune_passes=3.

**How the search works:**
1. After each step, if the prediction has flipped, δ is kept when it has the best `β·L1 + L2`. The AE term is not part of this selection score.
2. After the loop, `_greedy_prune` zeroes the smallest changes, keeping each zero only if the prediction is still flipped.
3. A failed search returns `None`. Its metrics are NaN, never 0 (supervisor rule).

**Classifier:**
- Architecture: 30-32-16-2 MLP, Adam lr 1e-3, 200 full-batch epochs.
- Phase 1 oversamples the training set to 50/50. The autoencoder (30-16-8-16-30, 300 epochs) is trained on the raw training rows.

**5-fold CV (`make_folds`):**
- Fold 1 is the original 80/20 split (random_state 0).
- Folds 2–5 come from `StratifiedKFold(4, shuffle, rs=0)` on the remaining 80%.
- Test sizes: 114, 114, 114, 114, 113.
- `torch.manual_seed(0)` is set at the start of each fold.

**Baseline results (mean over folds, std in brackets):**

| | |
|---|---|
| accuracy | 0.975 (0.010) |
| malignant recall | 0.957 (0.031) |
| search success | 31.6% (3.9) |
| counterfactuals found | 180 total, 36.0 per fold |
| L2 | 0.985 |
| sparsity | 13.6 of 30 |
| plausibility (AE MSE) | 0.204 |

---

## 5. Phase 2: drift simulation (current design; the latest step is uncommitted, see 9)

All in `drift_simulation.py`.

**Chunks:**
- Each fold's ~455 training rows are split into **7 chunks of 65** (fold 5's first chunk has 66).
- A "time step" = one retraining. The test rows of the fold are untouched.

**Shared chunk 1 (latest design, user decision):**
- Chunk 1 is the **same rows in both scenarios**: `FIRST_CHUNK_SHARE = 0.20`, i.e. 13 malignant out of 65.
- So M_1, the scaler, the autoencoder and all counterfactuals are identical in A and B. The comparison is paired.

**The two scenarios:**
- **A_no_drift:** chunks 2–7 are flat at about 40% malignant (26 or 27 rows per chunk).
  - A has **one jump at step 2** (20% → 40%) and is stable afterwards. So it's a control for *gradual* drift, not for "no change at all". The name was kept on purpose.
- **B_label_drift:** chunks 2–7 follow `LABEL_SHARES_B = (0.20, 0.22, 0.26, 0.34, 0.55, 0.85)`, a convex rise.
  - Fold 1 counts: 13, 13, 14, 17, 22, 36, 55 malignant.

**Rules for building the chunks:**
- Every training row is used exactly once.
- The planned counts for chunks 2–7 are rescaled to the fold's remaining malignant rows, using largest-remainder rounding (`malignant_schedule`).
- Rows within a class are shuffled with seed 0, and the order doesn't depend on the scenario. That's why chunk 1 is identical in A and B.
- This is label shift only: P(y) drifts, P(x|y) does not.

**Retraining:**
- **Cumulative data:** step t trains on chunks 1..t.
- **Warm start:** step t continues from a copy of M_{t−1}, for 200 epochs with a fresh Adam. Step 1 is a new network with `torch.manual_seed(0)`.
- **No class balancing** (it would cancel the drift).
- **The scaler is fitted on chunk 1 only** and kept fixed for every step and for the test rows.

**Consequences:**
- The share of malignant rows in all data seen goes from 20% to 37% in **both** scenarios. A does it at step 2; B mostly at steps 6–7.
- At step 7 both models have seen exactly the same 455 rows. The step-7 difference between A and B comes only from the order of the data, carried over by the warm start.

**Simulation results (mean over folds):**
- M_1 (shared): accuracy 0.951, malignant recall 0.882, predicted malignant 33.4%.
- Predicted-malignant share at steps 1→7:
  - A: 0.334, 0.360, then flat at about 0.36
  - B: 0.334, 0.341, 0.350, 0.355, 0.352, 0.362, 0.371
- Accuracy is 0.95–0.97 throughout.

---

## 6. Phase 2: counterfactual validity experiment (`drift_cf_experiment.py`)

**Per fold and scenario:**
1. Build the chunks, the scaler and M_1..M_7.
2. Train the autoencoder on chunk 1 (seed 0).
3. For every test row: `t0 = M_1`'s prediction, then `find_counterfactual(x0, M_1, ae, t0)`. CEM is unchanged.
4. For each counterfactual found: `valid_step{s}` = 1 if M_s does **not** predict t0 (only the predicted label counts).

**Columns of `drift_cf_results.csv`:** scenario, fold, instance_idx, true_label, predicted_class (= t0), found, new_predicted_class, proximity_l2, sparsity_n_features, plausibility_ae_mse, valid_step2..valid_step7.

**Columns of `cv_overview_phase2_drift.csv`** (written by `save_cv_overview`):
- The 10 Phase-1 columns:
  - scenario, fold, n_test, n_found, accuracy, malignant_recall, search_success_rate, mean_proximity_l2, mean_sparsity, mean_plausibility.
  - accuracy and malignant_recall belong to M_1.
  - n_found has its mean and std in the summary rows.
- `pct_valid_step2..7`
- `avg_n_still_valid`, `avg_n_invalid`, `avg_pct_still_valid`. These are filled only in the mean and std rows.
  - `avg_pct_still_valid` = per fold, the mean of the 6 `pct_valid_step` values; then the mean over the folds.
- `n_found_mal_to_ben`, `pct_valid_step7_mal_to_ben`, `n_found_ben_to_mal`, `pct_valid_step7_ben_to_mal`. The direction is named after t0, the class the patient is moved *away from*.

**Current results (the "before" numbers for the loss extension):**
- The counterfactuals are the same in A and B:
  - 191 found (38.2 per fold, std 6.2): 69 malignant → benign and 122 benign → malignant
  - success 33.6%, L2 1.181, sparsity 11.6, plausibility 0.288

| | A | B |
|---|---|---|
| still valid, average over steps 2–7 (`avg_pct_still_valid`) | 45.4% (std 9.7) | 43.9% (std 7.0) |
| still valid at step 7 (`pct_valid_step7`) | 44.2% | 46.1% |
| **malignant → benign, still valid at step 7** (mean of folds; pooled) | **23.7%**; 23.2% | **13.7%**; 13.0% |
| benign → malignant, still valid at step 7 (mean of folds; pooled) | 56.4%; 56.6% | 64.6%; 64.8% |

Pooled malignant → benign validity per step (2→7):
- A: 20.3, 27.5, 24.6, 31.9, 24.6, 23.2
- B: 27.5, 30.4, 31.9, 34.8, 26.1, 13.0

**Interpretation (documented in 4.5.4):**
- Overall, A and B don't differ, because the overall average hides the direction effect.
- In both scenarios the models lean further towards malignant over time. That breaks malignant → benign counterfactuals and helps benign → malignant ones. This is the **direction effect**.
- B adds about 10 points of extra damage to malignant → benign at step 7. The sign is consistent across folds: B is lower in 3 folds and equal in 2. That's about one std, so it's a tendency.
- The timing follows the drift plan: A's damage happens at step 2, B's at steps 6–7.
- About 55% of counterfactuals already break at step 2. They sit exactly on M_1's boundary (κ=0). The mean margin on M_1 was measured once at about 0.006 in probability, i.e. 50.3% vs 49.7%.
- **Target for the extension:** malignant → benign counterfactuals under drift (13.7% still valid at step 7 in B). Always report validity **by direction**.

---

## 7. Documentation map (`THESIS_documentation.txt`)

- **Chapters 1–2:** outline and template text (see the review findings in section 11).
- **Chapter 3:** Phase 1.
  - 3.4.3: hyperparameters, plus an honesty note that the values were not tuned
  - 3.9.x: evaluation details (balancing, NaN rule, CV)
  - 3.9.12: the baseline file layout and the supervisor's evaluation stance
- **Chapter 4:**
  - 4.1: definitions
  - 4.2.1–4.2.11: the design, including **4.2.11 Shared chunk 1**
  - 4.3: implementation
  - 4.4: simulation results
  - 4.5.1–4.5.7: the CF experiment (steps, columns, results, interpretation, caveats, overview file, earlier designs kept for the record)
  - **4.6: "Extending the Loss Function (under discussion, nothing implemented)".** This is where the next work gets documented, probably as new subsections 4.6.x or a new 4.7.
- The end of the file has placeholders for Chapters 5 and 6.

---

## 8. Tried and undone (don't reintroduce unless the user asks)

- **The first drift-term attempt** (an ensemble term with λ=150, K=10) was discarded entirely by the user, who reverted to a commit. If an ensemble term is chosen now, design it fresh with the user.
- **Linear B schedule (15% → 60%):** replaced by the convex one.
- **Retraining each step from scratch:** replaced by warm start.
- **Each scenario having its own chunk 1** (A flat 37%, B 10% → 90%): replaced by the shared chunk 1. Its results are kept in doc 4.5.7.
- **Columns removed by the user:**
  - In `drift_time_steps_overview.csv`: chunk_size, test_mean_p_malignant.
  - In the overview and results files: mean_future_validity, share_valid_all_future, future_validity (a column), avg_n_found (moved into n_found), avg_pct_invalid, pct_still_valid_<direction>.
- **Removed on 2026-11-19:**
  - a robustness-profile file (sparsity of valid vs invalid counterfactuals, stability/switch columns)
  - a long per-step validity file
  - a validity summary file
  - the `margin_m1` / `mean_margin_m1` columns, removed as if never added
- **Rejected designs:** fewer chunks (5–6) and leaving training rows unused.

---

## 9. Git state when this was written

- **Last commit:** `afdd4a5 before-adding-clearner-design-same-chunk-model-comapred-for-both-scenrios`.
- **Uncommitted (for the user to review or commit):** the shared-chunk-1 step.
  - `drift_simulation.py`
  - one comment line in `drift_cf_experiment.py`
  - the regenerated `drift_time_steps_overview.csv`, `drift_cf_results.csv` and `cv_overview_phase2_drift.csv`
  - Chapter 4 of the docs
  - this `Handoff.md`
- `cem_prototype.py` equals the last commit.
- Check `git status` first. The user may have committed in the meantime.

---

## 10. NEXT TASK: extend the loss function for drift robustness

**Goal:** add a term (or a change) to CEM's objective so that counterfactuals created at step 1 stay valid on M_2..M_7. In particular, raise malignant → benign validity under drift (B), then measure the cost in success rate, L2, sparsity and plausibility.

**Hard rules for any extension:**
1. **No look-ahead.** The search at step 1 may use only what exists at step 1: chunk 1, M_1, the autoencoder and the scaler. M_2..M_7 and chunks 2–7 are the held-out "future", used **only for evaluation**.
2. **The new term must stay in the autograd graph.** No `.item()`, `no_grad` or numpy inside it. This was the bug of the very first deleted prototype.
3. **The new criterion must also go into the best-δ selection score and into `_greedy_prune`'s validity check.** Otherwise pruning pushes the counterfactual straight back onto M_1's boundary and undoes the term.
4. **Weight 0 must reproduce vanilla CEM exactly.** Check that `drift_cf_results.csv` comes out byte-identical.
5. **Don't change Phase 1 or the vanilla files.** Write new outputs with new names (e.g. a new `RUN_LABEL` / a `cv_overview_phase2_<method>.csv` with the same columns) so they can be compared with `cv_overview_phase2_drift.csv` column by column.
6. **Evaluate both scenarios** on the same folds and the same pipeline, and report by direction.

**Options already discussed (doc 4.6 plus earlier chat; none implemented, the user and supervisor decide):**
1. **Ensemble validity term:** `λ·(1/K)·Σ_k f_κ(M_k; x+δ)` over K "plausible next models" built only from step-1 data, e.g. bootstrap resamples of chunk 1, or continued training of M_1 with different seeds or perturbed data.
2. **Worst-case version:** the max over the K models instead of the mean.
3. **Margin:** a larger κ, or a data-derived or direction-aware margin. For example, use the expected prior-shift log-odds as the margin in logit units.
4. **Trend extrapolation:** extrapolate the model from its recent changes (`ẑ = z_t + h(z_t − z_{t−1})`). This needs at least 2 past models, so counterfactuals would have to be created at step ≥ 2. That changes the experiment design.

5. **Weighted past models (supervisor suggestion, doc 4.6 option 4):** a weighted combination of the current and earlier models' predictions, e.g. linear weights (newest highest) over the last 1, 2, 3 or all models. Like option 4 above, it needs counterfactuals created at a later step. A read-only proxy check (doc 4.6, "Read-only check: combining past models") found that the equal mean of all available models was best in both scenarios and both directions (B mal→ben 31% → 41% on M_7, ben→mal 76% → 86%, +2–10% distance). Extrapolation was not better, and the boundary wobble from retraining is about as large as the drift trend. Still needed: a real CEM run, and a larger-κ control at equal distance.

**DECIDED (user decision): (b), the new term is written in LOGITS and vanilla f_κ stays in probabilities.** Background (from the review, see 11.1): f_κ uses softmax **probabilities**. That makes the validity gradient vanish for confident instances, and it's the reason 2/3 of the searches fail. A term written in probabilities would saturate the same way. Rejected: (a) keep probabilities for the new term too; (c) switch f_κ to logits everywhere (baseline change, Phase 1 and 2 re-run).

**Suggested way to proceed:**
1. Propose 1–2 concrete options with formulas, the parameters needed, the expected run time and the evaluation plan.
2. Get the user's choice.
3. Implement it in a new script, e.g. `drift_cf_robust.py`, that imports from the existing ones.
4. Do the λ=0 identity check.
5. Do a small parameter sweep (λ or κ) on the 5 folds.
6. Write the overview with the same columns.
7. Document it in Chapter 4.

---

## 11. Review findings (full code and docs review, 2026-11-19; nothing changed yet; discuss with the user)

### 11.1 Main finding: the search failures are fully explained by the softmax validity term

I checked this read-only on the shared M_1, all 5 folds, 569 test rows:
- **Every** search with M_1 confidence `p_t0 ≤ 0.9` succeeded (44 of 44).
- **Every** search with `p_t0 > 0.999` failed (0 of 301).
- In logits: all failures have a logit gap ≥ 4.5; all successes have a gap ≤ 5.8.

**Mechanism:** the gradient of `p_t0 − p_other` is proportional to p(1−p). For confident instances it's about 0, so `c·f_κ` (c=150) is weaker than the L1 pull (β=1.5) and δ stays near 0.

**Implications:**
- (a) The 66–68% failure rate is not random. It's a property of the probability-based f_κ. That supports the open hypothesis in doc 3.9.6 (balancing → more confident model → more failures).
- (b) The counterfactuals that are found exist only for the less confident, near-boundary patients.
- (c) This matters for any loss extension (section 10).
- It isn't documented in the thesis file yet. Propose adding it, with the user's approval.

### 11.2 Smaller code observations (all OK or already documented; listed for awareness)

- The selection score (`β·L1 + L2`) leaves out the AE term, while the loss includes it. This is documented in 3.9.9.
- No feature-range constraint: 2 of 2464 changed values in Phase 1 are negative, and 5 are outside the dataset's min/max. Not documented. A possible caveat line.
- This is not a strict "pertinent negative" in the paper's sense (the paper restricts perturbations). δ here is an unconstrained counterfactual in both directions. Worth one sentence in the thesis.
- Whether the test row's own prediction changes under later models is not checked (already a caveat in 4.5.5).
- `drift_cf_experiment.py` is stored with LF line endings, while the other files use CRLF (git warns). Harmless.

### 11.3 Documentation issues in Chapters 1–3 (outline text from early on; not fixed)

- **Line 3:** the title "Extending CEM with Drift-Awareness" doesn't match the official title.
- **3.2.2:**
  - "Target distribution: Balanced classes" is **wrong**: it's 37/63.
  - "Data splitting: 80/20" is outdated; it's now 5-fold CV (3.9.11).
- **3.1:** "We validate our implementation by reproducing original CEM results on Breast Cancer dataset" is **not done**. The original paper didn't use this dataset. Remove or rephrase.
- **3.3.2:** "L1 … Differentiable" (it's not differentiable at 0), "Counts all non-zero changes" (it sums magnitudes, it doesn't count), and "Without sparsity: explodes into infinity" are inaccurate.
- **3.3.2:** "f_κ … reward when prediction firmly flipped": with κ=0 nothing rewards going beyond the flip.
- **3.4.1:** the pseudocode says "logits = classifier(x0+δ)" and uses the margin on logits, but the code uses softmax probabilities.
- **3.3.3:** "validated on image datasets". The CEM paper also used tabular and fMRI data (check).
- **1.3.3 / 2.4.3:** "None explicitly consider model drift" and "No existing work combines explainability with drift robustness. You are first…" are **false**. There is a literature on counterfactuals that stay valid under model changes, for example:
  - Upadhyay et al. 2021 (ROAR)
  - Rawal et al. 2020 (recourse under data and model shifts)
  - Pawelczyk et al. (predictive multiplicity; probabilistically robust recourse)
  - Black et al. 2022 (consistent counterfactuals)
  - Dutta et al. 2022
  - Hamman et al. 2023
  - Jiang et al. 2023

  Verify each before citing. These are also natural related-work and baseline references for the loss extension.
- **2.3.1** defines data drift as covariate/feature shift, while the simulation is **label (prior) shift**. Add a sentence so the terms line up (4.2.2 already says label drift was chosen).

Everything else checked out:
- Chapter 3.9 and Chapter 4 match the code and the CSVs (numbers re-checked).
- Folds, scaler and seeds are as described.
- Determinism holds.
- No look-ahead in the CF experiment: the search uses only M_1, the chunk-1 autoencoder and the chunk-1 scaler.
