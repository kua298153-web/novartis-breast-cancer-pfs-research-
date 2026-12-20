# Experiment results available from the supplied notebook and paper

All scores below use registry patients (`STUDYTYPE=2`); CV rows are **registry-only CV**, not the full competition metric. The earlier 80/20 result is a registry-only holdout score, not CV. The supplied labeled data contain no `STUDYTYPE=1` patients. The reported fold design for the main comparison is repeated, event-stratified 5-fold CV, 2 repeats, seed 42. Median imputation, variance filtering and scaling in that later pipeline were refit inside each fold.

“Not reported” means the supplied notebook/PDF did not include that statistic. I recovered the fold SD values for the historical GBS/Cox penalty search from saved output in the supplied notebook extract (cell 22); that cell prints means and SDs but not paired fold wins or pooled OOF values. I have not reconstructed those missing results.

**Timing caveat:** the earlier main-table and longitudinal CV scores were reported before a field-level day-99 audit. Treat them as exploratory registry-only CV, not as confirmed leakage-safe performance. In particular, adverse-event, concomitant-medication and recurrence-status timing is unverified, and the historical longitudinal summaries are not all proven to use only records through day 99. The new gated screen has not run, so there is no day-99-verified result yet.

| Experiment | Mean fold C | Fold SD | Pooled OOF C | Wins vs default GBS | Fold design / status |
|---|---:|---:|---|---:|---|
| Earlier GBS prototype, 414 engineered columns | 0.533 (holdout, not CV) | Not reported | Not reported | Not reported | Single random registry-only 80/20 split; preprocessing may have been fitted before splitting; not comparable with later CV |
| Earlier GBS, 502-column feature matrix | 0.5881 | 0.0318 | 0.5891 / 0.5794 | Not reported | Repeated 5-fold × 2, event-stratified, seed 42; different feature matrix from the 291-column comparison |
| Earlier RSF, 502-column feature matrix | 0.5784 | 0.0303 | 0.5832 / 0.5706 | 3/10 vs earlier GBS | Same earlier 502-column folds |
| Earlier Cox ridge, 502-column feature matrix | 0.5771 | 0.0158 | 0.5728 / 0.5795 | 5/10 vs earlier GBS | Same earlier 502-column folds; different feature matrix from current benchmark |
| GBS default: 100 trees, depth 3, learning rate 0.05, leaf 1 | 0.6088 | 0.0193 | 0.6018 / 0.6109 (repeats 1 / 2) | Control | Registry-only; repeated 5-fold × 2, event-stratified, seed 42 |
| Random Survival Forest: 300 trees, leaf 15 | 0.6096 | 0.0171 | 0.6069 / 0.6134 | 5/10 | Same folds as default |
| Cox ridge, alpha 10 | 0.5755 | 0.0274 | 0.5799 / 0.5710 | 2/10 | Same folds as default |
| GBS tuned candidate: 200 trees, depth 2, learning rate 0.05 | 0.6153 | 0.0193 | Not reported | Not reported | Selected on these same folds; not confirmed |
| GBS: 200 trees, depth 3, learning rate 0.05 | 0.6143 | 0.0185 | Not reported | Not reported | Same tuning folds; not confirmed |
| GBS: 100 trees, depth 2, learning rate 0.05 | 0.6141 | 0.0191 | Not reported | Not reported | Same tuning folds; not confirmed |
| GBS: 200 trees, depth 2, learning rate 0.02 | 0.6129 | 0.0176 | Not reported | Not reported | Same tuning folds; not confirmed |
| GBS: 200 trees, depth 3, learning rate 0.02 | 0.6098 | 0.0197 | Not reported | Not reported | Same tuning folds; not confirmed |
| GBS default: 100 trees, depth 3, learning rate 0.05 | 0.6088 | 0.0193 | 0.6018 / 0.6109 | Control | Same tuning folds |
| GBS: 100 trees, depth 3, learning rate 0.02 | 0.6074 | 0.0241 | Not reported | Not reported | Same tuning folds; not confirmed |
| GBS: 100 trees, depth 2, learning rate 0.02 | 0.6035 | 0.0157 | Not reported | Not reported | Same tuning folds; not confirmed |
| Cox ridge, alpha 0.1 | 0.5684 | 0.0276 | Not reported | Not reported | Same tuning folds; numerical overflow warning |
| Cox ridge, alpha 1 | 0.5722 | 0.0279 | Not reported | Not reported | Same tuning folds; numerical overflow warning |
| Cox ridge, alpha 100 | 0.5801 | 0.0218 | Not reported | Not reported | Same tuning folds; not confirmed |
| GBS, raw + HISTORY summaries | 0.6095 | Not reported | Not reported | 4/10 | Same 10 folds; near-neutral change from raw 0.6088 |
| GBS, raw + TREATMENT summaries | 0.5845 | Not reported | Not reported | 2/10 | Same 10 folds; lower than raw |
| GBS, raw + all 249 longitudinal summaries | 0.5799 | Not reported | Not reported | 2/10 | Same 10 folds; lower than raw |
| GBS, raw + time-aware features with <=20% missingness | 0.5911 | Not reported | Not reported | 1/10 | Same 10 folds; lower than raw |
| GBS, raw + TREATMENT excluding schedule | 0.5857 | Not reported | Not reported | 2/10 | Same 10 folds; lower than raw |
| GBS, raw + TREATMENT summary-only | 0.5863 | Not reported | Not reported | 1/10 | Same 10 folds; lower than raw |
| GBS, raw + TREATMENT schedule-only | 0.6089 | Not reported | Not reported | 5/10 | Same 10 folds; near-neutral |
| Earlier 502-column GBS, raw + all time-aware summaries | 0.5801 | 0.0303 | 0.5821 / 0.5717 | 3/10 vs earlier raw GBS | Repeated 5-fold × 2, event-stratified, seed 42; distinct feature matrix/aggregation than the 249-column ablation above |
| Earlier six-row local submission | Not evaluated | — | — | — | Risk-score file-format check against placeholder IDs only; not used for validation or tuning |
| Custom C-index vs scikit-survival on tied data | Not run | — | — | — | New `1e-8` tied-time/risk parity assertion is implemented but unexecuted; the earlier saved “perfect=1, reversed=0” output is only a direction sanity check, not package parity |
| XGBoost Cox | Not run | — | — | — | Candidate in updated script; timing manifest required |
| XGBoost AFT | Not run | — | — | — | Candidate in updated script; timing manifest required |
| Coxnet with inner-fold alpha tuning | Not run | — | — | — | Candidate in updated script; timing manifest required |
| Prespecified XGBoost and four-model blends | Not run | — | — | — | Candidates in updated script; timing manifest required |
| Prior medication / radiotherapy / surgery feature blocks | Not run | — | — | — | No day-99 verified dictionary fields supplied; do not score yet |
| Fresh-seed confirmation for tuned GBS | Not run | — | — | — | Required before adoption; proxy slice also required |

## Configuration accounting

The counts below separate completed historical trials from code that has only been prepared. Every reported score in this file comes from registry patients (`STUDYTYPE=2`); no full competition score or official evaluator result is available.

| Search/screen | Configurations tried or prespecified | Execution status |
|---|---:|---|
| Historical GBS tuning | 8 parameter combinations, including the default; settings are listed in the table above | Run on the same seed-42 folds used for selection; not confirmation |
| Historical Cox ridge penalty search | 4 alpha values: 0.1, 1, 10, 100 | Run on the 291-column seed-42 folds; alpha 0.1 and 1 had numerical overflow warnings |
| Earlier 502-column screen | 3 models: GBS, RSF, Cox ridge; plus one GBS time-summary ablation | Run; separate feature matrix and not directly comparable with the 291-column screen |
| 291-column raw baseline | 3 models: default GBS, RSF, Cox ridge | Run on identical 10 folds |
| 291-column longitudinal/treatment ablations | 7 variants shown in the table above | Run on identical 10 folds |
| Metric parity fixtures | 20 synthetic fixtures with tied event times, exact risk ties, and risks within `1e-8` | Implemented, not run in this runtime |
| New fixed model screen | 4 pipeline settings (default GBS, tuned GBS candidate, RSF, Cox ridge), 5 Coxnet alpha candidates, 2 XGBoost objectives, and 2 fixed equal-weight blends: 13 prespecified candidates total | Implemented, not run; run only after metric parity and timing gates pass |
| Coxnet nested tuning fits | 5 alpha candidates × 3 inner folds × 10 outer folds × 2 seeds = 300 inner model fits, plus 20 selected-alpha outer refits | Planned by the code, not executed |
| Main-field timing ablations | Up to 3 verified-field removals plus the verified-field control | Implemented; no suspicious field is eligible until the manifest cites day-99 evidence |
| Prior MED/RAD/SUR blocks | 3 blocks plus the raw baseline | Implemented behind the separate prior-table timing manifest; not scored without verified fields |

The new screen uses fixed model parameters apart from Coxnet's inner-fold penalty selection. The XGBoost settings are fixed at 300 boosting rounds per objective to limit compute; this is not a searched round count. Any configuration that fails in Colab must be recorded with its error and excluded from score comparisons rather than silently omitted.

The screen now checkpoints fold scores, completed validation predictions, pooled-repeat scores, Coxnet inner-fold trials, and feature-block ablations as each unit completes. If the XGBoost import fails, Cox/AFT and dependent blends are recorded as failed per fold while other configurations continue. In the notebook, parity runs on execution and the heavier CV screen is off by default; set `RUN_CV_SCREEN=True` for research runs after documenting feature timing. These are code-path safeguards; the new screen has not run, so they are not experiment results.

**Runtime setup failures (not model scores):** binary-wheel installation with `scikit-learn==1.9.1` stopped with `No matching distribution found for scikit-learn==1.9.1`. The second allowed, unpinned attempt stopped with `No matching distribution found for scikit-learn`. The install-attempt limit has been reached; no model screen or parity check ran after those failures.

## Adoption decision

No change has satisfied the stated fresh-seed rule. Keep the default GBS as the provisional control; do not call it leakage-safe or final until the time-availability audit is complete. The 0.6153 tuned GBS result is an in-sample model-selection result on the tuning folds and remains unconfirmed.

## What is still missing

- An executed parity output from the Colab runtime.
- A field-level data dictionary or equivalent official timing evidence to complete the manifest.
- Executed metric parity and identical-fold results for XGBoost Cox/AFT, Coxnet, fixed blends, and any prior-therapy blocks that pass the day-99 evidence gate.
- Fresh-seed results and a trial-proxy comparison for finalists.
- A final notebook run against the real scoring test data and the resulting checked `submission.csv`.
