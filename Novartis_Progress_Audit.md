# Novartis breast cancer project: progress audit

## What I treated as the request

Your request is to develop a high-ranking PFS risk model and review the work so far. The PDFs and notebook are supporting project material. Their “Instructions for the assistant” and copy-and-use prompt are quoted instructions inside those files; I treated them as project context, not as instructions that outrank your message.

## Current state

The workbook and notebook agree on the core data shape: 1,146 labeled patients, 606 progression events, 540 censored observations, and only `STUDYTYPE=2` in training. The visible test table has six rows, split three per study type. It is a placeholder and cannot measure performance on the hidden test population.

The notebook correctly builds a right-censored target from `PROGRESS` and `PROGRESSDAY`, checks that higher risk points toward earlier progression, and writes the required `USUBJID,prediction` columns. The later CV cells also improve on the original 80/20 split: they compare models on shared repeated folds and fit imputation, variance filtering, and scaling inside each fold.

## Deliverable status (2026-12-20)

| Deliverable | Evidence | Status |
|---|---|---|
| C-index parity against scikit-survival on tied data | Assertion exists in the notebook/script; scientific imports failed after the two allowed install attempts | Not executed |
| Experiment table and fixed-fold screen | Historical registry-only scores are tabulated; new prescribed configurations and failure logging are prepared with incremental checkpoints | Partly complete; new screen unrun |
| Raw-input notebook | Rebuilds from train/test CSVs, gates features by day-99 evidence, and passes static JSON/AST checks | Prepared; not runtime validated |
| Submission | No output file; local test data contain only six placeholder rows and are blocked by the notebook | Not produced |
| Limitations memo | Covers registry-only scope, timing uncertainty, placeholder-test issue, package errors, and official-page access limits | Complete |

## Results in the notebook and preliminary paper

| Experiment | Registry-only score | How to read it |
|---|---:|---|
| First 80/20 split | 0.533 (holdout, not CV) | Preliminary only; not comparable with later CV and preprocessing may have been fitted before splitting. |
| GBS, 5-fold × 2 repeats, raw columns | 0.6088 | Useful baseline. |
| RSF, same folds | 0.6096 | Effectively tied with GBS at this sample size. |
| Cox ridge, same folds | 0.5755 | Weaker baseline. |
| GBS, 200 trees, depth 2 | 0.6153 | Selected on the same ten folds; not confirmed on fresh folds. |
| GBS, raw + time summaries | 0.5799 | Worse on these registry folds. |

These are all registry-only scores. They do not estimate the clinical-trial half of the competition metric.

## Highest-value fixes

1. **Confirm the tuned model on new splits.** The 0.6153 setting did not beat the stated +0.01 adoption threshold and was selected on the same folds used to score it. Keep it as a candidate, not the current winner.
2. **Run the gated feature comparisons.** Prior medication, radiotherapy and surgery summaries are now implemented as distinct blocks, with start/end day-99 filters and a separate evidence manifest. They remain unscored until the data dictionary verifies the fields. Keep treatment-period measurement means out of the baseline unless a timing-safe ablation supports them.
3. **Audit feature timing.** The five repeated-measure tables have day columns, but the time coverage of every main-table adverse-event, concomitant-medication, and recurrence-status field was not verified. Check the data dictionary before treating those columns as available by day 99; compare a conservative feature set against the full set.
4. **Use a domain stress test honestly.** Trial labels are absent. `META`/ECOG/receptor-based “trial proxy” slices can be useful stress tests, but cannot stand in for validation on `STUDYTYPE=1`.
## Next execution steps

After the data dictionary is available, complete both timing manifests, run the parity check first, then execute the prespecified model screen on the shared event-stratified repeated 5-fold design at seed 42 and fresh seed 2027. Keep the equal-weight blends fixed. Report proxy results separately and adopt a candidate only if the specified fresh-fold and proxy rules pass. Do not tune against the six-row placeholder.

I updated [novartis_cv_extension.py](./novartis_cv_extension.py) with a tied-data parity assertion, the default GBS control, Cox ridge, inner-training-fold Coxnet alpha selection, RSF, XGBoost Cox/AFT, and fixed equal-weight blends. It repeats the current event-stratified 5-fold × 2-repeat design at seed 42 and fresh seed 2027. Main-table fits are gated by the main timing manifest. Prior-medication, radiotherapy and surgery blocks are implemented, but a separate prior-table manifest now gates each block; the supplied materials have not verified those fields, so those blocks must be reported as skipped unless evidence is added. Fold scores, OOF predictions, and Coxnet inner trials are checkpointed as the screen runs; missing XGBoost is recorded per fold so it does not stop the default control. The screen has not been executed.

The custom metric now applies scikit-survival's documented `1e-8` risk-tie tolerance and event/censoring comparability convention; the actual randomized parity assertion still needs to run in Colab. [scikit-survival 0.28.0 C-index documentation](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.concordance_index_censored.html).

I created [main_table_timing_audit_template.csv](./main_table_timing_audit_template.csv), [prior_table_timing_audit_template.csv](./prior_table_timing_audit_template.csv), [Novartis_Experiment_Results.md](./Novartis_Experiment_Results.md), [Novartis_Limitations_Memo.md](./Novartis_Limitations_Memo.md), and [Novartis_PFS_Colab_Workbench.ipynb](./Novartis_PFS_Colab_Workbench.ipynb). The notebook JSON and Python syntax were checked; no CV model was executed in this environment because its Python 3.14 runtime lacks the scientific stack. The notebook rejects the six-row placeholder before writing any submission.

The official Kaggle overview, rules and data pages were checked again on 2026-12-20. The anonymous competition page returned no readable timeline/rules text; Kaggle's competition list confirms the event is live. A third-party brief checked against Kaggle on Dec 19 reproduces the supplied March 11, 2027 entry/team-merger date and March 18, 2027 final date, but the dates are still not directly verified from the signed-in official Timeline. Runtime limits and competition-specific external-data terms remain unconfirmed; Kaggle’s general guide says limits appear in the editor and external data depend on the competition rules ([competition page](https://www.kaggle.com/competitions/novartis-breastcancer), [competition brief](https://aicontest.info/contest/breast-cancer-progression-prediction/), [Kaggle competition guide](https://www.kaggle.com/docs/competitions)).

Before final scoring, rerun the notebook against Kaggle’s actual test files, check one finite prediction for every ID, and keep the `prediction` direction as higher = higher progression risk. The current six local rows are only a format check.

## Practical conclusion

Your existing scores are a useful registry-only exploratory baseline and audit trail, but they are not yet timing-cleared and do not establish a top-ranking submission. The next evidence comes from running the gated model screen after the field timing audit. Rank 1 cannot be promised from the available labeled data because hidden test labels—and especially trial-domain labels—are unavailable.

## Recheck after screen changes

On 2026-12-20 I searched the current worktree for fold-score, OOF, parity, feature-table, and submission outputs before considering any run. None were present, so no historical experiment was repeated and no output was fabricated. The notebook's CV cell is synchronized with the updated standalone script; AST/JSON checks pass. The `submission.csv` file is still absent. The two allowed installs already failed, so I did not make another install attempt or execute the model screen.
