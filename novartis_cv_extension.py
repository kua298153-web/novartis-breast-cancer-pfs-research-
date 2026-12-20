"""Leakage-aware model screen for the Novartis PFS competition.

Run in Colab after extracting the competition archive to /content/novartis_data,
or in Kaggle where the data folder contains train.csv. This is a CV experiment,
not a final submission generator. Main-table and prior-table fields are used
only when their day-99 availability is documented in separate manifests.

The screen reproduces the notebook's repeated five-fold event-stratified design
(two repeats, seed 42), then repeats it with a fresh seed (2027). Preprocessing
is refit inside each fold. It does not estimate STUDYTYPE=1 performance because
the labeled data contain no patients from that domain. Day-99 eligibility of
the main-table event/count fields still requires a data-dictionary audit.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis

try:
    from sksurv.util import Surv
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
    from sksurv.metrics import concordance_index_censored
except ImportError as exc:
    raise ImportError(
        "Install scikit-survival in the Colab runtime first: "
        "!pip -q install scikit-survival"
    ) from exc

try:
    import xgboost as xgb
    XGB_IMPORT_ERROR = ""
except ImportError as exc:
    xgb = None
    XGB_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


# ---------- Configuration ----------
DATA_CANDIDATES = [
    Path("/content/novartis_data"),
    Path("/kaggle/input/novartis-breastcancer"),
]
MANIFEST_NAME = "main_table_timing_audit.csv"
PRIOR_MANIFEST_NAME = "prior_table_timing_audit.csv"
N_SPLITS = 5
N_REPEATS = 2
SEEDS = [42, 2027]  # 42 reproduces the screen; 2027 is a fresh-seed check
N_BOOST_ROUNDS = 300
TIED_TOL = 1e-8
HORIZON_DAY = 99
OUTPUT_ROOT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/content")
OUTPUT_DIR = OUTPUT_ROOT / "novartis_cv"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_checkpoint(rows, filename):
    """Atomically persist all results collected so far for an experiment."""
    if not rows:
        return
    path = OUTPUT_DIR / filename
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def locate_data_dir():
    for path in DATA_CANDIDATES:
        if (path / "train.csv").is_file():
            return path
    tried = "\n".join(f"  - {p}" for p in DATA_CANDIDATES)
    raise FileNotFoundError(
        "Could not find train.csv. Extract the competition archive so that "
        f"train.csv is in one of these folders:\n{tried}"
    )


def competition_c_index(risk, time, event):
    """Harrell C with the competition's higher-risk-is-earlier convention."""
    risk = np.asarray(risk, dtype=float).reshape(-1)
    time = np.asarray(time, dtype=float).reshape(-1)
    event = np.asarray(event, dtype=bool).reshape(-1)
    if not (len(risk) == len(time) == len(event)):
        raise ValueError("risk, time, and event must have the same length")
    if not np.isfinite(risk).all():
        raise ValueError("risk predictions contain NaN or infinity")

    concordant = 0.0
    comparable = 0
    for i in np.flatnonzero(event):
        later_or_censored_tie = (time > time[i]) | (
            (time == time[i]) & (~event)
        )
        js = np.flatnonzero(later_or_censored_tie)
        if len(js) == 0:
            continue
        comparable += len(js)
        risk_difference = risk[i] - risk[js]
        concordant += np.sum(risk_difference > TIED_TOL)
        concordant += 0.5 * np.sum(np.abs(risk_difference) <= TIED_TOL)
    return float(concordant / comparable) if comparable else float("nan")


def metric_parity_check(seed=2027, n=257, repeats=20):
    """Compare our metric with scikit-survival on tied random fixtures."""
    rng = np.random.default_rng(seed)
    largest_difference = 0.0
    for _ in range(repeats):
        # Discrete support deliberately creates tied times and tied risks.
        time = rng.integers(1, 18, size=n).astype(float)
        event = rng.integers(0, 2, size=n).astype(bool)
        risk = rng.integers(-4, 5, size=n).astype(float)
        # Include tolerance ties as well as exact ties.
        near_ties = rng.random(n) < 0.25
        risk[near_ties] += 5e-9
        ours = competition_c_index(risk, time, event)
        reference = concordance_index_censored(event, time, risk)[0]
        difference = abs(ours - float(reference))
        largest_difference = max(largest_difference, difference)
        if difference > 1e-12:
            raise AssertionError(
                "C-index parity failed: "
                f"custom={ours:.16f}, scikit-survival={reference:.16f}"
            )
    print(
        f"Metric parity PASS: {repeats} tied random fixtures; "
        f"maximum absolute difference={largest_difference:.3g}"
    )
    return largest_difference


def normalize_within_fold(values):
    """Keep OOF risk scales comparable when pooling separate fold models."""
    values = np.asarray(values, dtype=float).reshape(-1)
    sd = float(np.std(values))
    if sd < 1e-12:
        return np.zeros_like(values)
    return (values - float(np.mean(values))) / sd


def make_survival_pipelines(seed):
    def preprocessing():
        return [
            SimpleImputer(strategy="median", keep_empty_features=True),
            VarianceThreshold(threshold=0.005),
            StandardScaler(),
        ]

    return {
        "GBSA-tuned-candidate": lambda: make_pipeline(
            *preprocessing(),
            GradientBoostingSurvivalAnalysis(
                loss="coxph",
                n_estimators=200,
                learning_rate=0.05,
                max_depth=2,
                min_samples_leaf=1,
                random_state=seed,
            ),
        ),
        "GBSA-default": lambda: make_pipeline(
            *preprocessing(),
            GradientBoostingSurvivalAnalysis(
                loss="coxph",
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=1,
                random_state=seed,
            ),
        ),
        "RSF": lambda: make_pipeline(
            *preprocessing(),
            RandomSurvivalForest(
                n_estimators=300,
                min_samples_leaf=15,
                max_features="sqrt",
                n_jobs=2,
                random_state=seed,
            ),
        ),
        "Cox-ridge": lambda: make_pipeline(
            *preprocessing(),
            CoxPHSurvivalAnalysis(alpha=10.0),
        ),
    }


def fit_predict_coxnet_tuned(x, event, time, train_idx, valid_idx, seed,
                             trial_rows=None, outer_repeat=None, outer_fold=None):
    """Tune alpha only on inner splits of the outer training fold."""
    alpha_grid = [0.1, 0.03, 0.01, 0.003, 0.001]
    inner = RepeatedStratifiedKFold(
        n_splits=3, n_repeats=1, random_state=seed
    )
    inner_splits = list(
        inner.split(np.zeros(len(train_idx)), event[train_idx])
    )
    y_outer = Surv.from_arrays(
        event=event[train_idx], time=time[train_idx]
    )
    alpha_scores = []
    warning_messages = []

    for alpha in alpha_grid:
        scores = []
        alpha_failed = False
        for inner_fold, (inner_train, inner_valid) in enumerate(inner_splits, start=1):
            try:
                pipeline = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    VarianceThreshold(threshold=0.005),
                    StandardScaler(),
                    CoxnetSurvivalAnalysis(
                        l1_ratio=0.5, alphas=[alpha], max_iter=100000
                    ),
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    pipeline.fit(x[train_idx[inner_train]], y_outer[inner_train])
                warning_text = " | ".join(str(w.message) for w in caught)[:500]
                if warning_text:
                    warning_messages.append(warning_text)
                risk = np.asarray(
                    pipeline.predict(x[train_idx[inner_valid]]), dtype=float
                ).reshape(-1)
                score = competition_c_index(
                    risk,
                    time[train_idx[inner_valid]],
                    event[train_idx[inner_valid]],
                )
                scores.append(score)
                if trial_rows is not None:
                    trial_rows.append({
                        "seed": seed, "outer_repeat": outer_repeat,
                        "outer_fold": outer_fold, "alpha": alpha,
                        "inner_fold": inner_fold,
                        "status": "WARN" if warning_text else "OK",
                        "c_index": score, "error": "", "warnings": warning_text,
                    })
                    save_checkpoint(trial_rows, "coxnet_inner_trials.csv")
            except Exception as exc:
                alpha_failed = True
                if trial_rows is not None:
                    trial_rows.append({
                        "seed": seed, "outer_repeat": outer_repeat,
                        "outer_fold": outer_fold, "alpha": alpha,
                        "inner_fold": inner_fold, "status": "FAILED",
                        "c_index": np.nan,
                        "error": f"{type(exc).__name__}: {exc}"[:500],
                        "warnings": "",
                    })
                    save_checkpoint(trial_rows, "coxnet_inner_trials.csv")
                break
        if scores and not alpha_failed:
            alpha_scores.append((float(np.nanmean(scores)), alpha))
    if not alpha_scores:
        raise RuntimeError("All Coxnet alpha configurations failed inner-fold fitting")

    chosen_alpha = max(alpha_scores, key=lambda row: row[0])[1]
    final_pipeline = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        VarianceThreshold(threshold=0.005),
        StandardScaler(),
        CoxnetSurvivalAnalysis(
            l1_ratio=0.5, alphas=[chosen_alpha], max_iter=100000
        ),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        final_pipeline.fit(x[train_idx], y_outer)
    warning_text = " | ".join(str(w.message) for w in caught)[:500]
    if warning_text:
        warning_messages.append(warning_text)
    risk = np.asarray(final_pipeline.predict(x[valid_idx]), dtype=float).reshape(-1)
    return risk, float(chosen_alpha), " | ".join(warning_messages)[:2000]


def xgb_parameters(objective, seed):
    common = {
        "tree_method": "hist",
        "max_depth": 2,
        "eta": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 15,
        "lambda": 10.0,
        "seed": seed,
        "nthread": 2,
        "verbosity": 0,
        "objective": objective,
    }
    if objective == "survival:aft":
        common.update(
            {
                "aft_loss_distribution": "normal",
                "aft_loss_distribution_scale": 1.0,
            }
        )
    return common


def fit_predict_xgb(name, x_train, x_valid, time, event, train_idx, valid_idx, seed):
    if xgb is None:
        raise ImportError(f"XGBoost import failed: {XGB_IMPORT_ERROR}")
    dtrain = xgb.DMatrix(x_train[train_idx], missing=np.nan)
    dvalid = xgb.DMatrix(x_valid[valid_idx], missing=np.nan)

    if name == "XGB-Cox":
        # XGBoost's Cox objective encodes censored follow-up with negative time.
        signed_time = np.where(event[train_idx], time[train_idx], -time[train_idx])
        dtrain.set_label(signed_time.astype(float))
        booster = xgb.train(
            xgb_parameters("survival:cox", seed),
            dtrain,
            num_boost_round=N_BOOST_ROUNDS,
            verbose_eval=False,
        )
        # Cox predictions are hazard scores: larger means higher risk.
        return booster.predict(dvalid)

    if name == "XGB-AFT":
        lower = time[train_idx].astype(float)
        upper = np.where(event[train_idx], lower, np.inf).astype(float)
        dtrain.set_float_info("label_lower_bound", lower)
        dtrain.set_float_info("label_upper_bound", upper)
        booster = xgb.train(
            xgb_parameters("survival:aft", seed),
            dtrain,
            num_boost_round=N_BOOST_ROUNDS,
            verbose_eval=False,
        )
        # AFT margin increases with survival time, so negate it for risk.
        return -booster.predict(dvalid, output_margin=True)

    raise ValueError(f"Unsupported XGBoost model: {name}")


def prior_event_block(data_dir, filename, start_col, subject_ids, code_cols,
                      verified_columns, end_col=None):
    """Summarize dated prior-event records using only records observed by Day 99.

    Response/reason fields are deliberately omitted because their measurement
    time is not established by the supplied files.
    """
    table_name = filename.removesuffix(".csv")
    if start_col not in verified_columns:
        return None
    path = data_dir / "train" / filename
    if not path.is_file():
        return None
    records = pd.read_csv(path, low_memory=False)
    if "USUBJID" not in records or start_col not in records:
        raise ValueError(f"{filename} needs USUBJID and {start_col}")
    records[start_col] = pd.to_numeric(records[start_col], errors="coerce")
    records = records.loc[
        records[start_col].notna() & records[start_col].le(HORIZON_DAY)
    ].copy()
    prefix = filename.removesuffix(".csv").upper()
    grouped = records.groupby("USUBJID", sort=False)
    block = pd.DataFrame(index=pd.Index(subject_ids, name="USUBJID"))
    block[f"{prefix}_N"] = grouped.size()
    for stat in ("min", "max", "mean"):
        block[f"{prefix}_{start_col}_{stat.upper()}"] = getattr(
            grouped[start_col], stat
        )()

    if end_col and end_col in verified_columns and end_col in records:
        records[end_col] = pd.to_numeric(records[end_col], errors="coerce")
        clipped_end = records[end_col].clip(upper=HORIZON_DAY)
        records[f"{end_col}_DAY99"] = clipped_end
        records[f"{prefix}_DURATION_DAY99"] = (
            clipped_end - records[start_col]
        ).clip(lower=0)
        by_id = records.groupby("USUBJID", sort=False)
        for col in (f"{end_col}_DAY99", f"{prefix}_DURATION_DAY99"):
            for stat in ("mean", "max"):
                block[f"{prefix}_{col}_{stat.upper()}"] = getattr(
                    by_id[col], stat
                )()

    for code_col in code_cols:
        if code_col not in verified_columns:
            continue
        if code_col not in records:
            continue
        values = records[code_col].fillna("__MISSING__").astype(str)
        counts = (
            records.assign(_code=values)
            .groupby(["USUBJID", "_code"], sort=False)
            .size()
            .unstack(fill_value=0)
        )
        counts.columns = [f"{prefix}_{code_col}_{v}_N" for v in counts.columns]
        block = block.join(counts, how="left")

    count_cols = [c for c in block.columns if c.endswith("_N")]
    block[count_cols] = block[count_cols].fillna(0)
    return block.reindex(subject_ids)


def run_verified_main_field_ablations(feature_frame, event, time, seeds, safe_columns):
    """Ablate suspicious main-table families only after timing verification."""
    families = {
        "AE_SAE_CTC": lambda c: c == "AEACNRIB" or c.startswith(("SAE", "CTC")),
        "Concomitant_medication": lambda c: c == "CMCOUNT" or c.startswith("CMATC_"),
        "Recurrence_status": lambda c: c.startswith("RECSTATUS"),
    }
    encoded = pd.get_dummies(feature_frame, dummy_na=True, dtype=float)
    encoded = encoded.apply(pd.to_numeric, errors="coerce")
    all_x = encoded.to_numpy(dtype=float)
    proxy_mask = None
    if "META" in safe_columns:
        proxy_mask = pd.to_numeric(feature_frame["META"], errors="coerce").eq(1).fillna(False).to_numpy()
        if int(proxy_mask.sum()) < 20:
            proxy_mask = None
    config = {"ALL_VERIFIED": all_x}
    for name, matcher in families.items():
        raw_group = [col for col in safe_columns if matcher(col)]
        encoded_group = [
            col for col in encoded.columns
            if any(col == raw or col.startswith(raw + "_") for raw in raw_group)
        ]
        if encoded_group:
            config[f"WITHOUT_{name}"] = encoded.drop(columns=encoded_group).to_numpy(dtype=float)

    fold_rows = []
    pooled_rows = []
    for seed in seeds:
        splitter = RepeatedStratifiedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed
        )
        splits = list(splitter.split(np.zeros(len(event)), event))
        for set_name, matrix in config.items():
            oof = np.full((N_REPEATS, len(event)), np.nan)
            for split_index, (tr, va) in enumerate(splits):
                repeat = split_index // N_SPLITS
                fold = split_index % N_SPLITS + 1
                model = make_survival_pipelines(seed)["GBSA-default"]()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(
                        matrix[tr], Surv.from_arrays(event=event[tr], time=time[tr])
                    )
                risk = np.asarray(model.predict(matrix[va]), dtype=float)
                oof[repeat, va] = normalize_within_fold(risk)
                fold_rows.append({
                    "seed": seed, "repeat": repeat + 1, "fold": fold,
                    "feature_set": set_name,
                    "c_index": competition_c_index(risk, time[va], event[va]),
                    "n_features": int(matrix.shape[1]),
                })
                save_checkpoint(fold_rows, "main_field_ablation_folds.csv")
            for repeat in range(N_REPEATS):
                pooled_rows.append({
                    "seed": seed, "repeat": repeat + 1,
                    "feature_set": set_name,
                    "pooled_oof_c": competition_c_index(oof[repeat], time, event),
                    "trial_proxy_c": (
                        competition_c_index(oof[repeat][proxy_mask], time[proxy_mask], event[proxy_mask])
                        if proxy_mask is not None else np.nan
                    ),
                })
                save_checkpoint(pooled_rows, "main_field_ablation_pooled_oof.csv")

    folds = pd.DataFrame(fold_rows)
    pooled = pd.DataFrame(pooled_rows)
    summary = (
        folds.groupby("feature_set")["c_index"]
        .agg(mean_fold_c="mean", fold_sd="std")
        .reset_index()
        .merge(
            pooled.groupby("feature_set")["pooled_oof_c"]
            .agg(mean_pooled_oof_c="mean", sd_pooled_oof_c="std")
            .reset_index(),
            on="feature_set",
        )
        .merge(
            pooled.groupby("feature_set")["trial_proxy_c"]
            .agg(mean_trial_proxy_c="mean", sd_trial_proxy_c="std")
            .reset_index(),
            on="feature_set",
        )
    )
    paired = folds.pivot_table(
        index=["seed", "repeat", "fold"], columns="feature_set", values="c_index"
    )
    summary["wins_vs_all_verified"] = summary["feature_set"].map(
        lambda name: "control" if name == "ALL_VERIFIED" else
        f"{int((paired[name] > paired['ALL_VERIFIED']).sum())}/{len(paired)}"
    )
    fresh_fold = paired.loc[paired.index.get_level_values("seed") == 2027]
    summary["fresh_wins_vs_all_verified"] = summary["feature_set"].map(
        lambda name: "control" if name == "ALL_VERIFIED" else
        f"{int((fresh_fold[name] > fresh_fold['ALL_VERIFIED']).sum())}/{len(fresh_fold)}"
    )
    fresh_delta = fresh_fold.drop(columns="ALL_VERIFIED").sub(
        fresh_fold["ALL_VERIFIED"], axis=0
    ).mean()
    summary["fresh_mean_delta_vs_all_verified"] = summary["feature_set"].map(
        lambda name: 0.0 if name == "ALL_VERIFIED" else fresh_delta.get(name, np.nan)
    )
    fresh_pooled = pooled.loc[pooled["seed"] == 2027].groupby("feature_set")["trial_proxy_c"].mean()
    summary["proxy_delta_vs_all_verified_fresh"] = summary["feature_set"].map(
        lambda name: 0.0 if name == "ALL_VERIFIED" else
        (fresh_pooled.get(name, np.nan) - fresh_pooled.get("ALL_VERIFIED", np.nan))
    )
    summary["confirmation"] = summary.apply(
        lambda row: "control" if row["feature_set"] == "ALL_VERIFIED" else (
            "keep_default" if row["fresh_mean_delta_vs_all_verified"] < 0.01
            or int(str(row["fresh_wins_vs_all_verified"]).split("/")[0]) < 7
            else "proxy_unavailable_or_worse"
        ), axis=1,
    )
    if proxy_mask is not None:
        summary.loc[summary["feature_set"] != "ALL_VERIFIED", "confirmation"] = summary.loc[
            summary["feature_set"] != "ALL_VERIFIED"
        ].apply(
            lambda row: "provisional_pass_requires_review"
            if row["fresh_mean_delta_vs_all_verified"] >= 0.01
            and int(str(row["fresh_wins_vs_all_verified"]).split("/")[0]) >= 7
            and pd.notna(row["proxy_delta_vs_all_verified_fresh"])
            and row["proxy_delta_vs_all_verified_fresh"] >= 0.0
            else "keep_default", axis=1
        )
    folds.to_csv(OUTPUT_DIR / "main_field_ablation_folds.csv", index=False)
    pooled.to_csv(OUTPUT_DIR / "main_field_ablation_pooled_oof.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "main_field_ablation_summary.csv", index=False)
    print("\nRegistry-only main-table timing-family ablations (verified fields only):")
    print(summary.round(4).to_string(index=False))
    print("Verified suspicious fields by group:", {
        name: [col for col in safe_columns if matcher(col)]
        for name, matcher in families.items()
    })


def run_prior_block_ablation(data_dir, train, event, time, base_x, seeds,
                             proxy_mask=None, prior_manifest=None):
    """Score each day-99-cut prior-history block on identical default-GBS folds."""
    ids = train["USUBJID"].to_numpy()
    blocks = {"BASE": np.empty((len(ids), 0), dtype=float)}
    status_rows = []
    table_specs = [
        ("PriorMED", "PriorMED.csv", "PTMEDSTARTDAY", "PTMEDENDDAY",
         ["PTMEDNAM", "PTMEDSET"]),
        ("PriorRAD", "PriorRAD.csv", "RADIOSTARTDAY", "RADIOENDDAY",
         ["RADIOSET", "RADIOLOC"]),
        ("PriorSUR", "PriorSUR.csv", "SURGERYDAY", None,
         ["SURGERYRESIDIS"]),
    ]
    for table, filename, start_col, end_col, code_cols in table_specs:
        verified = set()
        if prior_manifest is not None and not prior_manifest.empty:
            rows = prior_manifest.loc[
                prior_manifest["table"].astype(str).eq(table)
                & prior_manifest["verified_by_day_99"].astype(str).str.upper().eq("YES")
                & pd.to_numeric(prior_manifest["availability_day"], errors="coerce").le(HORIZON_DAY)
                & prior_manifest["evidence_source"].fillna("").astype(str).str.strip().ne(""),
                "column",
            ]
            verified = set(rows.astype(str))
        block = prior_event_block(
            data_dir, filename, start_col, ids, code_cols, verified,
            end_col=end_col,
        )
        if block is None:
            status_rows.append({
                "feature_block": f"BASE+{table}", "status": "SKIPPED_UNVERIFIED_OR_MISSING",
                "reason": f"{start_col} and its day-99 evidence are required",
            })
            continue
        added = block.to_numpy(dtype=float)
        blocks[f"BASE+{table}"] = added
        status_rows.append({
            "feature_block": f"BASE+{table}", "status": "ELIGIBLE_FOR_CV",
            "reason": f"derived only from verified fields: {sorted(verified)}",
        })
    pd.DataFrame(status_rows).to_csv(OUTPUT_DIR / "prior_block_status.csv", index=False)
    if len(blocks) == 1:
        print("Prior MED/RAD/SUR blocks skipped: no start-day field has verified day-99 availability.")
        pd.DataFrame([{
            "feature_block": f"BASE+{table}", "status": "SKIPPED_UNVERIFIED_OR_MISSING",
            "reason": "No documented day-99 prior-table fields; no score was computed.",
        } for table, *_ in table_specs]).to_csv(
            OUTPUT_DIR / "prior_block_summary.csv", index=False
        )
        return
    block_rows = []
    pooled_rows = []
    predictions = {}

    for seed in seeds:
        splitter = RepeatedStratifiedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed
        )
        splits = list(splitter.split(np.zeros(len(train)), event))
        for block_name, block_x in blocks.items():
            matrix = (
                base_x if block_x.shape[1] == 0
                else np.hstack([base_x, block_x])
            )
            pred = np.full((N_REPEATS, len(train)), np.nan)
            for split_index, (tr, va) in enumerate(splits):
                repeat = split_index // N_SPLITS
                fold = split_index % N_SPLITS + 1
                model = make_survival_pipelines(seed)["GBSA-default"]()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(matrix[tr], Surv.from_arrays(event=event[tr], time=time[tr]))
                risk = np.asarray(model.predict(matrix[va]), dtype=float)
                score = competition_c_index(risk, time[va], event[va])
                pred[repeat, va] = normalize_within_fold(risk)
                block_rows.append({
                    "seed": seed, "repeat": repeat + 1, "fold": fold,
                    "feature_block": block_name, "c_index": score,
                    "n_added_features": int(block_x.shape[1]),
                })
                save_checkpoint(block_rows, "prior_block_fold_scores.csv")
            if np.isnan(pred).any():
                raise RuntimeError(f"Incomplete feature-block OOF predictions: {block_name}")
            predictions[(seed, block_name)] = pred
            for repeat in range(N_REPEATS):
                pooled_rows.append({
                    "seed": seed, "repeat": repeat + 1,
                    "feature_block": block_name,
                    "pooled_oof_c": competition_c_index(pred[repeat], time, event),
                    "trial_proxy_c": (
                        competition_c_index(pred[repeat][proxy_mask], time[proxy_mask], event[proxy_mask])
                        if proxy_mask is not None else np.nan
                    ),
                })
                save_checkpoint(pooled_rows, "prior_block_pooled_oof.csv")

    fold_df = pd.DataFrame(block_rows)
    pooled_df = pd.DataFrame(pooled_rows)
    summary = (
        fold_df.groupby("feature_block")["c_index"]
        .agg(mean_fold_c="mean", fold_sd="std")
        .reset_index()
        .merge(
            pooled_df.groupby("feature_block")["pooled_oof_c"]
            .agg(mean_pooled_oof_c="mean", sd_pooled_oof_c="std")
            .reset_index(),
            on="feature_block",
        )
        .merge(
            pooled_df.groupby("feature_block")["trial_proxy_c"]
            .agg(mean_trial_proxy_c="mean", sd_trial_proxy_c="std")
            .reset_index(),
            on="feature_block",
        )
    )
    paired = fold_df.pivot_table(
        index=["seed", "repeat", "fold"],
        columns="feature_block", values="c_index",
    )
    summary["wins_vs_base_all"] = summary["feature_block"].map(
        lambda name: "control" if name == "BASE" else
        f"{int((paired[name] > paired['BASE']).sum())}/{len(paired)}"
    )
    fresh = paired.loc[paired.index.get_level_values("seed") == 2027]
    summary["wins_vs_base_fresh_seed"] = summary["feature_block"].map(
        lambda name: "control" if name == "BASE" else
        f"{int((fresh[name] > fresh['BASE']).sum())}/{len(fresh)}"
    )
    fresh_fold = paired.loc[paired.index.get_level_values("seed") == 2027]
    fresh_delta = (fresh_fold.drop(columns="BASE").sub(fresh_fold["BASE"], axis=0).mean())
    summary["fresh_mean_delta_vs_base"] = summary["feature_block"].map(
        lambda name: 0.0 if name == "BASE" else fresh_delta.get(name, np.nan)
    )
    fresh_proxy = pooled_df.loc[pooled_df["seed"] == 2027].groupby("feature_block")["trial_proxy_c"].mean()
    summary["proxy_delta_vs_base_fresh_seed"] = summary["feature_block"].map(
        lambda name: 0.0 if name == "BASE" else
        (fresh_proxy.get(name, np.nan) - fresh_proxy.get("BASE", np.nan))
    )
    summary["confirmation"] = summary.apply(
        lambda row: "control" if row["feature_block"] == "BASE" else (
            "numeric_rule_pass_proxy_pending"
            if row["fresh_mean_delta_vs_base"] >= 0.01
            and str(row["wins_vs_base_fresh_seed"]).split("/")[0].isdigit()
            and int(str(row["wins_vs_base_fresh_seed"]).split("/")[0]) >= 7
            and (pd.isna(row["proxy_delta_vs_base_fresh_seed"]) or proxy_mask is None)
            else "keep_default"
        ), axis=1,
    )
    if proxy_mask is not None:
        summary.loc[
            summary["feature_block"] != "BASE",
            "confirmation",
        ] = summary.loc[summary["feature_block"] != "BASE"].apply(
            lambda row: "provisional_pass_requires_review"
            if row["fresh_mean_delta_vs_base"] >= 0.01
            and int(str(row["wins_vs_base_fresh_seed"]).split("/")[0]) >= 7
            and pd.notna(row["proxy_delta_vs_base_fresh_seed"])
            and row["proxy_delta_vs_base_fresh_seed"] >= 0.0
            else "keep_default", axis=1
        )
    fold_df.to_csv(OUTPUT_DIR / "prior_block_fold_scores.csv", index=False)
    pooled_df.to_csv(OUTPUT_DIR / "prior_block_pooled_oof.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "prior_block_summary.csv", index=False)
    print("\nRegistry-only, day-99-filtered prior-history ablation:")
    print(summary.round(4).to_string(index=False))


def main(check_metric=True):
    if check_metric:
        metric_parity_check()
    data_dir = locate_data_dir()
    train = pd.read_csv(data_dir / "train.csv", low_memory=False)
    required = {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}
    missing = required - set(train.columns)
    if missing:
        raise ValueError(f"train.csv is missing required columns: {sorted(missing)}")
    if train["USUBJID"].isna().any() or train["USUBJID"].duplicated().any():
        raise ValueError("USUBJID is missing or not unique in train.csv")
    if train[["PROGRESS", "PROGRESSDAY"]].isna().any().any():
        raise ValueError("PROGRESS or PROGRESSDAY contains missing labels")
    if not set(train["PROGRESS"].unique()).issubset({0, 1}):
        raise ValueError("PROGRESS must contain only 0/1")

    manifest_path = data_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} is required. Copy the supplied timing-audit "
            "template, verify each field against the competition data dictionary, "
            "and mark only fields available by Day 99 as verified."
        )
    manifest = pd.read_csv(manifest_path)
    required_manifest = {
        "column", "availability_day", "evidence_source", "verified_by_day_99"
    }
    if not required_manifest.issubset(manifest.columns):
        raise ValueError(
            f"Timing manifest must contain {sorted(required_manifest)}"
        )
    manifest["availability_day"] = pd.to_numeric(
        manifest["availability_day"], errors="coerce"
    )
    safe = manifest.loc[
        manifest["verified_by_day_99"].astype(str).str.upper().eq("YES")
        & manifest["availability_day"].le(HORIZON_DAY)
        & manifest["evidence_source"].fillna("").astype(str).str.strip().ne(""),
        "column",
    ].astype(str).tolist()
    never_features = {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}
    safe = [c for c in safe if c in train.columns and c not in never_features]
    if not safe:
        raise ValueError(
            "No main-table feature is verified as available by Day 99. "
            "Do not fit the model until the manifest is completed from the data dictionary."
        )
    print(f"Timing audit: using {len(safe)} verified main-table features")

    event = train["PROGRESS"].astype(bool).to_numpy()
    time = pd.to_numeric(train["PROGRESSDAY"], errors="raise").to_numpy(float)
    if not np.isfinite(time).all() or (time <= HORIZON_DAY).any():
        raise ValueError(
            "Every labeled follow-up time must be after day 99 for this fixed-horizon task."
        )
    proxy_mask = None
    if "META" in safe:
        meta = pd.to_numeric(train["META"], errors="coerce")
        proxy_mask = meta.eq(1).fillna(False).to_numpy()
        if int(proxy_mask.sum()) < 20:
            proxy_mask = None
    if proxy_mask is None:
        print("Trial-proxy stress test unavailable: META is not verified or has <20 patients")
    else:
        print(f"Trial-proxy stress test: META=1, n={int(proxy_mask.sum())} (registry-only proxy)")
    study_type = train["STUDYTYPE"].to_numpy()
    print(
        f"Data: {train.shape[0]} patients, {train.shape[1]} columns; "
        f"events={int(event.sum())}, censored={int((~event).sum())}; "
        f"study types={dict(pd.Series(study_type).value_counts().sort_index())}"
    )
    if np.unique(study_type).tolist() != [2]:
        warnings.warn(
            "This script was designed for the provided registry-only labels. "
            "Review the folds and metric if additional labeled study types exist."
        )

    raw_feature_frame = train[safe].copy()
    feature_df = raw_feature_frame.copy()
    # Object-coded variables are one-hot encoded from training categories.
    # Unknown test categories are not needed for this train-only CV experiment.
    feature_df = pd.get_dummies(feature_df, dummy_na=True, dtype=float)
    feature_df = feature_df.apply(pd.to_numeric, errors="coerce")
    x = feature_df.to_numpy(dtype=float)
    y = Surv.from_arrays(event=event, time=time)

    fold_rows = []
    pooled_rows = []
    oof_rows = []
    coxnet_trial_rows = []
    failed_models = {}
    warning_models = {}

    def note_failure(model_name, seed, repeat, fold, error):
        failed_models.setdefault(model_name, []).append(
            f"seed={seed}, repeat={repeat}, fold={fold}: {type(error).__name__}: {error}"
        )
        fold_rows.append({
            "seed": seed, "repeat": repeat, "fold": fold,
            "model": model_name, "c_index": np.nan, "tuned_alpha": np.nan,
            "status": "FAILED", "error": f"{type(error).__name__}: {error}"[:500],
            "warnings": "",
        })
        save_checkpoint(fold_rows, "fold_scores.csv")

    def record_oof(model_name, seed, repeat, valid_idx, risk):
        oof_rows.extend(
            {
                "seed": seed,
                "repeat": repeat,
                "USUBJID": train.loc[i, "USUBJID"],
                "model": model_name,
                "risk": float(value),
            }
            for i, value in zip(valid_idx, risk)
        )
        save_checkpoint(oof_rows, "oof_predictions.csv")

    for seed in SEEDS:
        splitter = RepeatedStratifiedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed
        )
        splits = list(splitter.split(np.zeros(len(train)), event))
        oof = {
            name: np.full((N_REPEATS, len(train)), np.nan)
            for name in [
                "GBSA-tuned-candidate",
                "GBSA-default",
                "RSF",
                "Cox-ridge",
                "Coxnet-tuned",
                "XGB-Cox",
                "XGB-AFT",
            ]
        }

        for split_index, (tr, va) in enumerate(splits):
            repeat = split_index // N_SPLITS
            fold = split_index % N_SPLITS + 1
            for name, build in make_survival_pipelines(seed).items():
                try:
                    model = build()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        model.fit(x[tr], y[tr])
                    warning_text = " | ".join(str(w.message) for w in caught)[:500]
                    if warning_text:
                        warning_models.setdefault(name, []).append(
                            f"seed={seed}, repeat={repeat + 1}, fold={fold}: {warning_text}"
                        )
                    risk = np.asarray(model.predict(x[va]), dtype=float).reshape(-1)
                    score = competition_c_index(risk, time[va], event[va])
                    oof[name][repeat, va] = normalize_within_fold(risk)
                    record_oof(name, seed, repeat + 1, va, oof[name][repeat, va])
                    fold_rows.append({
                        "seed": seed, "repeat": repeat + 1, "fold": fold,
                        "model": name, "c_index": score, "tuned_alpha": np.nan,
                        "status": "WARN" if warning_text else "OK",
                        "error": "", "warnings": warning_text,
                    })
                    save_checkpoint(fold_rows, "fold_scores.csv")
                except Exception as exc:
                    note_failure(name, seed, repeat + 1, fold, exc)

            try:
                risk, selected_alpha, warning_text = fit_predict_coxnet_tuned(
                    x, event, time, tr, va, seed, coxnet_trial_rows,
                    outer_repeat=repeat + 1, outer_fold=fold,
                )
                if warning_text:
                    warning_models.setdefault("Coxnet-tuned", []).append(
                        f"seed={seed}, repeat={repeat + 1}, fold={fold}: {warning_text}"
                    )
                score = competition_c_index(risk, time[va], event[va])
                oof["Coxnet-tuned"][repeat, va] = normalize_within_fold(risk)
                record_oof(
                    "Coxnet-tuned", seed, repeat + 1, va,
                    oof["Coxnet-tuned"][repeat, va],
                )
                fold_rows.append({
                    "seed": seed, "repeat": repeat + 1, "fold": fold,
                    "model": "Coxnet-tuned", "c_index": score,
                    "tuned_alpha": selected_alpha,
                    "status": "WARN" if warning_text else "OK",
                    "error": "", "warnings": warning_text,
                })
                save_checkpoint(fold_rows, "fold_scores.csv")
            except Exception as exc:
                note_failure("Coxnet-tuned", seed, repeat + 1, fold, exc)

            for name in ["XGB-Cox", "XGB-AFT"]:
                try:
                    risk = np.asarray(
                        fit_predict_xgb(name, x, x, time, event, tr, va, seed),
                        dtype=float,
                    )
                    score = competition_c_index(risk, time[va], event[va])
                    oof[name][repeat, va] = normalize_within_fold(risk)
                    record_oof(name, seed, repeat + 1, va, oof[name][repeat, va])
                    fold_rows.append({
                        "seed": seed, "repeat": repeat + 1, "fold": fold,
                        "model": name, "c_index": score, "tuned_alpha": np.nan,
                        "status": "OK", "error": "", "warnings": "",
                    })
                    save_checkpoint(fold_rows, "fold_scores.csv")
                except Exception as exc:
                    note_failure(name, seed, repeat + 1, fold, exc)

            print(f"seed={seed} fold={fold}/{N_SPLITS} complete")

        # Equal-weight blends use the fold-local normalized risks. Each fold
        # is scored on exactly the same validation patients as the single models.
        blend_members = {
            "Blend XGB Cox+AFT": ["XGB-Cox", "XGB-AFT"],
            "Blend four models": ["GBSA-default", "RSF", "XGB-Cox", "XGB-AFT"],
        }
        for split_index, (_, va) in enumerate(splits):
            repeat = split_index // N_SPLITS
            fold = split_index % N_SPLITS + 1
            for blend_name, members in blend_members.items():
                has_missing_member = any(
                    np.isnan(oof[name][repeat, va]).any() for name in members
                )
                if has_missing_member:
                    blend_risk = np.full(len(va), np.nan)
                    score = np.nan
                    note_failure(
                        blend_name, seed, repeat + 1, fold,
                        RuntimeError("one or more fixed blend members failed"),
                    )
                    # note_failure writes the failure row below; do not duplicate it.
                    continue
                blend_risk = np.mean([oof[name][repeat, va] for name in members], axis=0)
                score = competition_c_index(blend_risk, time[va], event[va])
                fold_rows.append(
                    {
                        "seed": seed,
                        "repeat": repeat + 1,
                        "fold": fold,
                        "model": blend_name,
                        "c_index": score,
                        "status": "OK", "error": "", "warnings": "",
                    }
                )
                record_oof(blend_name, seed, repeat + 1, va, blend_risk)
                save_checkpoint(fold_rows, "fold_scores.csv")

        for name, pred in oof.items():
            incomplete = np.isnan(pred).any()
            if incomplete:
                failed_models.setdefault(name, []).append(
                    f"seed={seed}: incomplete OOF predictions"
                )
            for repeat in range(N_REPEATS):
                repeat_incomplete = np.isnan(pred[repeat]).any()
                pooled = (
                    np.nan if repeat_incomplete
                    else competition_c_index(pred[repeat], time, event)
                )
                pooled_rows.append(
                    {
                        "seed": seed,
                        "repeat": repeat + 1,
                        "model": name,
                        "pooled_oof_c": pooled,
                        "trial_proxy_c": (
                            competition_c_index(pred[repeat][proxy_mask], time[proxy_mask], event[proxy_mask])
                            if proxy_mask is not None and not repeat_incomplete else np.nan
                        ),
                        "status": "FAILED" if repeat_incomplete else "OK",
                    }
                )
                save_checkpoint(pooled_rows, "pooled_oof_scores.csv")

        for blend_name, members in blend_members.items():
            for repeat in range(N_REPEATS):
                repeat_incomplete = any(np.isnan(oof[name][repeat]).any() for name in members)
                blend_pred = (
                    np.full(len(train), np.nan) if repeat_incomplete
                    else np.mean([oof[name][repeat] for name in members], axis=0)
                )
                pooled = (
                    np.nan if repeat_incomplete
                    else competition_c_index(blend_pred, time, event)
                )
                pooled_rows.append(
                    {
                        "seed": seed,
                        "repeat": repeat + 1,
                        "model": blend_name,
                        "pooled_oof_c": pooled,
                        "trial_proxy_c": (
                            competition_c_index(blend_pred[proxy_mask], time[proxy_mask], event[proxy_mask])
                            if proxy_mask is not None and not repeat_incomplete else np.nan
                        ),
                        "status": "FAILED" if repeat_incomplete else "OK",
                    }
                )
                save_checkpoint(pooled_rows, "pooled_oof_scores.csv")

    try:
        run_verified_main_field_ablations(
            raw_feature_frame, event, time, SEEDS, safe
        )
    except Exception as exc:
        pd.DataFrame([{
            "experiment": "verified main-field ablations",
            "status": "FAILED",
            "error": f"{type(exc).__name__}: {exc}"[:500],
        }]).to_csv(OUTPUT_DIR / "main_field_ablation_failure.csv", index=False)
    prior_manifest_path = data_dir / PRIOR_MANIFEST_NAME
    prior_manifest = None
    if prior_manifest_path.is_file():
        prior_manifest = pd.read_csv(prior_manifest_path)
        required_prior = {
            "table", "column", "availability_day", "evidence_source",
            "verified_by_day_99",
        }
        if not required_prior.issubset(prior_manifest.columns):
            raise ValueError(
                f"Prior timing manifest must contain {sorted(required_prior)}"
            )
    try:
        run_prior_block_ablation(
            data_dir, train, event, time, x, SEEDS, proxy_mask, prior_manifest
        )
    except Exception as exc:
        pd.DataFrame([{
            "experiment": "prior MED/RAD/SUR blocks",
            "status": "FAILED",
            "error": f"{type(exc).__name__}: {exc}"[:500],
        }]).to_csv(OUTPUT_DIR / "prior_block_failure.csv", index=False)

    fold_df = pd.DataFrame(fold_rows)
    pooled_df = pd.DataFrame(pooled_rows)
    summary = (
        fold_df.groupby("model")["c_index"]
        .agg(mean_fold_c="mean", sd_fold_c="std")
        .reset_index()
        .merge(
            pooled_df.groupby("model")["pooled_oof_c"]
            .agg(mean_pooled_oof_c="mean", sd_pooled_oof_c="std")
            .reset_index(),
            on="model",
        )
        .merge(
            pooled_df.groupby("model")["trial_proxy_c"]
            .agg(mean_trial_proxy_c="mean", sd_trial_proxy_c="std")
            .reset_index(),
            on="model",
        )
        .sort_values("mean_fold_c", ascending=False)
    )
    summary["status"] = summary["model"].map(
        lambda name: "FAILED" if name in failed_models
        else "WARN" if name in warning_models else "OK"
    )
    summary["failure_details"] = summary["model"].map(
        lambda name: " | ".join(dict.fromkeys(failed_models.get(name, [])))[:2000]
    )
    summary["warning_details"] = summary["model"].map(
        lambda name: " | ".join(dict.fromkeys(warning_models.get(name, [])))[:2000]
    )
    failed_metric_cols = [
        "mean_fold_c", "sd_fold_c", "mean_pooled_oof_c", "sd_pooled_oof_c",
        "mean_trial_proxy_c", "sd_trial_proxy_c",
    ]
    for name in failed_models:
        summary.loc[summary["model"].eq(name), failed_metric_cols] = np.nan
    paired = fold_df.pivot_table(
        index=["seed", "repeat", "fold"], columns="model", values="c_index"
    )
    if "GBSA-default" not in paired:
        raise RuntimeError("Default GBS control scores are missing")
    win_rows = []
    fresh_proxy = pooled_df.loc[pooled_df["seed"] == 2027].groupby("model")["trial_proxy_c"].mean()
    for name in summary["model"]:
        if name == "GBSA-default":
            win_rows.append(
                {
                    "model": name,
                    "wins_vs_default_all": "control",
                    "wins_vs_default_confirm_seed": "control",
                    "confirm_mean_delta": 0.0,
                    "numeric_confirmation": "control",
                    "proxy_delta_vs_default": 0.0 if proxy_mask is not None else np.nan,
                    "confirmation": "control_failed" if name in failed_models else "control",
                }
            )
            continue
        if name in failed_models or "GBSA-default" in failed_models:
            win_rows.append({
                "model": name,
                "wins_vs_default_all": "not_comparable",
                "wins_vs_default_confirm_seed": "not_comparable",
                "confirm_mean_delta": np.nan,
                "numeric_confirmation": "experiment_failed",
                "proxy_delta_vs_default": np.nan,
                "confirmation": "keep_default_or_repair_control",
            })
            continue
        wins_all = int((paired[name] > paired["GBSA-default"]).sum())
        fresh = paired.loc[paired.index.get_level_values("seed") == 2027]
        wins_fresh = int((fresh[name] > fresh["GBSA-default"]).sum())
        fresh_delta = float(
            (fresh[name] - fresh["GBSA-default"]).mean()
        )
        numeric_pass = fresh_delta >= 0.01 and wins_fresh >= 7
        proxy_delta = (
            float(fresh_proxy.get(name, np.nan) - fresh_proxy.get("GBSA-default", np.nan))
            if proxy_mask is not None else np.nan
        )
        proxy_pass = proxy_mask is not None and np.isfinite(proxy_delta) and proxy_delta >= 0.0
        win_rows.append(
            {
                "model": name,
                "wins_vs_default_all": f"{wins_all}/{len(paired)}",
                "wins_vs_default_confirm_seed": f"{wins_fresh}/{len(fresh)}",
                "confirm_mean_delta": fresh_delta,
                "numeric_confirmation": (
                    "numeric_rule_pass_proxy_pending"
                    if numeric_pass
                    else "keep_default"
                ),
                "proxy_delta_vs_default": proxy_delta,
                "confirmation": (
                    "provisional_pass_requires_review"
                    if numeric_pass and proxy_pass
                    else "keep_default"
                ),
            }
        )
    summary = summary.merge(pd.DataFrame(win_rows), on="model", how="left")

    fold_df.to_csv(OUTPUT_DIR / "fold_scores.csv", index=False)
    pooled_df.to_csv(OUTPUT_DIR / "pooled_oof_scores.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(OUTPUT_DIR / "oof_predictions.csv", index=False)
    pd.DataFrame(coxnet_trial_rows).to_csv(
        OUTPUT_DIR / "coxnet_inner_trials.csv", index=False
    )
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)

    print("\nRegistry-only results; these do not score STUDYTYPE=1:")
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved fold scores, pooled OOF scores, and predictions under {OUTPUT_DIR}")
    print(
        "Only main-table columns verified in the day-99 manifest were used. "
        "Prior-table blocks were separately gated. Failed model fits are recorded "
        "in fold_scores.csv and marked invalid in summary.csv."
    )


try:
    _inside_ipython = get_ipython() is not None
except NameError:
    _inside_ipython = False

if __name__ == "__main__":
    if _inside_ipython:
        # Keep competition inference within the Kaggle runtime budget. The
        # heavier CV screen remains available by changing this switch in the
        # research notebook after the timing manifests are complete.
        RUN_CV_SCREEN = False
        metric_parity_check()
        if RUN_CV_SCREEN:
            main(check_metric=False)
        else:
            print("CV screen skipped. Set RUN_CV_SCREEN=True to run experiments.")
    else:
        main()
