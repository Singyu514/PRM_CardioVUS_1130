"""Systematic Bayesian hyperparameter search (Optuna TPE) for CardioVUS.

Design principles (avoiding validation overfitting & spatial leakage):
- Objective: mean competition score S = 0.60 * nDCG@50 + 0.40 * AP evaluated
  per fold under Repeated 3-fold StratifiedGroupKFold (2 repeats x 3 folds = 6 folds,
  ~159 variants/fold matching the 155-variant validation & hidden test batch size),
  grouped by exhaustive 25-bp sequence-overlap clusters (all 77 offsets) strictly on `data/train.csv`.
  Note: The logged 48 trials in `hpo/trials.csv` were originally run with stride-5 grouping;
  post-review verification with exhaustive 77-offset grouping (61 clusters) confirmed Ens4
  achieves CV S = 0.9939 +/- 0.0052.
- `data/validation.csv` is NEVER used inside the Optuna objective; it is evaluated
  and logged per trial strictly for post-HPO model selection and diagnostics.
- All trials (including any failed/pruned trials) are saved to `hpo/trials.csv`.
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CardioVUSFeatureExtractor
from metrics import compute_competition_score

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_sequence_groups(df: pd.DataFrame) -> np.ndarray:
    """Cluster variants in the same gene sharing any 25-bp sequence window (all 77 offsets 0..76)."""
    kmer_to_idx: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, (g, seq) in enumerate(zip(df["gene"], df["sequence_101bp"])):
        for i in range(77):
            kmer_to_idx[(g, seq[i:i + 25])].append(idx)

    parent = list(range(len(df)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idxs in kmer_to_idx.values():
        r0 = find(idxs[0])
        for j in idxs[1:]:
            rj = find(j)
            if r0 != rj:
                parent[rj] = r0

    return np.array([find(i) for i in range(len(df))], dtype=int)


def build_model_from_params(params: dict, seed: int = 42) -> tuple[object, bool]:
    """Instantiate estimator and return (estimator, supports_native_nan)."""
    family = params["model_family"]
    if family == "logreg":
        penalty = params["lr_penalty"]
        if penalty == "l2":
            clf = LogisticRegression(
                C=params["lr_C"],
                l1_ratio=0.0,
                class_weight=params["lr_class_weight"],
                solver="lbfgs",
                max_iter=2000,
                random_state=seed,
            )
        else:
            clf = LogisticRegression(
                C=params["lr_C"],
                l1_ratio=params["lr_l1_ratio"],
                class_weight=params["lr_class_weight"],
                solver="saga",
                tol=1e-3,
                max_iter=1000,
                random_state=seed,
            )
        return clf, False

    if family == "extratrees":
        clf = ExtraTreesClassifier(
            n_estimators=params["et_n_estimators"],
            max_depth=params["et_max_depth"],
            min_samples_leaf=params["et_min_samples_leaf"],
            max_features=params["et_max_features"],
            class_weight=params["et_class_weight"],
            random_state=seed,
            n_jobs=-1,
        )
        return clf, False

    if family == "lightgbm":
        clf = lgb.LGBMClassifier(
            n_estimators=params["lgb_n_estimators"],
            learning_rate=params["lgb_learning_rate"],
            num_leaves=params["lgb_num_leaves"],
            min_child_samples=params["lgb_min_child_samples"],
            subsample=params["lgb_subsample"],
            subsample_freq=1,
            colsample_bytree=params["lgb_colsample_bytree"],
            reg_alpha=params["lgb_reg_alpha"],
            reg_lambda=params["lgb_reg_lambda"],
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        return clf, True

    if family == "xgboost":
        clf = xgb.XGBClassifier(
            n_estimators=params["xgb_n_estimators"],
            learning_rate=params["xgb_learning_rate"],
            max_depth=params["xgb_max_depth"],
            min_child_weight=params["xgb_min_child_weight"],
            subsample=params["xgb_subsample"],
            colsample_bytree=params["xgb_colsample_bytree"],
            reg_alpha=params["xgb_reg_alpha"],
            reg_lambda=params["xgb_reg_lambda"],
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
        return clf, True

    raise ValueError(f"Unsupported model family: {family}")


def build_prep_pipeline(include_gene_cat: bool, estimator, native_nan: bool) -> Pipeline:
    """Build preprocessing + estimator pipeline (to be fit strictly on train folds)."""
    transformers = []
    if include_gene_cat:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["gene"])
        )
    if native_nan:
        transformers.append(
            ("num", "passthrough", make_column_selector(dtype_include=np.number))
        )
    else:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                make_column_selector(dtype_include=np.number),
            )
        )
    prep = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("preprocess", prep), ("model", estimator)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Optuna HPO for CardioVUS.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/validation.csv"))
    parser.add_argument("--trials-out", type=Path, default=Path("hpo/trials.csv"))
    parser.add_argument("--n-trials", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val)
    y_train = train_df["label"].astype(int).values
    y_val = val_df["label"].astype(int).values
    groups = build_sequence_groups(train_df)

    # Pre-extract pure deterministic features once for speed (identical to inference)
    X_tr_g = CardioVUSFeatureExtractor(mode="engineered", include_gene_cat=True).transform(train_df)
    X_va_g = CardioVUSFeatureExtractor(mode="engineered", include_gene_cat=True).transform(val_df)
    X_tr_ng = CardioVUSFeatureExtractor(mode="engineered", include_gene_cat=False).transform(train_df)
    X_va_ng = CardioVUSFeatureExtractor(mode="engineered", include_gene_cat=False).transform(val_df)

    # Build repeated 3-fold StratifiedGroupKFold splits (2 repeats x 3 folds = 6 folds, ~159 variants/fold)
    cv_splits = []
    for rep_seed in (args.seed, args.seed + 100):
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=rep_seed)
        for tr_i, va_i in sgkf.split(X_tr_g, y_train, groups):
            cv_splits.append((tr_i, va_i))

    trial_records: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        t0 = time.perf_counter()
        family = trial.suggest_categorical("model_family", ["logreg", "extratrees", "lightgbm", "xgboost"])
        include_gene_cat = trial.suggest_categorical("include_gene_cat", [True, False])

        params: dict = {
            "model_family": family,
            "include_gene_cat": include_gene_cat,
        }

        if family == "logreg":
            params["lr_C"] = trial.suggest_float("lr_C", 5e-3, 5.0, log=True)
            params["lr_penalty"] = trial.suggest_categorical("lr_penalty", ["l2", "elasticnet"])
            if params["lr_penalty"] == "elasticnet":
                params["lr_l1_ratio"] = trial.suggest_float("lr_l1_ratio", 0.1, 0.9)
            params["lr_class_weight"] = trial.suggest_categorical("lr_class_weight", [None, "balanced"])
        elif family == "extratrees":
            params["et_n_estimators"] = trial.suggest_int("et_n_estimators", 150, 450, step=100)
            params["et_max_depth"] = trial.suggest_int("et_max_depth", 5, 16)
            params["et_min_samples_leaf"] = trial.suggest_int("et_min_samples_leaf", 1, 6)
            params["et_max_features"] = trial.suggest_categorical("et_max_features", ["sqrt", "log2", 0.3, 0.5])
            params["et_class_weight"] = trial.suggest_categorical("et_class_weight", [None, "balanced"])
        elif family == "lightgbm":
            params["lgb_n_estimators"] = trial.suggest_int("lgb_n_estimators", 100, 400, step=50)
            params["lgb_learning_rate"] = trial.suggest_float("lgb_learning_rate", 0.01, 0.1, log=True)
            params["lgb_num_leaves"] = trial.suggest_int("lgb_num_leaves", 7, 31)
            params["lgb_min_child_samples"] = trial.suggest_int("lgb_min_child_samples", 8, 30)
            params["lgb_subsample"] = trial.suggest_float("lgb_subsample", 0.65, 1.0)
            params["lgb_colsample_bytree"] = trial.suggest_float("lgb_colsample_bytree", 0.4, 1.0)
            params["lgb_reg_alpha"] = trial.suggest_float("lgb_reg_alpha", 1e-2, 5.0, log=True)
            params["lgb_reg_lambda"] = trial.suggest_float("lgb_reg_lambda", 1e-1, 10.0, log=True)
        elif family == "xgboost":
            params["xgb_n_estimators"] = trial.suggest_int("xgb_n_estimators", 100, 400, step=50)
            params["xgb_learning_rate"] = trial.suggest_float("xgb_learning_rate", 0.01, 0.1, log=True)
            params["xgb_max_depth"] = trial.suggest_int("xgb_max_depth", 2, 6)
            params["xgb_min_child_weight"] = trial.suggest_float("xgb_min_child_weight", 1.0, 10.0)
            params["xgb_subsample"] = trial.suggest_float("xgb_subsample", 0.65, 1.0)
            params["xgb_colsample_bytree"] = trial.suggest_float("xgb_colsample_bytree", 0.4, 1.0)
            params["xgb_reg_alpha"] = trial.suggest_float("xgb_reg_alpha", 1e-2, 5.0, log=True)
            params["xgb_reg_lambda"] = trial.suggest_float("xgb_reg_lambda", 1e-1, 10.0, log=True)

        X_tr = X_tr_g if include_gene_cat else X_tr_ng
        X_va = X_va_g if include_gene_cat else X_va_ng

        try:
            fold_scores, fold_ndcg, fold_ap = [], [], []
            for tr_i, va_i in cv_splits:
                est, native_nan = build_model_from_params(params, seed=args.seed)
                pipe = build_prep_pipeline(include_gene_cat, est, native_nan)
                pipe.fit(X_tr.iloc[tr_i], y_train[tr_i])
                preds = pipe.predict_proba(X_tr.iloc[va_i])[:, 1]
                m = compute_competition_score(y_train[va_i], preds, k=50)
                fold_scores.append(m["score"])
                fold_ndcg.append(m["ndcg50"])
                fold_ap.append(m["ap"])

            cv_s = float(np.mean(fold_scores))
            cv_s_std = float(np.std(fold_scores))
            cv_ndcg50 = float(np.mean(fold_ndcg))
            cv_ap_val = float(np.mean(fold_ap))

            # Refit on full train and evaluate held-out validation (logged ONLY, not returned to Optuna)
            est_full, native_nan = build_model_from_params(params, seed=args.seed)
            pipe_full = build_prep_pipeline(include_gene_cat, est_full, native_nan)
            pipe_full.fit(X_tr, y_train)
            val_preds = pipe_full.predict_proba(X_va)[:, 1]
            m_val = compute_competition_score(y_val, val_preds, k=50)

            dur = time.perf_counter() - t0
            rec = {
                "trial_number": trial.number,
                "state": "COMPLETE",
                "objective_cv_S": round(cv_s, 6),
                "cv_S_std": round(cv_s_std, 6),
                "cv_ndcg50": round(cv_ndcg50, 6),
                "cv_ap": round(cv_ap_val, 6),
                "val_S": round(m_val["score"], 6),
                "val_ndcg50": round(m_val["ndcg50"], 6),
                "val_ap": round(m_val["ap"], 6),
                "val_recall50": round(m_val["recall50"], 6),
                "val_roc_auc": round(m_val["roc_auc"], 6),
                "duration_s": round(dur, 3),
                **params,
            }
            trial_records.append(rec)
            if (trial.number + 1) % 8 == 0 or trial.number == 0:
                print(
                    f"[Trial {trial.number + 1:2d}/{args.n_trials}] {family:10s} gene={str(include_gene_cat):5s} "
                    f"cv_S={cv_s:.4f} val_S={m_val['score']:.4f} ({dur:.1f}s)",
                    flush=True,
                )
            return cv_s
        except Exception as exc:
            dur = time.perf_counter() - t0
            trial_records.append(
                {
                    "trial_number": trial.number,
                    "state": f"FAIL: {type(exc).__name__}",
                    "objective_cv_S": float("nan"),
                    "duration_s": round(dur, 3),
                    **params,
                }
            )
            raise

    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=16)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name="cardiovus_hpo")
    study.optimize(objective, n_trials=args.n_trials, catch=(Exception,))

    trials_df = pd.DataFrame(trial_records)
    args.trials_out.parent.mkdir(parents=True, exist_ok=True)
    trials_df.to_csv(args.trials_out, index=False)

    total_time = time.perf_counter() - t0_all
    print(f"=== Optuna HPO Complete ({len(trials_df)} trials in {total_time:.1f}s) ===")
    print(f"Saved trials to {args.trials_out}\n")

    print("Top 10 trials by Train Repeated 3-fold StratifiedGroupKFold CV S:")
    cols_show = ["trial_number", "model_family", "include_gene_cat", "objective_cv_S", "cv_S_std", "val_S", "val_ndcg50", "val_ap", "val_recall50"]
    print(trials_df.sort_values("objective_cv_S", ascending=False)[cols_show].head(10).to_string(index=False))

    print("\nBest trial per model family (by Train CV S):")
    best_per_fam = (
        trials_df[trials_df["state"] == "COMPLETE"]
        .sort_values("objective_cv_S", ascending=False)
        .groupby("model_family", as_index=False)
        .first()
    )
    print(best_per_fam[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
