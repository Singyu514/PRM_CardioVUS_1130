"""Train, validate, and export the final CardioVUS variant-prioritization model (Team SarcoLinMax).

Protocol (zero data leakage):
1. Evaluates the Baseline Logistic Regression (`mode="baseline"`) fit strictly on `data/train.csv`
   and evaluated on held-out `data/validation.csv`.
2. Evaluates the Optuna-selected, equal-weight 4-model diverse ensemble (`Ens4`, `mode="engineered"`):
   - LogisticRegression (Optuna Trial #15: L2, C=0.0235, class_weight="balanced", +gene)
   - ExtraTreesClassifier (Optuna Trial #11: n=350, max_depth=9, min_samples_leaf=4, max_features=0.5, +gene)
   - XGBClassifier (Optuna Trial #14: n=350, lr=0.0439, max_depth=2, native NaN, +gene)
   - LGBMClassifier (Optuna Trial #16: n=400, lr=0.0104, num_leaves=7, native NaN, without explicit gene one-hot)
   Strictly fit on `data/train.csv` -> evaluated on Repeated 3-fold StratifiedGroupKFold CV
   (exhaustive 77-offset 25-bp sequence clustering) and held-out `data/validation.csv` (reporting S,
   nDCG@50, AP with 95% bootstrap CIs, Recall@50, ROC-AUC, and per-gene diagnostics).
3. After all features, hyperparameters, and fixed equal weights (0.25 each) are locked, refits
   the identical `Ens4` architecture on `data/train.csv + data/validation.csv` (633 variants,
   justified by a +0.0023 exhaustive 77-offset grouped learning-curve gain across 9/12 folds;
   see `reports/robustness_checks.json`) unless `--no-refit-train-val` is specified, and saves
   the compressed offline artifact to `models/model.joblib`.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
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
from hpo_search import build_sequence_groups
from metrics import bootstrap_ci, compute_competition_score, per_gene_diagnostics

warnings.filterwarnings("ignore")


def build_baseline_pipeline(C: float = 1.0, seed: int = 42) -> Pipeline:
    """Build the simple Part B baseline Logistic Regression pipeline."""
    extractor = CardioVUSFeatureExtractor(mode="baseline", include_gene_cat=True)
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["gene", "ref", "alt"]),
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                make_column_selector(dtype_include=np.number),
            ),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(C=C, max_iter=2000, random_state=seed, solver="lbfgs")
    return Pipeline([("features", extractor), ("preprocess", preprocessor), ("model", clf)])


def _build_engineered_pipeline(include_gene_cat: bool, estimator, native_nan: bool) -> Pipeline:
    """Build a self-contained engineered feature + preprocessing + estimator pipeline."""
    extractor = CardioVUSFeatureExtractor(mode="engineered", include_gene_cat=include_gene_cat)
    transformers = []
    if include_gene_cat:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["gene"]))
    if native_nan:
        transformers.append(("num", "passthrough", make_column_selector(dtype_include=np.number)))
    else:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                make_column_selector(dtype_include=np.number),
            )
        )
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("features", extractor), ("preprocess", preprocessor), ("model", estimator)])


def build_ens4_components(seed: int = 42) -> list[tuple[str, float, Pipeline]]:
    """Build the locked equal-weight 4-family ensemble selected from Optuna HPO."""
    lr = LogisticRegression(
        C=0.023538453871588462,
        l1_ratio=0.0,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    )
    et = ExtraTreesClassifier(
        n_estimators=350,
        max_depth=9,
        min_samples_leaf=4,
        max_features=0.5,
        class_weight=None,
        random_state=seed,
        n_jobs=1,
    )
    xgb_clf = xgb.XGBClassifier(
        n_estimators=350,
        learning_rate=0.04385626537779657,
        max_depth=2,
        min_child_weight=2.454658426851524,
        subsample=0.9644939659844778,
        colsample_bytree=0.7638574357957539,
        reg_alpha=0.010588210492458802,
        reg_lambda=0.15956700210656624,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
    )
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.010422259339479684,
        num_leaves=7,
        min_child_samples=8,
        subsample=0.6554581798804597,
        subsample_freq=1,
        colsample_bytree=0.9674352186510113,
        reg_alpha=0.01428180450403681,
        reg_lambda=0.10583330024545155,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    return [
        ("logreg_t15", 0.25, _build_engineered_pipeline(True, lr, native_nan=False)),
        ("extratrees_t11", 0.25, _build_engineered_pipeline(True, et, native_nan=False)),
        ("xgboost_t14", 0.25, _build_engineered_pipeline(True, xgb_clf, native_nan=True)),
        ("lightgbm_t16_nogene", 0.25, _build_engineered_pipeline(False, lgb_clf, native_nan=True)),
    ]


def predict_ens4(components: list[tuple[str, float, Pipeline]], df: pd.DataFrame) -> np.ndarray:
    """Weighted average probability prediction across ensemble components."""
    weights = np.array([w for _, w, _ in components], dtype=float)
    weights /= weights.sum()
    preds = [pipe.predict_proba(df)[:, 1] for _, _, pipe in components]
    return np.average(np.vstack(preds), axis=0, weights=weights)


def evaluate_ens4_grouped_cv(df: pd.DataFrame, n_splits: int = 3, seeds: tuple[int, ...] = (42, 142, 242)) -> dict[str, float]:
    """Evaluate locked Ens4 via repeated StratifiedGroupKFold grouped by 25-bp sequence overlap."""
    y = df["label"].astype(int).values
    groups = build_sequence_groups(df)
    fold_s, fold_ndcg, fold_ap = [], [], []
    for rep_seed in seeds:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=rep_seed)
        for tr_i, va_i in sgkf.split(df, y, groups):
            comps = build_ens4_components(seed=42)
            for _, _, pipe in comps:
                pipe.fit(df.iloc[tr_i], y[tr_i])
            scores = predict_ens4(comps, df.iloc[va_i])
            m = compute_competition_score(y[va_i], scores, k=50)
            fold_s.append(m["score"])
            fold_ndcg.append(m["ndcg50"])
            fold_ap.append(m["ap"])
    return {
        "cv_score_mean": float(np.mean(fold_s)),
        "cv_score_std": float(np.std(fold_s)),
        "cv_ndcg50_mean": float(np.mean(fold_ndcg)),
        "cv_ap_mean": float(np.mean(fold_ap)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export CardioVUS prioritization model.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/validation.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--metrics-out", type=Path, default=None, help="Optional JSON path for evaluation summary.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-refit-train-val",
        action="store_true",
        help="Export model fit strictly on train.csv (default: refit locked architecture on train+val after train-only validation).",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val)
    y_train = train_df["label"].astype(int).values
    y_val = val_df["label"].astype(int).values

    # 1. Baseline Logistic Regression (strict train -> val)
    base_pipe = build_baseline_pipeline(C=1.0, seed=args.seed)
    base_pipe.fit(train_df, y_train)
    base_val_scores = base_pipe.predict_proba(val_df)[:, 1]
    base_val_metrics = compute_competition_score(y_val, base_val_scores, k=50)
    base_val_cis = bootstrap_ci(y_val, base_val_scores, n_bootstrap=2000, seed=args.seed, k=50)

    # 2. Final locked Ens4 evaluation (strict train -> val, ZERO validation leakage)
    train_cv = evaluate_ens4_grouped_cv(train_df, n_splits=3, seeds=(args.seed, args.seed + 100, args.seed + 200))

    ens_train_only = build_ens4_components(seed=args.seed)
    comp_val_metrics = {}
    for cname, _, pipe in ens_train_only:
        pipe.fit(train_df, y_train)
        c_scores = pipe.predict_proba(val_df)[:, 1]
        comp_val_metrics[cname] = compute_competition_score(y_val, c_scores, k=50)

    ens_val_scores = predict_ens4(ens_train_only, val_df)
    ens_val_metrics = compute_competition_score(y_val, ens_val_scores, k=50)
    ens_val_cis = bootstrap_ci(y_val, ens_val_scores, n_bootstrap=2000, seed=args.seed, k=50)
    gene_diag = per_gene_diagnostics(val_df, ens_val_scores)

    # 3. Export model artifact: either locked-architecture refit on train+val (633 rows) or train-only (478 rows)
    if args.no_refit_train_val:
        final_components = ens_train_only
        fit_scope = "train_only_478"
        full_cv = None
    else:
        full_df = pd.concat([train_df, val_df], ignore_index=True)
        y_full = full_df["label"].astype(int).values
        full_cv = evaluate_ens4_grouped_cv(full_df, n_splits=4, seeds=(args.seed, args.seed + 100, args.seed + 200))
        final_components = build_ens4_components(seed=args.seed)
        for _, _, pipe in final_components:
            pipe.fit(full_df, y_full)
        fit_scope = f"train_plus_val_{len(full_df)}"

    artifact = {
        "model_name": "SarcoLinMax_Ens4_LR_ET_XGB_LGB",
        "feature_mode": "engineered",
        "fit_scope": fit_scope,
        "seed": args.seed,
        "models": [(weight, pipe) for _, weight, pipe in final_components],
        "component_names": [cname for cname, _, _ in final_components],
        "baseline_val_metrics": base_val_metrics,
        "baseline_val_cis": base_val_cis,
        "train_cv_metrics": train_cv,
        "val_metrics": ens_val_metrics,
        "val_cis": ens_val_cis,
        "full_cv_metrics": full_cv,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.output, compress=3)

    print("=== CardioVUS Final Model Training Summary (Team SarcoLinMax) ===")
    print(
        f"Baseline LogReg (train->val): S={base_val_metrics['score']:.4f} "
        f"(95% CI [{base_val_cis['score_ci95'][0]:.4f}, {base_val_cis['score_ci95'][1]:.4f}]) | "
        f"nDCG@50={base_val_metrics['ndcg50']:.4f} | "
        f"AP={base_val_metrics['ap']:.4f} (95% CI [{base_val_cis['ap_ci95'][0]:.4f}, {base_val_cis['ap_ci95'][1]:.4f}])"
    )
    print("\nIndividual Optuna-tuned components (strict train->val):")
    for cname, m in comp_val_metrics.items():
        print(
            f"  {cname:22s} -> S={m['score']:.4f} | nDCG@50={m['ndcg50']:.4f} | "
            f"AP={m['ap']:.4f} | Recall@50={m['recall50']:.4f} | ROC-AUC={m['roc_auc']:.4f}"
        )
    print(
        f"\nEns4 Train Rep-3fold StratifiedGroupKFold (n=478): "
        f"S={train_cv['cv_score_mean']:.4f} ± {train_cv['cv_score_std']:.4f} "
        f"(nDCG@50={train_cv['cv_ndcg50_mean']:.4f}, AP={train_cv['cv_ap_mean']:.4f})"
    )
    print(
        f"Ens4 Held-out Validation (strict train->val, n=155): "
        f"S={ens_val_metrics['score']:.4f} (95% CI [{ens_val_cis['score_ci95'][0]:.4f}, {ens_val_cis['score_ci95'][1]:.4f}]) | "
        f"nDCG@50={ens_val_metrics['ndcg50']:.4f} (95% CI [{ens_val_cis['ndcg50_ci95'][0]:.4f}, {ens_val_cis['ndcg50_ci95'][1]:.4f}]) | "
        f"AP={ens_val_metrics['ap']:.4f} (95% CI [{ens_val_cis['ap_ci95'][0]:.4f}, {ens_val_cis['ap_ci95'][1]:.4f}]) | "
        f"Recall@50={ens_val_metrics['recall50']:.4f} | Precision@50={ens_val_metrics['precision50']:.4f} | "
        f"ROC-AUC={ens_val_metrics['roc_auc']:.4f}"
    )
    if full_cv is not None:
        print(
            f"Ens4 Locked-Arch Rep-4fold StratifiedGroupKFold (train+val, n=633): "
            f"S={full_cv['cv_score_mean']:.4f} ± {full_cv['cv_score_std']:.4f} "
            f"(nDCG@50={full_cv['cv_ndcg50_mean']:.4f}, AP={full_cv['cv_ap_mean']:.4f})"
        )
    print("\nEns4 Held-out Validation Diagnostics by Gene:")
    print(gene_diag.to_string(index=False))
    print(f"\nExported final model artifact ({fit_scope}) to: {args.output}")

    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fit_scope": fit_scope,
            "baseline_val_metrics": base_val_metrics,
            "baseline_val_cis": base_val_cis,
            "component_val_metrics": comp_val_metrics,
            "train_cv_metrics": train_cv,
            "ens4_val_metrics": ens_val_metrics,
            "ens4_val_cis": ens_val_cis,
            "full_cv_metrics": full_cv,
            "gene_diagnostics": gene_diag.to_dict(orient="records"),
        }
        args.metrics_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
