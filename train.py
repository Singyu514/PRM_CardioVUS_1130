"""Train and evaluate the CardioVUS variant-prioritization pipeline.

Step B baseline: regularized Logistic Regression with explicit missingness
indicators, log-transformed gnomAD allele frequencies, and basic sequence context.
All preprocessing parameters (imputation medians, scaling, encodings) are fit
strictly inside the scikit-learn Pipeline on training folds only (zero leakage).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CardioVUSFeatureExtractor
from metrics import bootstrap_ci, compute_competition_score, per_gene_diagnostics


CATEGORICAL_COLS_BASELINE = ["gene", "ref", "alt"]


def build_baseline_pipeline(C: float = 1.0, seed: int = 42) -> Pipeline:
    """Build a leakage-free baseline Logistic Regression pipeline."""
    extractor = CardioVUSFeatureExtractor(mode="baseline")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS_BASELINE,
            ),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                make_column_selector(dtype_include=np.number),
            ),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        C=C,
        max_iter=2000,
        random_state=seed,
        solver="lbfgs",
    )

    return Pipeline(
        steps=[
            ("features", extractor),
            ("preprocess", preprocessor),
            ("model", clf),
        ]
    )


def evaluate_cv(train_df: pd.DataFrame, C: float = 1.0, seed: int = 42, n_splits: int = 5) -> dict[str, float]:
    """Run stratified K-fold cross-validation on training data only."""
    y = train_df["label"].astype(int).values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_scores = np.zeros(len(train_df), dtype=float)

    for tr_idx, va_idx in skf.split(train_df, y):
        pipe = build_baseline_pipeline(C=C, seed=seed)
        pipe.fit(train_df.iloc[tr_idx], y[tr_idx])
        oof_scores[va_idx] = pipe.predict_proba(train_df.iloc[va_idx])[:, 1]

    return compute_competition_score(y, oof_scores, k=50)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CardioVUS prioritization model.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/validation.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--C", type=float, default=1.0, help="Inverse L2 regularization for LogisticRegression.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val)

    y_train = train_df["label"].astype(int).values
    y_val = val_df["label"].astype(int).values

    # 1. Cross-validation on train only
    cv_metrics = evaluate_cv(train_df, C=args.C, seed=args.seed, n_splits=5)

    # 2. Fit on full training split (never touching validation)
    pipeline = build_baseline_pipeline(C=args.C, seed=args.seed)
    pipeline.fit(train_df, y_train)

    # 3. Evaluate on held-out validation split
    val_scores = pipeline.predict_proba(val_df)[:, 1]
    val_metrics = compute_competition_score(y_val, val_scores, k=50)
    val_cis = bootstrap_ci(y_val, val_scores, n_bootstrap=2000, seed=args.seed, k=50)
    gene_diag = per_gene_diagnostics(val_df, val_scores)

    # 4. Save reproducible artifact
    args.output.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "model_name": "baseline_logistic_regression",
        "feature_mode": "baseline",
        "seed": args.seed,
        "train_rows": len(train_df),
        "cv_metrics": cv_metrics,
        "val_metrics": val_metrics,
        "val_cis": val_cis,
    }
    joblib.dump(artifact, args.output)

    print("=== CardioVUS Baseline Training Summary ===")
    print(f"Model: baseline_logistic_regression (C={args.C}, seed={args.seed})")
    print(
        f"Train 5-fold OOF -> S={cv_metrics['score']:.4f} | "
        f"nDCG@50={cv_metrics['ndcg50']:.4f} | AP={cv_metrics['ap']:.4f} | "
        f"Recall@50={cv_metrics['recall50']:.4f} | ROC-AUC={cv_metrics['roc_auc']:.4f}"
    )
    print(
        f"Validation (n={len(val_df)}) -> S={val_metrics['score']:.4f} "
        f"(95% CI [{val_cis['score_ci95'][0]:.4f}, {val_cis['score_ci95'][1]:.4f}]) | "
        f"nDCG@50={val_metrics['ndcg50']:.4f} "
        f"(95% CI [{val_cis['ndcg50_ci95'][0]:.4f}, {val_cis['ndcg50_ci95'][1]:.4f}]) | "
        f"AP={val_metrics['ap']:.4f} "
        f"(95% CI [{val_cis['ap_ci95'][0]:.4f}, {val_cis['ap_ci95'][1]:.4f}]) | "
        f"Recall@50={val_metrics['recall50']:.4f} | ROC-AUC={val_metrics['roc_auc']:.4f}"
    )
    print("\nValidation diagnostics by gene:")
    print(gene_diag.to_string(index=False))
    print(f"\nSaved model artifact to: {args.output}")


if __name__ == "__main__":
    main()
