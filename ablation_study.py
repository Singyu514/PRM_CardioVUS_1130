"""Feature-group ablation study for CardioVUS (Part C).

Quantitatively tests whether each engineered biological feature block—specifically
heuristic splice-site PWM features, heuristic coding-strand ORF/biochemistry features,
gnomAD summary features, protein position features, and explicit gene one-hot encoding—
improves performance on:
  - Repeated 3-fold StratifiedGroupKFold CV (train only, exhaustive 77-offset 25-bp grouping, ~159/fold)
  - Held-out validation.csv (overall S, nDCG@50, AP, Recall@50)
  - MYBPC3 validation AP & ROC-AUC (the baseline's primary bottleneck).

Caveats documented for scientific transparency:
  1. Composite interaction features (`lof_signal`, `lof_gene_x_lof_signal`, `rare_x_lof`,
     `pure_syn_no_splice`) overlap across the Splice and ORF blocks, so those two ablations
     are not strictly disjoint.
  2. In `features.py`, ORF features are zero-masked when `protein_position` is missing (`NA`),
     so dropping explicit `protein_position` columns still indirectly retains presence/absence
     of `protein_position` through the ORF features.
  3. Dropping explicit `gene` one-hot encoding removes only the categorical `gene` indicator;
     gene-informed biological priors (strand, protein length, MYBPC3 LoF flag, MYH7 motor
     domain) remain active.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import lightgbm as lgb
import xgboost as xgb

from features import CardioVUSFeatureExtractor
from hpo_search import build_sequence_groups
from metrics import compute_competition_score, per_gene_diagnostics

warnings.filterwarnings("ignore")


SPLICE_PREFIXES = (
    "donor_", "acc_", "hits_canon_", "noncoding_x_canon_splice",
    "splice_", "is_strong_donor_loss", "is_strong_acc_loss", "is_strong_splice_loss",
    "min_dist_strong_splice", "pyr_", "pure_syn_no_splice",
)
ORF_PREFIXES = (
    "orf_", "exp_", "non_lof_gene_x_missense", "rare_x_missense", "rare_x_synonymous",
    "pure_syn_no_splice",
)
LOF_COMPOSITE_COLS = ("lof_signal", "lof_gene_x_lof_signal", "rare_x_lof")
GNOMAD_ENG_COLS = (
    "af_n_reported", "af_all_missing", "af_max_obs_log10", "af_min_obs_log10",
    "af_gt_1e5", "af_gt_4e5", "af_gt_1e4", "af_absent_or_ultra_rare",
    "grpmax_minus_genomes_log10", "rare_x_lof", "rare_x_missense", "rare_x_synonymous",
)


def _select_columns_drop(df: pd.DataFrame, drop_cols: set[str]) -> pd.DataFrame:
    keep = [c for c in df.columns if c not in drop_cols]
    return df[keep].copy()


def _build_ens4_pipelines(cat_cols: list[str], seed: int = 42) -> list[Pipeline]:
    """Build the 4 Optuna-selected regularized model pipelines with identical preprocessing rules."""
    def _prep(native_nan: bool, use_gene: bool) -> ColumnTransformer:
        transformers = []
        if use_gene and cat_cols:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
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
        return ColumnTransformer(transformers=transformers, remainder="drop")

    # Trial #15 LogReg, Trial #11 ExtraTrees, Trial #14 XGBoost, Trial #16 LightGBM
    return [
        Pipeline([
            ("prep", _prep(native_nan=False, use_gene=True)),
            ("model", LogisticRegression(C=0.02353845, l1_ratio=0.0, class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=seed)),
        ]),
        Pipeline([
            ("prep", _prep(native_nan=False, use_gene=True)),
            ("model", ExtraTreesClassifier(n_estimators=350, max_depth=9, min_samples_leaf=4, max_features=0.5, random_state=seed, n_jobs=-1)),
        ]),
        Pipeline([
            ("prep", _prep(native_nan=True, use_gene=True)),
            ("model", xgb.XGBClassifier(n_estimators=350, learning_rate=0.04385627, max_depth=2, min_child_weight=2.454658, subsample=0.964494, colsample_bytree=0.763857, reg_alpha=0.010588, reg_lambda=0.159567, eval_metric="logloss", random_state=seed, n_jobs=1)),
        ]),
        Pipeline([
            ("prep", _prep(native_nan=True, use_gene=False)),
            ("model", lgb.LGBMClassifier(n_estimators=400, learning_rate=0.01042226, num_leaves=7, min_child_samples=8, subsample=0.655458, subsample_freq=1, colsample_bytree=0.967435, reg_alpha=0.014282, reg_lambda=0.105833, random_state=seed, n_jobs=1, verbose=-1)),
        ]),
    ]


def eval_feature_subset(
    name: str,
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    val_df: pd.DataFrame,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    cat_cols: list[str],
) -> dict:
    # 1. Repeated 3-fold StratifiedGroupKFold CV
    fold_s = []
    for tr_i, va_i in cv_splits:
        preds_list = []
        for pipe in _build_ens4_pipelines(cat_cols):
            pipe.fit(X_tr.iloc[tr_i], y_train[tr_i])
            preds_list.append(pipe.predict_proba(X_tr.iloc[va_i])[:, 1])
        blend = np.mean(preds_list, axis=0)
        fold_s.append(compute_competition_score(y_train[va_i], blend, k=50)["score"])

    # 2. Full train -> held-out validation
    val_list = []
    for pipe in _build_ens4_pipelines(cat_cols):
        pipe.fit(X_tr, y_train)
        val_list.append(pipe.predict_proba(X_va)[:, 1])
    val_blend = np.mean(val_list, axis=0)
    m_val = compute_competition_score(y_val, val_blend, k=50)

    g_diag = per_gene_diagnostics(val_df, val_blend).set_index("gene")
    mybpc3_ap = float(g_diag.loc["MYBPC3", "ap"])
    mybpc3_auc = float(g_diag.loc["MYBPC3", "roc_auc"])
    tpm1_ap = float(g_diag.loc["TPM1", "ap"])

    return {
        "configuration": name,
        "n_features": X_tr.shape[1],
        "cv_S_mean": round(float(np.mean(fold_s)), 4),
        "cv_S_std": round(float(np.std(fold_s)), 4),
        "val_S": round(m_val["score"], 4),
        "val_ndcg50": round(m_val["ndcg50"], 4),
        "val_ap": round(m_val["ap"], 4),
        "val_recall50": round(m_val["recall50"], 4),
        "val_mybpc3_ap": round(mybpc3_ap, 4),
        "val_mybpc3_auc": round(mybpc3_auc, 4),
        "val_tpm1_ap": round(tpm1_ap, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feature-group ablation study.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/validation.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/ablation_results.csv"))
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val)
    y_train = train_df["label"].astype(int).values
    y_val = val_df["label"].astype(int).values
    groups = build_sequence_groups(train_df)

    cv_splits = []
    for rep_seed in (42, 142):
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=rep_seed)
        for tr_i, va_i in sgkf.split(train_df, y_train, groups):
            cv_splits.append((tr_i, va_i))

    X_tr_base = CardioVUSFeatureExtractor(mode="baseline").transform(train_df)
    X_va_base = CardioVUSFeatureExtractor(mode="baseline").transform(val_df)

    X_tr_full = CardioVUSFeatureExtractor(mode="engineered", include_gene_cat=True).transform(train_df)
    X_va_full = CardioVUSFeatureExtractor(mode="engineered", include_gene_cat=True).transform(val_df)

    all_cols = list(X_tr_full.columns)
    splice_cols = {c for c in all_cols if c.startswith(SPLICE_PREFIXES)} | set(LOF_COMPOSITE_COLS)
    orf_cols = {c for c in all_cols if c.startswith(ORF_PREFIXES)} | set(LOF_COMPOSITE_COLS)
    gnomad_all_cols = {c for c in all_cols if ("gnomad" in c.lower() or "grpmax" in c.lower() or c in GNOMAD_ENG_COLS)}
    prot_cols = {c for c in all_cols if ("protein_" in c or c == "is_myh7_motor_domain")}

    experiments = [
        ("1. Baseline features (Ens4)", X_tr_base, X_va_base, ["gene", "ref", "alt"]),
        ("2. Full Engineered (Ens4)", X_tr_full, X_va_full, ["gene"]),
        ("3. Full minus Splice PWM & splice-LoF", _select_columns_drop(X_tr_full, splice_cols), _select_columns_drop(X_va_full, splice_cols), ["gene"]),
        ("4. Full minus ORF & AA biochemistry", _select_columns_drop(X_tr_full, orf_cols), _select_columns_drop(X_va_full, orf_cols), ["gene"]),
        ("5. Full minus ALL gnomAD AF features", _select_columns_drop(X_tr_full, gnomad_all_cols), _select_columns_drop(X_va_full, gnomad_all_cols), ["gene"]),
        ("6. Full minus explicit protein_position cols", _select_columns_drop(X_tr_full, prot_cols), _select_columns_drop(X_va_full, prot_cols), ["gene"]),
        ("7. Full minus explicit gene one-hot", _select_columns_drop(X_tr_full, {"gene"}), _select_columns_drop(X_va_full, {"gene"}), []),
    ]

    rows = []
    for name, xtr, xva, cats in experiments:
        res = eval_feature_subset(name, xtr, xva, y_train, y_val, val_df, cv_splits, cats)
        rows.append(res)
        print(
            f"{res['configuration']:42s} | n_f={res['n_features']:2d} | CV S={res['cv_S_mean']:.4f} "
            f"| VAL S={res['val_S']:.4f} (nDCG={res['val_ndcg50']:.4f}, AP={res['val_ap']:.4f}) "
            f"| MYBPC3 AP={res['val_mybpc3_ap']:.4f} (AUC={res['val_mybpc3_auc']:.4f})",
            flush=True,
        )

    out_df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"\nSaved ablation table to {args.output}")


if __name__ == "__main__":
    main()
