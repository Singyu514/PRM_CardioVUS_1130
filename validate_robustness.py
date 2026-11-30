"""Reproducible robustness verification for CardioVUS (Team SarcoLinMax).

Provides verifiable, saved evidence (`reports/robustness_checks.json`) for:
1. Exhaustive 77-offset 25-bp sequence-overlap clustering statistics (61 clusters on train.csv)
   and corrected Repeated 3-fold StratifiedGroupKFold CV on `data/train.csv`.
2. Leave-One-Gene-Out (LOGO) CV on `data/train.csv` (478 variants) for Ens4 and each of its
   4 individual components, assessing generalization to held-out genes.
3. Grouped Learning Curve (12 folds = 3 repeats x 4-fold StratifiedGroupKFold on train+val
   = 633 variants, ~158 variants/fold matching hidden test size, exhaustive 77-offset grouping)
   comparing 75% vs 100% training fold size (justifying the locked-architecture train+val refit).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from hpo_search import build_sequence_groups
from metrics import compute_competition_score
from train import build_ens4_components, predict_ens4

warnings.filterwarnings("ignore")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible LOGO CV and grouped learning curve checks.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/validation.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/robustness_checks.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val)
    full_df = pd.concat([train_df, val_df], ignore_index=True)

    y_tr = train_df["label"].astype(int).values
    y_full = full_df["label"].astype(int).values

    # 1. Exhaustive 77-offset clustering & corrected 3x3 StratifiedGroupKFold CV on train.csv
    groups_tr = build_sequence_groups(train_df)
    n_clusters_tr = int(len(np.unique(groups_tr)))

    tr_fold_s, tr_fold_ndcg, tr_fold_ap = [], [], []
    for rep_seed in (args.seed, args.seed + 100, args.seed + 200):
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=rep_seed)
        for tr_i, va_i in sgkf.split(train_df, y_tr, groups_tr):
            comps = build_ens4_components(seed=args.seed)
            for _, _, pipe in comps:
                pipe.fit(train_df.iloc[tr_i], y_tr[tr_i])
            sc = predict_ens4(comps, train_df.iloc[va_i])
            m = compute_competition_score(y_tr[va_i], sc, k=50)
            tr_fold_s.append(m["score"])
            tr_fold_ndcg.append(m["ndcg50"])
            tr_fold_ap.append(m["ap"])

    # 2. Leave-One-Gene-Out (LOGO) CV on train.csv (478 variants)
    comp_names = [cname for cname, _, _ in build_ens4_components(seed=args.seed)]
    logo_comp_preds = {cname: np.zeros(len(train_df), dtype=float) for cname in comp_names}
    logo_ens_preds = np.zeros(len(train_df), dtype=float)

    for gene in sorted(train_df["gene"].unique()):
        mask = (train_df["gene"] == gene).values
        comps = build_ens4_components(seed=args.seed)
        for cname, _, pipe in comps:
            pipe.fit(train_df.iloc[~mask], y_tr[~mask])
            logo_comp_preds[cname][mask] = pipe.predict_proba(train_df.iloc[mask])[:, 1]
        logo_ens_preds[mask] = predict_ens4(comps, train_df.iloc[mask])

    logo_results = {
        "ens4": compute_competition_score(y_tr, logo_ens_preds, k=50),
        "components": {
            cname: compute_competition_score(y_tr, preds, k=50)
            for cname, preds in logo_comp_preds.items()
        },
    }

    # 3. Exhaustive 77-offset 12-fold Grouped Learning Curve on train+val (633 variants)
    groups_full = build_sequence_groups(full_df)
    n_clusters_full = int(len(np.unique(groups_full)))
    rng = np.random.default_rng(args.seed)

    s75, n75, a75 = [], [], []
    s100, n100, a100 = [], [], []

    for rep_seed in (args.seed, args.seed + 100, args.seed + 200):
        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=rep_seed)
        for tr_i, te_i in sgkf.split(full_df, y_full, groups_full):
            # 100% training fold
            c100 = build_ens4_components(seed=args.seed)
            for _, _, pipe in c100:
                pipe.fit(full_df.iloc[tr_i], y_full[tr_i])
            m100 = compute_competition_score(y_full[te_i], predict_ens4(c100, full_df.iloc[te_i]), k=50)
            s100.append(m100["score"])
            n100.append(m100["ndcg50"])
            a100.append(m100["ap"])

            # 75% stratified training subsample (matches 478/633 ratio)
            pos_i = tr_i[y_full[tr_i] == 1]
            neg_i = tr_i[y_full[tr_i] == 0]
            sub_tr = np.concatenate([
                rng.choice(pos_i, size=int(round(0.75 * len(pos_i))), replace=False),
                rng.choice(neg_i, size=int(round(0.75 * len(neg_i))), replace=False),
            ])
            c75 = build_ens4_components(seed=args.seed)
            for _, _, pipe in c75:
                pipe.fit(full_df.iloc[sub_tr], y_full[sub_tr])
            m75 = compute_competition_score(y_full[te_i], predict_ens4(c75, full_df.iloc[te_i]), k=50)
            s75.append(m75["score"])
            n75.append(m75["ndcg50"])
            a75.append(m75["ap"])

    wins = int(sum(a > b + 1e-9 for a, b in zip(s100, s75)))
    ties = int(sum(abs(a - b) <= 1e-9 for a, b in zip(s100, s75)))
    losses = int(len(s100) - wins - ties)

    payload = {
        "seed": args.seed,
        "grouping": "exhaustive_77_offsets_25bp_same_gene",
        "train_n_clusters": n_clusters_tr,
        "full_train_val_n_clusters": n_clusters_full,
        "corrected_train_rep3fold_cv": {
            "n_folds": len(tr_fold_s),
            "score_mean": round(float(np.mean(tr_fold_s)), 6),
            "score_std": round(float(np.std(tr_fold_s)), 6),
            "ndcg50_mean": round(float(np.mean(tr_fold_ndcg)), 6),
            "ap_mean": round(float(np.mean(tr_fold_ap)), 6),
        },
        "logo_cv_train_478": logo_results,
        "learning_curve_12fold_train_val_633": {
            "n_folds": len(s100),
            "size_75pct_score_mean": round(float(np.mean(s75)), 6),
            "size_75pct_score_std": round(float(np.std(s75)), 6),
            "size_75pct_ndcg50_mean": round(float(np.mean(n75)), 6),
            "size_75pct_ap_mean": round(float(np.mean(a75)), 6),
            "size_100pct_score_mean": round(float(np.mean(s100)), 6),
            "size_100pct_score_std": round(float(np.std(s100)), 6),
            "size_100pct_ndcg50_mean": round(float(np.mean(n100)), 6),
            "size_100pct_ap_mean": round(float(np.mean(a100)), 6),
            "delta_S": round(float(np.mean(s100) - np.mean(s75)), 6),
            "delta_ndcg50": round(float(np.mean(n100) - np.mean(n75)), 6),
            "delta_ap": round(float(np.mean(a100) - np.mean(a75)), 6),
            "wins_ties_losses_100_vs_75": [wins, ties, losses],
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== Reproducible Robustness Verification Summary ===")
    print(f"Exhaustive 77-offset clusters: train={n_clusters_tr}, train+val={n_clusters_full}")
    c = payload["corrected_train_rep3fold_cv"]
    print(f"Corrected Train Rep-3fold CV (9 folds): S={c['score_mean']:.6f} +/- {c['score_std']:.6f} (nDCG@50={c['ndcg50_mean']:.4f}, AP={c['ap_mean']:.4f})")
    print(f"Train LOGO CV (478 rows): Ens4 S={logo_results['ens4']['score']:.4f} (AP={logo_results['ens4']['ap']:.4f})")
    for cname, lm in logo_results["components"].items():
        print(f"  LOGO {cname:22s}: S={lm['score']:.4f} (AP={lm['ap']:.4f})")
    lc = payload["learning_curve_12fold_train_val_633"]
    print(
        f"Learning Curve (12 folds, 77-offset): 75% S={lc['size_75pct_score_mean']:.4f} -> "
        f"100% S={lc['size_100pct_score_mean']:.4f} (dS={lc['delta_S']:+.4f}, "
        f"d_nDCG@50={lc['delta_ndcg50']:+.4f}, d_AP={lc['delta_ap']:+.4f}, W/T/L={wins}/{ties}/{losses})"
    )
    print(f"Saved evidence to {args.output}")


if __name__ == "__main__":
    main()
