"""Reproducible Part A Data Audit script for the CardioVUS Challenge.

Performs and documents programmatic data integrity checks across all unmodified datasets:
- Missing variant_id, duplicate variant_id
- Valid REF/ALT nucleotides (strictly in {A, C, G, T}) and ref != alt
- Exact 101-bp A/C/G/T sequence length/alphabet and sequence_101bp[50] == ref
- Valid allele frequency ranges (finite and within [0, 1]) and positive protein_position
- Complete missing-value statistics across ALL columns
- Exhaustive 40-bp substring overlap across all 62 possible offsets (0..61)
- Gene distribution, class balance, and missingness-vs-label breakdown
- Explicit distinction between missing AF annotations (NA) and confirmed absence in gnomAD
- Missingness & imputation strategy matching the final Ens4 model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


AF_COLS = ["gnomad_af", "gnomAD_exomes_AF", "gnomAD_genomes_AF", "gnomAD_genomes_AF_grpmax"]
VALID_BASES = {"A", "C", "G", "T"}


def run_audit(data_dir: Path) -> str:
    dfs = {
        name: pd.read_csv(data_dir / f"{name}.csv")
        for name in ["train", "validation", "vus", "smoke"]
    }

    lines: list[str] = []
    lines.append("# CardioVUS Challenge — Reproducible Data Audit (Part A)\n")
    lines.append("Generated reproducibly by `audit_data.py` without modifying any original `data/*.csv` files.\n")

    # 1. Programmatic integrity checks
    lines.append("## 1. Dataset Dimensions, Sequence/Allele Validity & Range Checks\n")
    lines.append(
        "| Split | Rows | Missing ID | Unique IDs | Valid REF/ALT (`ACGT`) | `ref != alt` "
        "| Valid 101bp `ACGT` | `seq[50] == ref` | AF in `[0,1]` (non-NA) | `prot_pos > 0` (non-NA) | Excluded |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    issues: list[str] = []
    for name, df in dfs.items():
        n = len(df)
        missing_id = int(df["variant_id"].isna().sum() + (df["variant_id"].astype(str).str.strip() == "").sum())
        n_uid = int(df["variant_id"].nunique(dropna=True))

        ref_ok = df["ref"].astype(str).isin(VALID_BASES)
        alt_ok = df["alt"].astype(str).isin(VALID_BASES)
        ref_alt_valid = int((ref_ok & alt_ok).sum())
        diff_ok = int((df["ref"] != df["alt"]).sum())

        seqs = df["sequence_101bp"].fillna("").astype(str)
        valid_101 = int(((seqs.str.len() == 101) & seqs.apply(lambda s: set(s) <= VALID_BASES)).sum())
        center_ok = int(((seqs.str.len() == 101) & (seqs.str[50] == df["ref"])).sum())

        # Check all non-missing AF values are finite and in [0, 1]
        af_bad = 0
        for col in AF_COLS:
            vals = pd.to_numeric(df[col], errors="coerce")
            non_na_raw = df[col].notna().sum()
            non_na_num = vals.notna().sum()
            parse_fail = int(non_na_raw - non_na_num)
            out_of_range = int(((vals < 0.0) | (vals > 1.0) | (~np.isfinite(vals.fillna(0.0)))).sum())
            af_bad += parse_fail + out_of_range

        prot_vals = pd.to_numeric(df["protein_position"], errors="coerce")
        prot_parse_fail = int(df["protein_position"].notna().sum() - prot_vals.notna().sum())
        prot_bad = prot_parse_fail + int((prot_vals <= 0).sum())

        if missing_id > 0:
            issues.append(f"`{name}.csv`: {missing_id} missing variant_id(s)")
        if n_uid != n:
            issues.append(f"`{name}.csv`: {n - n_uid} duplicate variant_id(s)")
        if ref_alt_valid != n:
            issues.append(f"`{name}.csv`: {n - ref_alt_valid} invalid REF/ALT base(s)")
        if diff_ok != n:
            issues.append(f"`{name}.csv`: {n - diff_ok} row(s) with ref == alt")
        if valid_101 != n:
            issues.append(f"`{name}.csv`: {n - valid_101} invalid 101-bp sequence(s)")
        if center_ok != n:
            issues.append(f"`{name}.csv`: {n - center_ok} row(s) with seq[50] != ref")
        if af_bad > 0:
            issues.append(f"`{name}.csv`: {af_bad} out-of-range/non-numeric AF value(s)")
        if prot_bad > 0:
            issues.append(f"`{name}.csv`: {prot_bad} non-positive/non-numeric protein_position value(s)")

        af_status = "PASS (0 bad)" if af_bad == 0 else f"FAIL ({af_bad} bad)"
        prot_status = "PASS (0 bad)" if prot_bad == 0 else f"FAIL ({prot_bad} bad)"
        lines.append(
            f"| `{name}.csv` | {n} | {missing_id} | {n_uid}/{n} | {ref_alt_valid}/{n} | {diff_ok}/{n} "
            f"| {valid_101}/{n} | {center_ok}/{n} | {af_status} | {prot_status} | 0 |"
        )

    # Programmatic integrity & record-exclusion conclusion
    if not issues:
        lines.append(
            "\n**Programmatic integrity conclusion & record exclusion:** All automated checks passed with **0 violations** "
            "across all four datasets (`train.csv`, `validation.csv`, `vus.csv`, `smoke.csv`). Consequently, **0 records were "
            "excluded** from any split.\n"
        )
    else:
        lines.append("\n**Programmatic integrity issues detected:**\n")
        for iss in issues:
            lines.append(f"- {iss}")
        lines.append("")

    # 2. Cross-split overlap (checking ALL 62 possible 40-bp offsets 0..61)
    lines.append("## 2. Cross-Split Overlap & Local Sequence Substring Check\n")
    lines.append(
        "| Pair (`Split A` vs `Split B`) | Shared `variant_id` | Exact `(gene,ref,alt,seq)` Overlap "
        "| Shared 101bp Sequence | Split-B Variants Sharing ≥1 40-bp Substring with Split-A (all 62 offsets) |"
    )
    lines.append("|---|---:|---:|---:|---:|")

    tr_va_40_matches = None
    for a, b in [("train", "validation"), ("train", "vus"), ("validation", "vus"), ("validation", "smoke")]:
        id_ov = len(set(dfs[a]["variant_id"]).intersection(set(dfs[b]["variant_id"])))
        key_cols = ["gene", "ref", "alt", "sequence_101bp"]
        var_ov = len(set(zip(*(dfs[a][c] for c in key_cols))).intersection(set(zip(*(dfs[b][c] for c in key_cols)))))
        seq_ov = len(set(dfs[a]["sequence_101bp"]).intersection(set(dfs[b]["sequence_101bp"])))

        # Exhaustive check across ALL 62 possible 40-bp positions (indices 0..61 in 101-bp sequences)
        substrings_a = {seq[i:i + 40] for seq in dfs[a]["sequence_101bp"] for i in range(62)}
        matching_b_variants = sum(
            1 for seq in dfs[b]["sequence_101bp"] if any(seq[i:i + 40] in substrings_a for i in range(62))
        )
        if (a, b) == ("train", "validation"):
            tr_va_40_matches = matching_b_variants
        lines.append(f"| `{a}` vs `{b}` | {id_ov} | {var_ov} | {seq_ov} | {matching_b_variants}/{len(dfs[b])} |")

    if tr_va_40_matches == 0:
        lines.append(
            "\nAcross all 62 possible 40-bp substring offsets, **0/155** `validation.csv` variants share a 40-bp substring "
            "with `train.csv`. While genomic coordinates are not provided (so full physical genomic-block separation cannot be "
            "confirmed from these CSVs alone), this shows low local sequence overlap and motivates using sequence-cluster "
            "`StratifiedGroupKFold` during CV. As documented, `smoke.csv` is a 12-variant unlabeled format-check subset sampled "
            "from `validation.csv`.\n"
        )
    else:
        lines.append(
            f"\nAcross all 62 possible 40-bp substring offsets, **{tr_va_40_matches}/155** `validation.csv` variants share "
            "at least one 40-bp substring with `train.csv` (indicating local sequence proximity between some train and "
            "validation variants; full genomic coordinates are not provided).\n"
        )

    # 3. Gene distribution & class balance
    lines.append("## 3. Gene Distribution & Class Balance Across Splits\n")
    genes = sorted(set(dfs["train"]["gene"]) | set(dfs["validation"]["gene"]) | set(dfs["vus"]["gene"]))
    lines.append("| Gene | Train n | Train P/LP (rate) | Val n | Val P/LP (rate) | VUS n (share) | Smoke n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for g in genes:
        tr_g = dfs["train"][dfs["train"]["gene"] == g]
        va_g = dfs["validation"][dfs["validation"]["gene"] == g]
        vu_g = dfs["vus"][dfs["vus"]["gene"] == g]
        sm_g = dfs["smoke"][dfs["smoke"]["gene"] == g]
        tr_str = f"{int(tr_g['label'].sum())} ({tr_g['label'].mean():.3f})" if len(tr_g) else "0 (—)"
        va_str = f"{int(va_g['label'].sum())} ({va_g['label'].mean():.3f})" if len(va_g) else "0 (—)"
        vu_str = f"{len(vu_g)} ({100 * len(vu_g) / len(dfs['vus']):.1f}%)"
        lines.append(f"| `{g}` | {len(tr_g)} | {tr_str} | {len(va_g)} | {va_str} | {vu_str} | {len(sm_g)} |")

    tr_tot = f"{int(dfs['train']['label'].sum())} ({dfs['train']['label'].mean():.3f})"
    va_tot = f"{int(dfs['validation']['label'].sum())} ({dfs['validation']['label'].mean():.3f})"
    lines.append(
        f"| **Total** | **{len(dfs['train'])}** | **{tr_tot}** | **{len(dfs['validation'])}** | **{va_tot}** "
        f"| **{len(dfs['vus'])} (100%)** | **{len(dfs['smoke'])}** |\n"
    )

    lines.append(
        "**Gene distribution shift:** `TNNI3` (30 train variants) and `ACTC1` (1 train variant) do not appear in "
        "`validation.csv`, while `MYL3` has 0/18 positive examples in `train.csv` and 1/18 in `validation.csv`. "
        "This motivates transferable sequence/biochemical features, testing models without explicit gene categorical encoding, "
        "and Leave-One-Gene-Out (LOGO) verification.\n"
    )

    # 4. Missing-value statistics for ALL columns
    lines.append("## 4. Missing-Value Statistics Across All Columns\n")
    all_cols = list(dfs["train"].columns)
    lines.append("| Column | Train NA (%) | Validation NA (%) | VUS NA (%) | Smoke NA (%) |")
    lines.append("|---|---:|---:|---:|---:|")
    for col in all_cols:
        vals = []
        for name in ["train", "validation", "vus", "smoke"]:
            if col not in dfs[name].columns:
                vals.append("N/A (absent)")
            else:
                cnt = int(dfs[name][col].isna().sum())
                pct = 100.0 * cnt / len(dfs[name])
                vals.append(f"{cnt} ({pct:.1f}%)")
        lines.append(f"| `{col}` | {' | '.join(vals)} |")

    vus_af_na_pct = 100.0 * dfs["vus"]["gnomad_af"].isna().mean()
    tr_af_na_pct = 100.0 * dfs["train"]["gnomad_af"].isna().mean()
    va_af_na_pct = 100.0 * dfs["validation"]["gnomad_af"].isna().mean()
    vus_g_na_pct = 100.0 * dfs["vus"]["gnomAD_genomes_AF"].isna().mean()
    lines.append(
        f"\n**Higher AF missingness in VUS (and meaning of missing AF):** `gnomad_af` is missing (`NA`) in **{vus_af_na_pct:.1f}%** "
        f"of `vus.csv` compared to **{tr_af_na_pct:.1f}%** in `train.csv` and **{va_af_na_pct:.1f}%** in `validation.csv` "
        f"(`gnomAD_genomes_AF` is missing in **{vus_g_na_pct:.1f}%** of VUS). Crucially, a **missing AF annotation (`NA`) is not "
        "equivalent to confirmed absence in gnomAD** (nor to an allele frequency of zero): it may reflect unannotated status, "
        "insufficient sequencing coverage, or non-observation in the queried gnomAD release.\n"
    )

    # 5. Missingness vs Label & Final-Model Imputation Strategy
    lines.append("## 5. Missingness vs. Label (`NA` vs `==0` vs `>0`) and Final-Model Imputation Strategy\n")
    lines.append("| Column | Train `NA` n (P/LP) | Train `==0` n (P/LP) | Train `>0` n (P/LP) | Val `NA` n (P/LP) | Val `==0` n (P/LP) | Val `>0` n (P/LP) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for col in ["protein_position", *AF_COLS]:
        cells = []
        for split in ["train", "validation"]:
            df = dfs[split]
            for mask in [df[col].isna(), df[col] == 0, df[col] > 0]:
                n = int(mask.sum())
                pr = f"{df.loc[mask, 'label'].mean():.3f}" if n > 0 else "—"
                cells.append(f"{n} ({pr})")
        lines.append(f"| `{col}` | {' | '.join(cells)} |")

    lines.append(
        "\n**Missing-value and imputation strategy (matching the final `Ens4` model in `train.py`):**\n"
        "- **Missing AF is never silently replaced by zero.** Every AF column (and `protein_position`) gets explicit binary "
        "indicators (`*_is_missing`, `*_is_zero`) plus cross-source counts (`af_n_reported`, `af_all_missing`).\n"
        "- **Logistic Regression (`logreg_t15`) & ExtraTrees (`extratrees_t11`) components (and the Baseline LogReg):** "
        "numeric/log10-AF features are imputed via `SimpleImputer(strategy='median')` followed by `StandardScaler()`, fit "
        "**strictly inside each training fold** (zero leakage). Pairing fold-specific median imputation with explicit missingness "
        "flags prevents `NA` from being conflated with `0` and is robust to heavy right-skewed AF distributions.\n"
        "- **XGBoost (`xgboost_t14`) & LightGBM (`lightgbm_t16_nogene`) components:** receive the raw `NaN` numeric/log-AF "
        "features directly via native missing-value split routing alongside the explicit missingness indicators (no median imputation).\n"
    )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible Part A data audit report.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("reports/data_audit.md"))
    args = parser.parse_args()

    md = run_audit(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    print(f"Wrote reproducible data audit to {args.output}")


if __name__ == "__main__":
    main()
