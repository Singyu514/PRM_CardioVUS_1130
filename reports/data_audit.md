# CardioVUS Challenge — Reproducible Data Audit (Part A)

Generated reproducibly by `audit_data.py` without modifying any original `data/*.csv` files.

## 1. Dataset Dimensions, Sequence/Allele Validity & Range Checks

| Split | Rows | Missing ID | Unique IDs | Valid REF/ALT (`ACGT`) | `ref != alt` | Valid 101bp `ACGT` | `seq[50] == ref` | AF in `[0,1]` (non-NA) | `prot_pos > 0` (non-NA) | Excluded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train.csv` | 478 | 0 | 478/478 | 478/478 | 478/478 | 478/478 | 478/478 | PASS (0 bad) | PASS (0 bad) | 0 |
| `validation.csv` | 155 | 0 | 155/155 | 155/155 | 155/155 | 155/155 | 155/155 | PASS (0 bad) | PASS (0 bad) | 0 |
| `vus.csv` | 4185 | 0 | 4185/4185 | 4185/4185 | 4185/4185 | 4185/4185 | 4185/4185 | PASS (0 bad) | PASS (0 bad) | 0 |
| `smoke.csv` | 12 | 0 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | PASS (0 bad) | PASS (0 bad) | 0 |

**Programmatic integrity conclusion & record exclusion:** All automated checks passed with **0 violations** across all four datasets (`train.csv`, `validation.csv`, `vus.csv`, `smoke.csv`). Consequently, **0 records were excluded** from any split.

## 2. Cross-Split Overlap & Local Sequence Substring Check

| Pair (`Split A` vs `Split B`) | Shared `variant_id` | Exact `(gene,ref,alt,seq)` Overlap | Shared 101bp Sequence | Split-B Variants Sharing ≥1 40-bp Substring with Split-A (all 62 offsets) |
|---|---:|---:|---:|---:|
| `train` vs `validation` | 0 | 0 | 0 | 0/155 |
| `train` vs `vus` | 0 | 0 | 33 | 2216/4185 |
| `validation` vs `vus` | 0 | 0 | 14 | 715/4185 |
| `validation` vs `smoke` | 12 | 12 | 12 | 12/12 |

Across all 62 possible 40-bp substring offsets, **0/155** `validation.csv` variants share a 40-bp substring with `train.csv`. While genomic coordinates are not provided (so full physical genomic-block separation cannot be confirmed from these CSVs alone), this shows low local sequence overlap and motivates using sequence-cluster `StratifiedGroupKFold` during CV. As documented, `smoke.csv` is a 12-variant unlabeled format-check subset sampled from `validation.csv`.

## 3. Gene Distribution & Class Balance Across Splits

| Gene | Train n | Train P/LP (rate) | Val n | Val P/LP (rate) | VUS n (share) | Smoke n |
|---|---:|---:|---:|---:|---:|---:|
| `ACTC1` | 1 | 1 (1.000) | 0 | 0 (—) | 87 (2.1%) | 0 |
| `MYBPC3` | 279 | 100 (0.358) | 51 | 18 (0.353) | 1289 (30.8%) | 6 |
| `MYH7` | 94 | 63 (0.670) | 41 | 34 (0.829) | 1743 (41.6%) | 3 |
| `MYL2` | 29 | 2 (0.069) | 5 | 0 (0.000) | 216 (5.2%) | 0 |
| `MYL3` | 18 | 0 (0.000) | 18 | 1 (0.056) | 211 (5.0%) | 1 |
| `TNNI3` | 30 | 6 (0.200) | 0 | 0 (—) | 253 (6.0%) | 0 |
| `TNNT2` | 10 | 7 (0.700) | 3 | 2 (0.667) | 94 (2.2%) | 0 |
| `TPM1` | 17 | 1 (0.059) | 37 | 4 (0.108) | 292 (7.0%) | 2 |
| **Total** | **478** | **180 (0.377)** | **155** | **59 (0.381)** | **4185 (100%)** | **12** |

**Gene distribution shift:** `TNNI3` (30 train variants) and `ACTC1` (1 train variant) do not appear in `validation.csv`, while `MYL3` has 0/18 positive examples in `train.csv` and 1/18 in `validation.csv`. This motivates transferable sequence/biochemical features, testing models without explicit gene categorical encoding, and Leave-One-Gene-Out (LOGO) verification.

## 4. Missing-Value Statistics Across All Columns

| Column | Train NA (%) | Validation NA (%) | VUS NA (%) | Smoke NA (%) |
|---|---:|---:|---:|---:|
| `variant_id` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `gene` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `ref` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `alt` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `sequence_101bp` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `protein_position` | 93 (19.5%) | 24 (15.5%) | 381 (9.1%) | 2 (16.7%) |
| `gnomad_af` | 83 (17.4%) | 27 (17.4%) | 2009 (48.0%) | 5 (41.7%) |
| `gnomAD_exomes_AF` | 91 (19.0%) | 33 (21.3%) | 2123 (50.7%) | 5 (41.7%) |
| `gnomAD_genomes_AF` | 204 (42.7%) | 70 (45.2%) | 3370 (80.5%) | 7 (58.3%) |
| `gnomAD_genomes_AF_grpmax` | 208 (43.5%) | 71 (45.8%) | 3394 (81.1%) | 7 (58.3%) |
| `label` | 0 (0.0%) | 0 (0.0%) | N/A (absent) | N/A (absent) |

**Higher AF missingness in VUS (and meaning of missing AF):** `gnomad_af` is missing (`NA`) in **48.0%** of `vus.csv` compared to **17.4%** in `train.csv` and **17.4%** in `validation.csv` (`gnomAD_genomes_AF` is missing in **80.5%** of VUS). Crucially, a **missing AF annotation (`NA`) is not equivalent to confirmed absence in gnomAD** (nor to an allele frequency of zero): it may reflect unannotated status, insufficient sequencing coverage, or non-observation in the queried gnomAD release.

## 5. Missingness vs. Label (`NA` vs `==0` vs `>0`) and Final-Model Imputation Strategy

| Column | Train `NA` n (P/LP) | Train `==0` n (P/LP) | Train `>0` n (P/LP) | Val `NA` n (P/LP) | Val `==0` n (P/LP) | Val `>0` n (P/LP) |
|---|---:|---:|---:|---:|---:|---:|
| `protein_position` | 93 (0.527) | 0 (—) | 385 (0.340) | 24 (0.417) | 0 (—) | 131 (0.374) |
| `gnomad_af` | 83 (0.843) | 18 (0.778) | 377 (0.255) | 27 (0.741) | 4 (0.750) | 124 (0.290) |
| `gnomAD_exomes_AF` | 91 (0.813) | 18 (0.778) | 369 (0.249) | 33 (0.697) | 4 (0.750) | 118 (0.280) |
| `gnomAD_genomes_AF` | 204 (0.657) | 1 (0.000) | 273 (0.168) | 70 (0.557) | 0 (—) | 85 (0.235) |
| `gnomAD_genomes_AF_grpmax` | 208 (0.654) | 0 (—) | 270 (0.163) | 71 (0.563) | 0 (—) | 84 (0.226) |

**Missing-value and imputation strategy (matching the final `Ens4` model in `train.py`):**
- **Missing AF is never silently replaced by zero.** Every AF column (and `protein_position`) gets explicit binary indicators (`*_is_missing`, `*_is_zero`) plus cross-source counts (`af_n_reported`, `af_all_missing`).
- **Logistic Regression (`logreg_t15`) & ExtraTrees (`extratrees_t11`) components (and the Baseline LogReg):** numeric/log10-AF features are imputed via `SimpleImputer(strategy='median')` followed by `StandardScaler()`, fit **strictly inside each training fold** (zero leakage). Pairing fold-specific median imputation with explicit missingness flags prevents `NA` from being conflated with `0` and is robust to heavy right-skewed AF distributions.
- **XGBoost (`xgboost_t14`) & LightGBM (`lightgbm_t16_nogene`) components:** receive the raw `NaN` numeric/log-AF features directly via native missing-value split routing alongside the explicit missingness indicators (no median imputation).
