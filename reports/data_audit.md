# CardioVUS Challenge — Reproducible Data Audit (Part A)

Generated reproducibly by `audit_data.py` without modifying any original `data/*.csv` files.

## 1. Dataset Dimensions & Sequence/Allele Integrity

| Split | Rows | Unique IDs | Valid 101bp ACGT | `seq[50] == ref` | `ref != alt` | Excluded Rows |
|---|---:|---:|---:|---:|---:|---:|
| `train.csv` | 478 | 478 | 478/478 | 478/478 | 478/478 | 0 |
| `validation.csv` | 155 | 155 | 155/155 | 155/155 | 155/155 | 0 |
| `vus.csv` | 4185 | 4185 | 4185/4185 | 4185/4185 | 4185/4185 | 0 |
| `smoke.csv` | 12 | 12 | 12/12 | 12/12 | 12/12 | 0 |

**Record exclusion statement:** **Zero records were excluded** from any dataset (`train.csv`, `validation.csv`, `vus.csv`, `smoke.csv`). Every record passes all ID uniqueness, sequence length (101 bp), valid nucleotide (`A/C/G/T`, zero `N`), center-base (`sequence_101bp[50] == ref`), and allele consistency (`ref != alt`) checks.

## 2. Cross-Split Overlap & Spatial Similarity Check

| Pair | Shared `variant_id` | Exact `(gene,ref,alt,seq)` Overlap | Shared 101bp Sequence | Shared 40bp Genomic Window |
|---|---:|---:|---:|---:|
| `train` vs `validation` | 0 | 0 | 0 | 0 |
| `train` vs `vus` | 0 | 0 | 33 | 902 |
| `validation` vs `vus` | 0 | 0 | 14 | 308 |
| `validation` vs `smoke` | 12 | 12 | 12 | 12 |

Notice that `train` and `validation` share **zero 40-bp windows**, indicating spatially separated genomic blocks (which motivates using sequence-cluster `StratifiedGroupKFold` during CV). As documented, `smoke.csv` is a 12-variant unlabeled format-check subset sampled from `validation.csv`.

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

**Gene distribution shift:** `TNNI3` (30 train variants) and `ACTC1` (1 train variant) do not appear in `validation.csv`, while `MYL3` has 0/18 positive examples in `train.csv` and 1/18 in `validation.csv`. This highlights the risk of memorizing gene-level priors and motivates gene-agnostic sequence/biochemical features plus Leave-One-Gene-Out (LOGO) verification.

## 4. Missing-Value Statistics Across Splits

| Column | Train NA (%) | Validation NA (%) | VUS NA (%) | Smoke NA (%) |
|---|---:|---:|---:|---:|
| `protein_position` | 93 (19.5%) | 24 (15.5%) | 381 (9.1%) | 2 (16.7%) |
| `gnomad_af` | 83 (17.4%) | 27 (17.4%) | 2009 (48.0%) | 5 (41.7%) |
| `gnomAD_exomes_AF` | 91 (19.0%) | 33 (21.3%) | 2123 (50.7%) | 5 (41.7%) |
| `gnomAD_genomes_AF` | 204 (42.7%) | 70 (45.2%) | 3370 (80.5%) | 7 (58.3%) |
| `gnomAD_genomes_AF_grpmax` | 208 (43.5%) | 71 (45.8%) | 3394 (81.1%) | 7 (58.3%) |

**Higher AF missingness in VUS:** `gnomad_af` is missing in **48.0%** of `vus.csv` compared to **17.4%** in `train.csv` and `validation.csv` (and `gnomAD_genomes_AF` is missing in **80.5%** of VUS vs ~43–45% in train/val). Because absence from gnomAD is a common reason variants remain unclassified (VUS), a high score driven by AF absence does **not** establish pathogenicity.

## 5. Missingness vs. Label (`NA` vs `==0` vs `>0`) and Imputation Strategy

| Column | Train `NA` n (P/LP) | Train `==0` n (P/LP) | Train `>0` n (P/LP) | Val `NA` n (P/LP) | Val `==0` n (P/LP) | Val `>0` n (P/LP) |
|---|---:|---:|---:|---:|---:|---:|
| `protein_position` | 93 (0.527) | 0 (—) | 385 (0.340) | 24 (0.417) | 0 (—) | 131 (0.374) |
| `gnomad_af` | 83 (0.843) | 18 (0.778) | 377 (0.255) | 27 (0.741) | 4 (0.750) | 124 (0.290) |
| `gnomAD_exomes_AF` | 91 (0.813) | 18 (0.778) | 369 (0.249) | 33 (0.697) | 4 (0.750) | 118 (0.280) |
| `gnomAD_genomes_AF` | 204 (0.657) | 1 (0.000) | 273 (0.168) | 70 (0.557) | 0 (—) | 85 (0.235) |
| `gnomAD_genomes_AF_grpmax` | 208 (0.654) | 0 (—) | 270 (0.163) | 71 (0.563) | 0 (—) | 84 (0.226) |

**Missing-value and median imputation strategy:**
- **Missing AF is never silently replaced by zero.** For every AF column (and `protein_position`), we explicitly create binary missingness indicators (`*_is_missing`) and exact-zero indicators (`*_is_zero`), plus cross-source count `af_n_reported` and `af_all_missing`.
- **Linear & ExtraTrees models** require finite numeric inputs: numeric/log10-AF features are imputed using `SimpleImputer(strategy='median')` fit **strictly inside each training fold** (zero leakage from validation/test). Because the missingness indicator is supplied alongside the imputed value, the linear/tree model separates the effect of being missing from the continuous slope over observed non-missing values, and median imputation is robust to the heavy right skew of population allele frequencies.
- **Gradient-boosted tree models (XGBoost, LightGBM)** receive the raw `NaN` numeric/log-AF features directly via native missing-value split routing alongside the explicit missingness flags.
