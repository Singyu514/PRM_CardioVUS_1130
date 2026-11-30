# CardioVUS Challenge — Team Report (SarcoLinMax)

**Team:** SarcoLinMax — Sing-Yu Lin & Maxime Brière · **Date:** 30 Nov 2026 · **Course:** MPA-PRM

## 1. Intended Use and Limitations

This pipeline prioritizes germline single-nucleotide variants across an eight-gene hypertrophic cardiomyopathy (HCM) teaching panel (`MYH7`, `MYBPC3`, `TNNT2`, `TNNI3`, `TPM1`, `ACTC1`, `MYL2`, `MYL3`) to help cardiogenetics experts triage variants of uncertain significance (VUS) for earlier review.

**Non-clinical boundary:** This is an educational prioritization benchmark, **not** a clinical diagnostic device. Labels stem from an automated, non-adjudicated ClinVar HCM screen. Output scores are **relative review-priority rankings**—not calibrated clinical probabilities—and **never** reclassify VUS as pathogenic or benign. Clinical interpretation requires ACMG/AMP and ClinGen Cardiomyopathy VCEP curation incorporating phenotype, segregation, population, and functional evidence.

## 2. Input Data and Quality Checks

Our reproducible audit (`audit_data.py` → `reports/data_audit.md`) verified all unmodified files: `train.csv` (478 variants: 180 P/LP [37.7%], 298 B/LB), `validation.csv` (155: 59 P/LP [38.1%], 96 B/LB), `vus.csv` (4,185 unlabeled), and `smoke.csv` (12 validation samples).

- **Integrity & zero exclusions:** **0 records were excluded.** All programmatic checks passed with 0 violations: unique non-missing `variant_id`s, valid `A/C/G/T` REF/ALT with `ref != alt`, 101-bp `A/C/G/T` sequences (`0` `N`), 100% `sequence_101bp[50] == ref`, finite AFs in `[0, 1]`, and positive `protein_position`. Across all 62 possible 40-bp offsets, **0/155** validation variants share a 40-bp substring with `train.csv` (low local sequence overlap; physical genomic separation cannot be confirmed without coordinates).
- **Missingness & imputation:** Missing allele frequencies (`NA`) are **never equated to zero nor to confirmed gnomAD absence** (`NA` may reflect unannotated status, coverage gaps, or non-observation). In `train.csv`, missing `gnomad_af` is 84.3% P/LP (vs. 77.8% for `==0`, 25.5% for `>0`; no P/LP exceeds $5.54\times10^{-5}$). We encode explicit `*_is_missing` and `*_is_zero` flags plus $\log_{10}(\text{AF}+10^{-7})$. Matching final `Ens4`, Logistic Regression and ExtraTrees use fold-specific `SimpleImputer(strategy="median")` + `StandardScaler` (robust to skewed AFs, zero leakage) alongside missingness flags, whereas XGBoost and LightGBM route raw `NaN`s natively.
- **Distribution shifts:** (1) *Gene shift:* `TNNI3` (30 train) and `ACTC1` (1 train) are absent from `validation.csv`; `MYL3` has 0/18 train positives vs. 1/18 validation. (2) *VUS AF missingness:* `gnomad_af` is missing (`NA`) in **48.0%** of `vus.csv` vs. **17.4%** of train/val (`gnomAD_genomes_AF`: **80.5%** vs. ~43–45%), since unreported population frequency often keeps variants classified as VUS.

## 3. Features, Baseline, and Final Model

With VEP `consequence`/`impact` withheld, we engineered **89 offline biological features** (`features.py`) strictly from the provided schema without external lookups:

1. **GRCh38 coding-strand orientation:** Reverse-complementing the 7 minus-strand genes (`MYH7`, `MYBPC3`, `TNNT2`, `TNNI3`, `ACTC1`, `MYL2`, `MYL3`) and keeping `TPM1` (`+`) aligns splice and codon motifs across all 8 genes.
2. **Splice-site PWM disruption:** Human 5' donor (`MAG|GTRAGT`) and 3' acceptor (`Y_8NCAG|G`) log-odds PWMs scored on REF vs. ALT across windows covering index 50, capturing canonical `GT`/`AG`, intronic `+5G`, and exonic `-1G` disruptions (non-coding `MYBPC3` strong splice loss is 37/37 = 100% P/LP in `train.csv`).
3. **Probabilistic ORF & biochemistry:** For coding variants (`protein_position` present), the 3 reading frames are weighted by exon-bounded stop-free span and human coding periodicity (`GC3 >> GC2`), giving inferred synonymous/missense/nonsense probabilities (train inferred nonsense: 33/33 = 100% P/LP; `MYH7` synonymous: 0/27 = 0%), expected Grantham (1974) distance, BLOSUM62 score, charge/hydropathy shifts, and Pro/Gly disruption.
4. **gnomAD & protein context:** Multi-source AF missingness/zero flags, min/max $\log_{10}(\text{AF})$, `grpmax` excess, ClinGen HCM rarity threshold ($4\times10^{-5}$), normalized protein position, and the `MYH7` motor/converter hotspot (aa 181–937).

**Model comparison & final `Ens4`:** Comparing Baseline Logistic Regression (19 features) against engineered LogReg, RandomForest, ExtraTrees, HistGB, LightGBM, XGBoost, and MLP, our final **`Ens4`** averages four Optuna-tuned, strongly regularized complementary families with **fixed equal weights (0.25 each, no validation-tuned weights)**: LogReg L2 (T#15), ExtraTrees (T#11), shallow depth-2 XGBoost (T#14), and gene-agnostic LightGBM (T#16).

**Ablation study (`ablation_study.py` → `reports/ablation_results.csv`):**

| Configuration (`Ens4`) | #Feat | GrpCV $S$ | Val $S$ | nDCG@50 | AP | `MYBPC3` AP |
|---|---:|---:|---:|---:|---:|---:|
| Baseline features | 19 | 0.8961 | 0.8296 | 0.8288 | 0.8309 | 0.5793 |
| **Full Engineered** | **89** | **0.9921** | **0.9843** | **0.9855** | **0.9824** | **0.9686** |
| − Splice PWM/LoF | 63 | 0.9784 | 0.9717 | 0.9706 | 0.9735 | 0.9616 |
| − ORF/AA biochem | 68 | 0.9410 | 0.8861 | 0.8727 | 0.9061 | 0.7946 |
| − All gnomAD AF | 65 | 0.9701 | 0.9390 | 0.9271 | 0.9568 | 0.9689 |
| − `gene` one-hot | 88 | 0.9921 | 0.9825 | 0.9849 | 0.9790 | 0.9705 |

Removing ORF/biochemistry drops validation $S$ by **−0.0982** (`MYBPC3` AP **−0.1740**), removing gnomAD drops **−0.0453**, and removing Splice PWM drops **−0.0126** (`nDCG@50` **−0.0149**). Dropping `gene` one-hot costs only **−0.0018** ($S=0.9825$), proving biological generalization rather than gene-prior shortcuts.

## 4. Validation and Statistical Uncertainty

Metrics below are strictly unbiased (**fit on `train.csv` only**, evaluated on `validation.csv`; 2,000-resample bootstrap 95% CIs over resamples containing both classes):

| Model (`train.csv` only) | Val $S$ [95% CI] | nDCG@50 [95% CI] | AP [95% CI] | Rec@50 | AUC |
|---|---|---|---|---:|---:|
| Baseline LogReg (`C=1`) | 0.8976 [0.8103, 0.9525] | 0.8961 [0.7904, 0.9574] | 0.8997 [0.8343, 0.9501] | 0.7288 | 0.9288 |
| Optuna LogReg (T#15) | 0.9747 | 0.9718 | 0.9789 | 0.8136 | 0.9864 |
| Optuna ExtraTrees (T#11) | 0.9814 | 0.9844 | 0.9771 | 0.8305 | 0.9866 |
| Optuna XGBoost (T#14) | 0.9766 | 0.9723 | 0.9831 | 0.8136 | 0.9887 |
| Optuna LightGBM (T#16) | 0.9716 | 0.9702 | 0.9737 | 0.8136 | 0.9852 |
| **Final `Ens4`** | **0.9843 [0.9449, 0.9987]** | **0.9855 [0.9296, 1.0000]** | **0.9824 [0.9602, 0.9968]** | **0.8305** | **0.9887** |

`Ens4` places **49/50** true P/LP variants in the Top 50 (Precision@50 = 98.0%). Per-gene AP rose from Baseline to `Ens4` on `MYBPC3` (**0.6213 → 0.9686**, AUC 0.980) and `TPM1` (**0.4056 → 0.8875**, AUC 0.985), reaching **1.0000** on `MYH7`, `MYL3` (0 train positives), and `TNNT2`. Under Leave-One-Gene-Out CV on `train.csv`, `Ens4` achieved $S=0.9767$.

**Final refit:** After freezing features, hyperparameters, and equal weights, a 12-fold `StratifiedGroupKFold` learning curve (~158/fold) showed +33% training data improved `Ens4` by **+0.0028 $S$** (+0.0034 nDCG@50, winning 9/12 folds; 4-fold `train+val` CV $S=0.9940\pm0.0066$). We therefore exported `models/model.joblib` refit on all 633 labeled train+val variants (`--no-refit-train-val` reproduces the 478-row fit).

## 5. Hyperparameter Search

Bayesian HPO (`hpo_search.py` → `hpo/trials.csv`) used **Optuna TPESampler** (`seed=42`, 16 startup trials, **48 completed trials**, 0 failures, 100 s CPU) over categorical `model_family` (4 families), categorical `include_gene_cat`, and 3–8 integer/categorical/log-uniform parameters per family. To avoid validation overfitting and nDCG@50 saturation, Optuna maximized mean $S$ across **Repeated 3-fold `StratifiedGroupKFold`** on `train.csv` only (6 folds of ~159 variants, matching test batch size, grouped by 25-bp sequence overlap). `validation.csv` was logged solely for post-HPO selection, favoring strongly regularized shallow models over deeper trees.

## 6. Top Ten VUS for Expert Review (Not Reclassification)

`rank_vus.py` ranked all 4,185 VUS (`vus_ranked.csv`, range `0.0030–0.9967`, median `0.9336`). All Top 10 share missing gnomAD AF annotation (`NA`), inferred missense effect (`p_mis=0.99–1.00`), and location inside the `MYH7` motor/converter hotspot (aa 181–937). Explanations below are **strictly feature-based computational rationales, not clinical/experimental evidence**:

| Rank | `variant_id` | Gene | Sub | Pos | Score | Specific Feature Drivers (Non-Clinical) |
|---:|---|---|---|---:|---:|---|
| 1 | `CVS0000429` | `MYH7` | C>T | 823 | 0.9967 | Grantham 123, BLOSUM62 −2.0, Gly loss |
| 2 | `CVS0000979` | `MYH7` | C>T | 759 | 0.9964 | Grantham 94, BLOSUM62 −1.0, Gly loss |
| 3 | `CVS0002770` | `MYH7` | C>T | 414 | 0.9964 | Grantham 125, BLOSUM62 −2.0, Gly loss |
| 4 | `CVS0003626` | `MYH7` | G>T | 519 | 0.9957 | Grantham 124, BLOSUM62 −2.0 |
| 5 | `CVS0000005` | `MYH7` | T>G | 928 | 0.9957 | Grantham 126, BLOSUM62 −2.0 |
| 6 | `CVS0004930` | `MYH7` | T>A | 886 | 0.9957 | Grantham 152, BLOSUM62 −3.0 |
| 7 | `CVS0000898` | `MYH7` | C>T | 875 | 0.9956 | Grantham 57, BLOSUM62 +1.0 |
| 8 | `CVS0004595` | `MYH7` | C>A | 759 | 0.9956 | Grantham 157, BLOSUM62 −3.0, Gly loss (same aa as #2) |
| 9 | `CVS0001460` | `MYH7` | T>A | 325 | 0.9955 | Grantham 144, BLOSUM62 −2.7 |
| 10 | `CVS0004236` | `MYH7` | G>T | 393 | 0.9954 | Grantham 125, BLOSUM62 −2.0 |

## 7. Reproducibility, Failure Modes, Contributions & AI Disclosure

- **Reproducibility:** Locked dependencies (`pyproject.toml`, `uv.lock`), `seed=42`, offline `predict.py` (580 KB artifact), verified on `smoke.csv`, unseen genes, all-`NaN` inputs, determinism, and `check_handin.py`.
- **Failure modes & bias:** (1) *VUS score shift & gene dominance:* Because VUS are enriched in AF-missing coding `MYH7` variants (41.6% of VUS; 48.0% `gnomad_af` `NA`) and `MYH7` has 71.9% train+val positivity, VUS median score is `0.9336` and **99/100 Top-100 VUS are `MYH7`** (top `MYBPC3` VUS = `0.9915`); labs should inspect **per-gene shortlists** alongside the global queue. (2) *Minor-gene scarcity* (`ACTC1`, `TNNT2`, `MYL2`, `MYL3`, `TNNI3`) limits per-gene certainty. (3) *Provisional ClinVar noise* and *sequence-independent evidence* (segregation, phenotype, assays) are unobserved. (4) *Deep intronic splice/branch-point variants* (>12 bp from canonical sites) may evade local PWM heuristics.
- **Contributions:** **Sing-Yu Lin** initialized the repository/template/data setup, independently audited Parts A & B, initiated the reproducible audit, splice ablation, and VUS missingness/gene-shift checks, and verified deliverables. **Maxime Brière** implemented the data audit, biological feature engineering, Optuna HPO, ablation/learning-curve studies, `train.py`/`predict.py`/`rank_vus.py`, and report drafting. Both students can explain the full pipeline.
- **AI-tool disclosure:** Antigravity (Google DeepMind coding agent) assisted interactively with code scaffolding, biological feature implementation, running HPO/ablation experiments, and report drafting. Both students defined objectives, audited all code/assumptions, verified outputs independently, and remain fully responsible.
