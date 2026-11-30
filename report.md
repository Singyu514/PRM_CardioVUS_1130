# CardioVUS Challenge — Team Report (SarcoLinMax)

**Team:** SarcoLinMax — Sing-Yu Lin & Maxime Brière · **Date:** 30 Nov 2026 · **Course:** MPA-PRM

## 1. Intended Use and Limitations

This pipeline prioritizes germline single-nucleotide variants across an eight-gene hypertrophic cardiomyopathy (HCM) teaching panel (`MYH7`, `MYBPC3`, `TNNT2`, `TNNI3`, `TPM1`, `ACTC1`, `MYL2`, `MYL3`) to help cardiogenetics experts triage variants of uncertain significance (VUS) for earlier review.

**Non-clinical boundary:** This is an educational prioritization benchmark, **not** a clinical diagnostic device. Labels stem from an automated, non-adjudicated ClinVar HCM screen. Output scores are **relative review-priority rankings**—not calibrated probabilities—and **never** reclassify VUS as pathogenic or benign. Clinical interpretation requires ACMG/AMP and ClinGen Cardiomyopathy VCEP curation incorporating phenotype, segregation, population, and functional evidence.

## 2. Input Data and Quality Checks

Our reproducible audit (`audit_data.py` → `reports/data_audit.md`) verified all unmodified files: `train.csv` (478: 180 P/LP [37.7%], 298 B/LB), `validation.csv` (155: 59 P/LP [38.1%], 96 B/LB), `vus.csv` (4,185 unlabeled), and `smoke.csv` (12 validation samples).

- **Integrity & zero exclusions:** **0 records were excluded.** All programmatic checks passed (0 violations): unique non-missing `variant_id`s, valid `A/C/G/T` REF/ALT with `ref != alt`, 101-bp `A/C/G/T` sequences (`0` `N`), 100% `sequence_101bp[50] == ref`, finite AFs in `[0, 1]`, and positive `protein_position`. Across all 62 possible 40-bp offsets, **0/155** validation variants share a 40-bp substring with `train.csv` (low local overlap; physical separation cannot be confirmed without coordinates).
- **Missingness & imputation:** Missing AF annotations (`NA`) are **never equated to zero nor to confirmed population absence** (`NA` may reflect unannotated status, coverage gaps, or non-observation). Missing `protein_position` is treated as unreported (`NA`), not confirmed non-coding status. In `train.csv`, missing `gnomad_af` is 84.3% P/LP (vs. 77.8% `==0`, 25.5% `>0`; max P/LP AF $5.54\times10^{-5}$). We encode explicit `*_is_missing` and `*_is_zero` flags plus $\log_{10}(\text{AF}+10^{-7})$. Matching `Ens4`, Logistic Regression and ExtraTrees use fold-specific `SimpleImputer(strategy="median")` + `StandardScaler` with missingness flags; XGBoost and LightGBM route raw `NaN`s natively.
- **Distribution shifts:** `TNNI3` (30 train) and `ACTC1` (1 train) are absent from `validation.csv`; `MYL3` has 0/18 train positives vs. 1/18 validation. Missing `gnomad_af` (`NA`) is **48.0%** in `vus.csv` vs. **17.4%** in train/val (`gnomAD_genomes_AF`: **80.5%** vs. ~43–45%).

## 3. Features, Baseline, and Final Model

With VEP `consequence`/`impact` withheld, we engineered **89 offline heuristic biological features** (`features.py`) from the schema plus fixed textbook priors (GRCh38 MANE gene strands [minus: 7 genes; plus: `TPM1`], canonical MANE protein lengths, consensus splice PWMs, `MYBPC3` haploinsufficiency, `MYH7` aa 181–937, ClinGen HCM thresholds `$10^{-5}, 4\times10^{-5}, 10^{-4}$`—permitted fixed offline constants, zero downloads/lookups):

1. **Coding-strand orientation & heuristic splice PWM:** Aligning each gene's strand unifies human 5' donor (`MAG|GTRAGT`) and 3' acceptor (`Y_8NCAG|G`) log-odds PWM scores (REF vs. ALT around index 50), flagging canonical `GT`/`AG`, `+5G`, and exonic `-1G` disruptions (heuristic signals, not confirmed splice annotations).
2. **Heuristic local ORF & biochemistry:** When `protein_position` is reported, 3 reading frames are weighted by exon-bounded stop-free span and human coding periodicity (`GC3 >> GC2`) to derive heuristic synonymous/missense/nonsense probabilities, standard amino-acid measures (Grantham 1974, BLOSUM62, Kyte-Doolittle, Pro/Gly shifts), and **manually assigned heuristic penalties** for inferred stop-gain (`200`, `−5`) and stop-loss (`150`, `−4`).
3. **gnomAD & protein context:** Separate `*_is_missing`/`*_is_zero` flags, min/max $\log_{10}(\text{AF})$, `grpmax` excess, normalized protein position, and composite `af_absent_or_ultra_rare` (missing `NA` *or* observed AF $\le 5\times10^{-6}$, distinct from `*_is_missing`).

**Model selection & final `Ens4`:** Comparing Baseline LogReg (19 features) against engineered LogReg, RF, ExtraTrees, HistGB, LightGBM, XGBoost, and MLP, **`Ens4`** averages four Optuna-tuned families with **fixed equal weights (0.25 each)**: LogReg L2 (T#15), ExtraTrees (T#11), depth-2 XGBoost (T#14), and LightGBM **without explicit `gene` categorical encoding** (T#16). These regularized trials were chosen over highest-train-CV trials (T#8 `C=2.38`, T#34 `leaf=1`, T#4 `depth=6`, T#18 `leaves=20`) via validation and LOGO cross-gene checks (**potential selection optimism disclosed**).

**Ablation (77-offset CV, `ablation_study.py` → `reports/ablation_results.csv`):**

| Configuration (`Ens4`) | #Feat | 77-off CV $S$ | Val $S$ | nDCG@50 | AP | `MYBPC3` AP |
|---|---:|---:|---:|---:|---:|---:|
| Baseline features | 19 | 0.8773 | 0.8296 | 0.8288 | 0.8309 | 0.5793 |
| **Full Engineered** | **89** | **0.9926** | **0.9843** | **0.9855** | **0.9824** | **0.9686** |
| − Splice PWM/LoF* | 63 | 0.9715 | 0.9717 | 0.9706 | 0.9735 | 0.9616 |
| − ORF/AA biochem* | 68 | 0.9178 | 0.8861 | 0.8727 | 0.9061 | 0.7946 |
| − All gnomAD AF | 65 | 0.9711 | 0.9390 | 0.9271 | 0.9568 | 0.9689 |
| − Explicit `protein_position`† | 84 | 0.9919 | 0.9825 | 0.9850 | 0.9786 | 0.9705 |
| − Explicit `gene` one-hot‡ | 88 | 0.9926 | 0.9825 | 0.9849 | 0.9790 | 0.9705 |

*\*Composite LoF features overlap across Splice/ORF. †`protein_position` presence remains indirectly retained via ORF zero-masking. ‡Gene-dependent priors remain active.* Removing ORF/biochem drops validation $S$ by −0.0982 (`MYBPC3` AP −0.1740), gnomAD by −0.0453, and Splice PWM by −0.0126 (77-offset CV −0.0211). Cross-platform reproduction (macOS vs. Windows) matched full-model validation $S=0.9843$ (max ablation diff `0.0091`).

## 4. Validation and Statistical Uncertainty

Metrics below use **train-only fitting (`train.csv`) with validation-based model selection** (acknowledging potential selection optimism; 2,000-resample bootstrap 95% CIs over resamples with both classes):

| Model (fit on `train.csv`) | Val $S$ [95% CI] | nDCG@50 [95% CI] | AP [95% CI] | Rec@50 | AUC |
|---|---|---|---|---:|---:|
| Baseline LogReg (`C=1`) | 0.8976 [0.8103, 0.9525] | 0.8961 [0.7904, 0.9574] | 0.8997 [0.8343, 0.9501] | 0.7288 | 0.9288 |
| Optuna LogReg (T#15) | 0.9747 | 0.9718 | 0.9789 | 0.8136 | 0.9864 |
| Optuna ExtraTrees (T#11) | 0.9814 | 0.9844 | 0.9771 | 0.8305 | 0.9866 |
| Optuna XGBoost (T#14) | 0.9766 | 0.9723 | 0.9831 | 0.8136 | 0.9887 |
| Optuna LightGBM (T#16) | 0.9716 | 0.9702 | 0.9737 | 0.8136 | 0.9852 |
| **Final `Ens4`** | **0.9843 [0.9449, 0.9987]** | **0.9855 [0.9296, 1.0000]** | **0.9824 [0.9602, 0.9968]** | **0.8305** | **0.9887** |

`Ens4` ranks **49/50** P/LP in Top 50 (Precision@50 = 98.0%). Per-gene AP rose on `MYBPC3` (0.6213→0.9686) and `TPM1` (0.4056→0.8875), reaching 1.0000 on `MYH7`, `MYL3`, and `TNNT2`. **Concrete validation failure cases:** (1) the sole Top-50 false positive is `TPM1` `CVS0003772` (B/LB, rank 39–40, `gnomad_af` $3\times10^{-6}$, aa 282), an ultra-rare coding variant whose sequence/rarity mimic pathogenic missense; (2) the three lowest-ranked P/LP variants are `MYBPC3` variants with missing `protein_position` (`CVS0004780`, `CVS0004838`, `CVS0002676` at ranks 69–73, `AF` $9\times10^{-6}$–$5.5\times10^{-5}$), lacking strong canonical splice PWM disruption—illustrating blind spots for non-canonical/deep intronic or sequence-independent pathogenicity.

Reproducible robustness checks (`validate_robustness.py` → `reports/robustness_checks.json`) using exhaustive 77-offset 25-bp clustering (61 train; 84 train+val clusters) confirmed `Ens4` achieved **train 9-fold CV $S=0.9939\pm0.0052$** (macOS: `0.99386±0.00523`), **train LOGO CV $S=0.9767$** (`LR` `0.9885`), and a **12-fold learning-curve gain of +0.0023 $S$** (`0.9879→0.9902`, 9/12 folds won)—supporting exporting locked `Ens4` refit on all 633 train+val variants (`--no-refit-train-val` reproduces 478-row training).

## 5. Hyperparameter Search

Bayesian HPO (`hpo_search.py` → `hpo/trials.csv`) ran **Optuna TPESampler** (`seed=42`, 16 startup trials, **48 completed trials**, 0 failures, 100 s CPU) over categorical `model_family` (4 families), `include_gene_cat`, and 3–8 integer/categorical/log-uniform parameters per family, maximizing mean $S$ across **2 repeats × 3 folds = 6 folds** `StratifiedGroupKFold` on `train.csv` only (~159/fold). Original HPO used stride-5 grouping; post-review verification replaced grouping with exhaustive 77-offset clustering (61 clusters), confirming `Ens4` CV `0.9939±0.0052`.

## 6. Top Ten VUS for Expert Review (Not Reclassification)

`rank_vus.py` ranked all 4,185 VUS (`vus_ranked.csv`, range `0.0030–0.9967`, median `0.9336`). All Top 10 have **missing AF annotations across all four AF fields (`NA`, which does not establish population absence)**, heuristic inferred missense effects (`p_mis=0.99–1.00`), and `MYH7` motor/converter coordinates (aa 181–937). Values below are **heuristic computational estimates and plausible feature-based explanations** (no individual feature attribution was computed; **not** confirmed molecular consequences or clinical evidence):

| Rank | `variant_id` | Gene | Sub | Pos | Score | Plausible Feature-Based Explanations (Heuristic, Non-Clinical) |
|---:|---|---|---|---:|---:|---|
| 1 | `CVS0000429` | `MYH7` | C>T | 823 | 0.9967 | Est. Grantham 123, BLOSUM62 −2.0, heuristic Gly loss |
| 2 | `CVS0000979` | `MYH7` | C>T | 759 | 0.9964 | Est. Grantham 94, BLOSUM62 −1.0, heuristic Gly loss |
| 3 | `CVS0002770` | `MYH7` | C>T | 414 | 0.9964 | Est. Grantham 125, BLOSUM62 −2.0, heuristic Gly loss |
| 4 | `CVS0003626` | `MYH7` | G>T | 519 | 0.9957 | Est. Grantham 124, BLOSUM62 −2.0 |
| 5 | `CVS0000005` | `MYH7` | T>G | 928 | 0.9957 | Est. Grantham 126, BLOSUM62 −2.0 |
| 6 | `CVS0004930` | `MYH7` | T>A | 886 | 0.9957 | Est. Grantham 152, BLOSUM62 −3.0 |
| 7 | `CVS0000898` | `MYH7` | C>T | 875 | 0.9956 | Est. Grantham 57, BLOSUM62 +1.0 |
| 8 | `CVS0004595` | `MYH7` | C>A | 759 | 0.9956 | Est. Grantham 157, BLOSUM62 −3.0, heuristic Gly loss |
| 9 | `CVS0001460` | `MYH7` | T>A | 325 | 0.9955 | Est. Grantham 144, BLOSUM62 −2.7 |
| 10 | `CVS0004236` | `MYH7` | G>T | 393 | 0.9954 | Est. Grantham 125, BLOSUM62 −2.0 |

## 7. Reproducibility, Failure Modes, Contributions & AI Disclosure

- **Reproducibility:** Locked environment (`uv sync --locked`, macOS `brew install libomp`), `seed=42`, offline `predict.py` (580 KB), verified across smoke/validation/VUS/2×-training/compatibility tests, independent VUS reproduction (4,185/4,185 exact ranks, max diff $10^{-8}$, Spearman/Kendall = 1.0), and `check_handin.py`.
- **Failure modes & bias:** (1) *`MYH7` ranking concentration:* `MYH7` is 41.6% of VUS but **91.4% of Top 500, 99% of Top 100, and 100% of Top 50**; `ACTC1` reaches rank 97 (1 train, 0 val), while `TPM1` first appears at rank 1,715—labs must review **per-gene shortlists** too. (2) *Missing-AF enrichment:* Missing `gnomad_af` (`NA`) is 48.0% of VUS but **95% of Top 100**; median VUS scores are **0.9683** (`NA`), **0.9022** (observed `0`), and **0.8704** (observed `>0`), which does **not** establish causal contributions or VUS predictive accuracy. (3) *ClinVar noise*, minor-gene scarcity, and unobserved clinical/functional evidence (`CVS0003772`, ranks 69–73 `MYBPC3` P/LP).
- **Contributions:** **Sing-Yu Lin** initialized repo/template/data, independently audited Parts A–E on macOS (62-offset audit, 77-offset CV, cross-platform ablation, failure-case/VUS-bias analysis, exact VUS reproduction), and verified deliverables. **Maxime Brière** implemented audit, heuristic features, Optuna HPO, ablation/robustness scripts, `train.py`/`predict.py`/`rank_vus.py`, and report drafting. Both students can explain the full pipeline.
- **AI-tool disclosure:** Antigravity (Google DeepMind coding agent) assisted interactively with code scaffolding, feature implementation, HPO/ablation/robustness scripts, and drafting. Both students defined objectives, audited all code/assumptions, verified outputs independently, and assume full responsibility.
