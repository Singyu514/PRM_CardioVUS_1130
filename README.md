# Team Submission — CardioVUS Challenge

- **Team name:** SarcoLinMax
- **Student 1:** Sing-Yu Lin
- **Student 2:** Maxime Brière

> **Disclaimer:** Educational machine-learning prioritization benchmark on provisional HCM ClinVar reference labels — **not** a clinically validated diagnostic tool. Priority scores rank variants for expert review and never reclassify VUS as pathogenic or benign.

---

## 1. Repository Layout

```text
.
├── data/                         # Unmodified Moodle dataset (train, validation, vus, smoke)
├── hpo/trials.csv                # All 48 Optuna TPE hyperparameter search trials
├── models/model.joblib           # Final trained offline ensemble artifact (SarcoLinMax Ens4)
├── reports/
│   ├── data_audit.md             # Reproducible Part A data audit & missingness report
│   ├── ablation_results.csv      # Part C quantitative feature-group ablation (77-offset CV)
│   ├── robustness_checks.json    # Reproducible 77-offset CV, LOGO CV & 12-fold learning curve
│   └── validation_metrics.json   # Validation metrics, bootstrap 95% CIs, per-gene diagnostics
├── features.py                   # Offline feature extractor (baseline & heuristic biological modes)
├── metrics.py                    # Official S = 0.60*nDCG@50 + 0.40*AP, bootstrap CIs, per-gene diagnostics
├── audit_data.py                 # Reproducible Part A data audit script
├── hpo_search.py                 # Reproducible Optuna Bayesian HPO script (48 trials, 2x3-fold CV)
├── ablation_study.py             # Reproducible Part C feature-group ablation script
├── validate_robustness.py        # Reproducible 77-offset CV, LOGO CV & learning-curve script
├── train.py                      # Reproducible training, validation & model export script
├── predict.py                    # Required offline deterministic prediction CLI
├── rank_vus.py                   # Generates vus_ranked.csv using predict.py's scoring function
├── vus_ranked.csv                # All 4,185 VUS ranked highest priority first
├── report.md                     # Scientific report (<= 1,500 words)
├── PLAN.md                       # Chronological work log, decisions, independent tests, division of work
├── check_handin.py               # Hand-in verification script
├── pyproject.toml                # Version-constrained dependencies
└── uv.lock                       # Locked dependency resolution
```

---

## 2. Setup (Clean Environment, Offline Inference)

Requires Python `>=3.10` and [`uv`](https://docs.astral.sh/uv/) (or standard `pip`).

- **macOS prerequisite (for LightGBM OpenMP runtime):**
  ```bash
  brew install libomp
  ```
- **Install locked Python environment:**
  ```bash
  # Recommended: exact locked environment via uv
  uv sync --locked

  # Alternative via pip (inside a virtual environment)
  pip install -e .
  ```

Once dependencies are installed, **all audit, training, ablation, and prediction commands run 100% offline** with zero external downloads, zero API calls, and zero credentials.

---

## 3. Data Audit (Part A)

```bash
uv run python audit_data.py --data-dir data --output reports/data_audit.md
```

---

## 4. Hyperparameter Search, Ablation & Robustness Checks (Part C)

Run the 48-trial Optuna TPE search (**2 repeats × 3 folds = 6 folds** `StratifiedGroupKFold` on `data/train.csv` only, `seed=42`; note `hpo/trials.csv` preserves the original 48-trial HPO log run with stride-5 grouping, while `hpo_search.py`, `ablation_study.py`, `train.py`, and `validate_robustness.py` now use exhaustive 77-offset 25-bp sequence clustering):

```bash
uv run python hpo_search.py --train data/train.csv --val data/validation.csv --trials-out hpo/trials.csv --n-trials 48 --seed 42
```

Run the quantitative feature-group ablation study and independent LOGO / learning-curve verification:

```bash
uv run python ablation_study.py --train data/train.csv --val data/validation.csv --output reports/ablation_results.csv
uv run python validate_robustness.py --train data/train.csv --val data/validation.csv --output reports/robustness_checks.json
```

---

## 5. Train & Baseline Reference Configuration

### Baseline Reference (Preserved in `train.py` & `reports/validation_metrics.json`)
- **Model:** Regularized Logistic Regression (`LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=42)`).
- **Feature extraction mode:** `CardioVUSFeatureExtractor(mode="baseline")` (19 features: `gene`, `ref`, `alt`, `protein_position` + missingness indicator, all 4 gnomAD AF columns with explicit `*_is_missing`, `*_is_zero`, and `log10(af + 1e-7)`, overall `seq_gc_content`, and `is_transition`).
- **Preprocessing pipeline:** `OneHotEncoder(handle_unknown="ignore")` for categoricals; fold-specific `SimpleImputer(strategy="median")` + `StandardScaler()` for numeric features (fit strictly on training data).
- **Held-out validation reference (`train.csv` → `validation.csv`):** `S = 0.8976` (95% CI `[0.8103, 0.9525]`), `nDCG@50 = 0.8961`, `AP = 0.8997` (95% CI `[0.8343, 0.9501]`).

### Final Model Training (`models/model.joblib`)
Trains and evaluates both the preserved Baseline Logistic Regression and the final locked 4-family ensemble (`Ens4`, `CardioVUSFeatureExtractor(mode="engineered")`: equal-weight average of Optuna-tuned Logistic Regression L2 [T#15], ExtraTrees [T#11], shallow depth-2 XGBoost [T#14], and LightGBM without explicit `gene` one-hot encoding [T#16]) strictly on `data/train.csv` → `data/validation.csv`, then refits the locked architecture on `data/train.csv + data/validation.csv` (633 variants, supported by `validate_robustness.py` learning-curve checks) and saves `models/model.joblib`:

```bash
uv run python train.py --output models/model.joblib --metrics-out reports/validation_metrics.json
```

*(Pass `--no-refit-train-val` to export the `train.csv`-only artifact directly.)*

---

## 6. Predict — Required Interface (Offline & Deterministic)

```bash
python predict.py --input data/smoke.csv --model models/model.joblib --output smoke_predictions.csv
```

*(Or with uv: `uv run python predict.py --input <variants.csv> --model models/model.joblib --output <predictions.csv>`.)*

Outputs `variant_id,score` with exactly one finite numeric priority score per input variant in input order (higher = higher expert-review priority).

---

## 7. Rank All VUS & Hand-in Check

```bash
uv run python rank_vus.py --input data/vus.csv --model models/model.joblib --output vus_ranked.csv
uv run python check_handin.py
```

Full public assignment: https://github.com/valentynaprovaznik/CardioVUS-Challenge
