# Team submission — CardioVUS Challenge

Team name: SarcoLinMax  
Student 1: Sing-Yu Lin  
Student 2: Maxime Brière

## Get the datasets
Download **Link for data** (data-only ZIP) in course Moodle. Extract the `data/` folder **here**, next to `train.py` and `predict.py`. Confirm that `data/train.csv`, `data/validation.csv`, `data/vus.csv`, and `data/smoke.csv` exist. Reference DNA sequences and gnomAD frequencies are already included; do not download external FASTA/ClinVar/VEP/gnomAD data. Read `data/DATA_DICTIONARY.md`.

## Setup
Document the exact local Python environment and installation commands. Dependencies are declared in `pyproject.toml`. Once installed, **prediction must run offline** with no API calls or credentials.

## Train
Document a reproducible training command using `data/train.csv`, with `data/validation.csv` reserved for model selection. Save the trained model and preprocessing pipeline together under `models/`. The provided `train.py` is intentionally unfinished.

## Predict — required interface
Implement `predict.py` with this exact command-line interface:
```bash
python predict.py --input data/smoke.csv --model models/model.joblib --output smoke_predictions.csv
```
For any input CSV conforming to the feature schema, output exactly `variant_id,score` with **one finite numeric score per input ID**. Higher means higher review priority. The supplied `predict.py` is an unfinished starter.

## Validation and hyperparameter search
Compare two approaches, report AP and nDCG@50, and log at least 8 trials covering at least 3 hyperparameters in `hpo/trials.csv`. Use training and validation only: the hidden test is not available.

## Rank VUS
Generate `vus_ranked.csv` containing all 4,185 `variant_id` values from `data/vus.csv`, along with `score` and ascending `rank` (highest score is rank 1). These are **not clinical classifications**.

## Report and hand-in
Complete `report.md` (approximately 1,500 words maximum), `PLAN.md`, `hpo/trials.csv`, final model, training code and this README. Run `python check_handin.py`, check a real smoke prediction, then **commit and push to your team's private GitHub repository before 17:00**.

The hidden leaderboard is S = 0.60 × nDCG@50 + 0.40 × AP, measured on instructor-held provisional labels. Do not query external databases for allele-specific classifications. Disclose AI tools and make no clinical claims.

Full public assignment: https://github.com/valentynaprovaznik/CardioVUS-Challenge
