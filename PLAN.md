# Work log & Project Plan — CardioVUS Challenge

| Time | Decision / experiment | What we checked | Result | Student(s) |
|---|---|---|---|---|
| 13:25 | Initial repo setup with `student_template`, Moodle `data/`, `.gitignore`, `uv.lock` | Verified all 4 CSVs (`train`=478, `validation`=155, `vus`=4,185, `smoke`=12) match Moodle archive | All files intact; zero edits to `data/` | Both |
| 13:30 | Step A: Data audit & biological inspection | Checked IDs, 101bp length, `seq[50]==ref`, cross-split overlap, missingness vs label, gene shift, splice motifs | 0 duplicates; 0 shared 40bp windows train/val; `gnomad_af=NA` has 84.3% P/LP in train (not 0!); `protein_position=NA` + canonical splice dinucleotide (`GT/AG/AC/CT`) has 73.3% P/LP vs 15.2% otherwise; `TNNI3`/`ACTC1` absent from validation | Both |
| 13:35 | Step B: Environment & validation pipeline | Added `lightgbm`, `xgboost`, `scipy` via `uv`; implemented `metrics.py` (`S = 0.60*nDCG@50 + 0.40*AP`, bootstrap 95% CI, per-gene diagnostics), `features.py`, `train.py`, `predict.py` | Clean offline `.venv`; zero-leakage sklearn Pipeline | Both |
| 13:38 | Step B: Baseline Logistic Regression (`C=1.0`) + smoke test | 5-fold stratified CV on train; held-out validation eval; fresh-process `predict.py` on `data/smoke.csv` | Train 5-fold OOF `S=0.9555` (`nDCG@50=0.9839`, `AP=0.9128`); Validation `S=0.8976` (95% CI `[0.8103, 0.9525]`, `nDCG@50=0.8961`, `AP=0.8997`, `Recall@50=0.7288`). Bottleneck identified: `MYBPC3` (`AP=0.621`, `ROC-AUC=0.749`) lacks splice/sequence features. Smoke test passed (12/12 finite scores). | Both |
