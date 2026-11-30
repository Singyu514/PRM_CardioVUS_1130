# CardioVUS Challenge — ready-to-share STUDENT DATA

This folder can be distributed to students as-is. **Do not distribute any directory called `INSTRUCTOR_PRIVATE`.**

**Competition feature design:** We deliberately exclude VEP `consequence` and `impact` because a simple baseline scored approximately 0.9997 when those were included; without those near-label proxies, models must extract useful signals from gene, substitution, reference DNA sequence, protein position, and gnomAD population frequencies. All teams use identical inputs.

## Data files
- `data/train.csv` — 478 supervised examples, `label` 1=provisionally pathogenic/likely pathogenic, 0=provisionally benign/likely benign.
- `data/validation.csv` — 155 labeled examples for model tuning.
- `data/vus.csv` — 4185 VUS variants to rank, no target label.
- `data/smoke.csv` — 12 unlabeled variants for checking inference code.

Hidden test: 155 additional examples, kept **only by the instructor**. Teams must implement a `predict.py` command returning `variant_id,score` with finite scores (higher = more P/LP-like).

Official evaluation after the lab: `S = 0.60 * nDCG@50 + 0.40 * average_precision` on the **hidden labeled test set** (P/LP positive class). VUS ranking is a separate, unscored prioritization output. Do not treat high-scoring VUS as a diagnosed disease variant.

**Teaching benchmark, not clinical ground truth:** Labels were screened automatically against ClinVar HCM-related submissions, without full manual expert adjudication. They can contain noise; all students compete against identical reference labels. There are insufficient positive examples in several less-represented genes for per-gene performance claims.

No patient-level data are included. No model or student result should be used for clinical diagnosis. External pathogenicity label lookups for the hidden variants would invalidate a fair ML competition; this restriction is in the challenge instructions.

See `data/DATA_DICTIONARY.md` and `data/SOURCES.md` for precise features, missingness and provenance.
