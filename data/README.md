# Download the classroom data from Moodle

The instructor supplies the complete **data-only ZIP** through the course Moodle resource **“Link for data”**. Extract the ZIP's `data/` folder into your team's `student_template/` folder.

You should see:
- `data/train.csv` — 478 labeled training variants
- `data/validation.csv` — 155 labeled validation variants
- `data/vus.csv` — 4,185 unlabeled VUS for ranking
- `data/smoke.csv` — 12 unlabeled format-check records
- `data/DATA_DICTIONARY.md` — authoritative definitions
- `data/SOURCES.md` — provenance and limitations

**Nothing else needs to be downloaded from external genomic sources.** GRCh38 101-base reference sequences and gnomAD frequencies are included in the CSVs. No patient-level data are included. Labels are provisional teaching labels, not clinically adjudicated ground truth.

**Never download or seek the hidden test labels.** Avoid ClinVar/gnomAD/other variant-specific lookup services when constructing scores.
