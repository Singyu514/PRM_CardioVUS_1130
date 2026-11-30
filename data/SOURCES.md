# CardioVUS classroom dataset — provenance and limitations

Compiled 2026-11-29 from publicly accessible research resources:
- NCBI ClinVar public variant and individual-submission summary files (variant_summary.txt.gz; submission_summary.txt.gz): https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/
- Ensembl VEP, Human GRCh38.p14, GENCODE 50, Ensembl 2026-07: https://www.ensembl.org/Tools/VEP
- GENCODE release 50 GRCh38 primary-assembly FASTA, used to extract each 101bp reference window: https://www.gencodegenes.org/human/
- gnomAD exomes and genomes v4.1.1, through VEP: https://gnomad.broadinstitute.org/

Instructor preparation technically confirmed that 4,973 distinct selected variants match GRCh38 reference alleles and have valid 101bp windows. The classroom reference labels arise from an **automated HCM-focused screen**, not expert clinical adjudication. There may be label errors, gene imbalance, ascertainment bias and train/test similarity. These labels support comparison among algorithms using the **same fixed dataset**; they do not establish clinical validity.

4,973 selected variants comprise 788 provisionally classified reference candidates and 4,185 VUS ranking candidates. Reference subset split: 478 train, 155 validation and 155 hidden test. There are insufficient positive reference examples for reliable per-gene evaluation of all eight genes.

The prepared competition **withholds** detailed VEP consequence and impact fields and ClinVar accession/position fields, because preliminary testing showed near-trivial label-proxy performance when consequence/impact were included.

Only anonymized variant-level public-resource data are provided; no individual patient-level data. Missing population frequencies are not zero. The output score is a review-priority ranking, **not** a calibrated clinical probability and not a VUS reclassification.

The public GitHub repository contains documentation and code skeletons only. Student CSVs are supplied through Moodle “Link for data”.
