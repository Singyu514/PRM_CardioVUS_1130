# CardioVUS data dictionary — 2026-11-29 classroom edition

One row = one single-nucleotide substitution in the eight-gene HCM teaching panel. GRCh38 reference sequence (GENCODE 50); Ensembl VEP 2026-07; gnomAD v4.1.1.

| Field | Description |
|---|---|
| `variant_id` | Anonymous unique ID, not a ClinVar accession |
| `gene` | MYH7, MYBPC3, TNNT2, TNNI3, TPM1, ACTC1, MYL2, MYL3 |
| `ref`, `alt` | GRCh38 reference and alternative base |
| `sequence_101bp` | 101-character **reference** DNA sequence, with REF at Python index 50; ALT is not inserted |
| `protein_position` | Residue position of the gene-specific MANE transcript when reported |
| `gnomad_af` | Exome frequency where available, otherwise genome frequency |
| `gnomAD_exomes_AF` | Exomes v4.1.1 allele frequency when reported |
| `gnomAD_genomes_AF` | Genomes v4.1.1 allele frequency when reported |
| `gnomAD_genomes_AF_grpmax` | Maximum genome AF across included genetic ancestry groups when reported |
| `label` | Included **only** in train/validation: 1 = provisional P/LP, 0 = provisional B/LB |

**Missing numeric fields are empty and must not automatically be interpreted as zero.** Label is absent in VUS, smoke and instructor-hidden test features. This teaching dataset **does not contain** detailed VEP consequence/impact scores or calculated conservation features.

Counts: train 478; validation 155; VUS 4,185; smoke 12 examples sampled from validation; hidden instructor test 155. Automated ClinVar HCM-specific screening generated provisional labels that were **not clinically adjudicated**; these scores must not guide patient care.

Actual CSV files are distributed privately to course participants in **Moodle → Link for data**. This GitHub page documents the schema but does not publish the data.
