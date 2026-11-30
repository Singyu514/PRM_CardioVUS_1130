# Working rules for coding agents

- Work inside this repository only. Never edit original `data/` files.
- Use train and validation labels for modeling; hidden test labels are never available.
- Do not use ClinVar identifiers, clinical-significance lookups, review status or scraped allele classifications to infer the answer.
- Use provided sequence and annotation features; train-time feature preparation must be reused unchanged at prediction time.
- Do not call external APIs, databases or AI models inside `predict.py`. Offline inference must work.
- No credentials, patient data or large public resources in Git.
- Record decisions in PLAN.md, every trial in hpo/trials.csv, and commit and push working stages.
- Validate that predictions are finite and cover every input exactly once.
- Disclose AI assistance. Do not assert that a high score establishes variant pathogenicity.
