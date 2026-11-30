"""Reproducible feature extraction for CardioVUS variants.

Important domain rules respected here:
- Missing allele frequency (NaN) is NEVER silently treated as 0.
  Explicit missingness indicators and exact-zero indicators are created.
- `sequence_101bp` contains the REF base at index 50, NOT ALT.
- Feature extraction is pure and deterministic so train-time and predict-time
  transformations are guaranteed identical and 100% offline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


AF_COLUMNS = [
    "gnomad_af",
    "gnomAD_exomes_AF",
    "gnomAD_genomes_AF",
    "gnomAD_genomes_AF_grpmax",
]

REQUIRED_INPUT_COLUMNS = [
    "variant_id",
    "gene",
    "ref",
    "alt",
    "sequence_101bp",
    "protein_position",
    *AF_COLUMNS,
]

TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


def validate_input_schema(df: pd.DataFrame) -> None:
    """Validate required columns exist in the input DataFrame."""
    missing_cols = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required input columns: {missing_cols}")


class CardioVUSFeatureExtractor(BaseEstimator, TransformerMixin):
    """Sklearn-compatible feature extractor supporting baseline and engineered modes."""

    def __init__(self, mode: str = "baseline"):
        self.mode = mode

    def fit(self, X: pd.DataFrame, y=None):
        validate_input_schema(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        validate_input_schema(X)
        if self.mode == "baseline":
            return self._extract_baseline(X)
        raise ValueError(f"Unknown feature mode: {self.mode}")

    def _extract_baseline(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)

        # Categorical columns
        out["gene"] = df["gene"].fillna("UNKNOWN").astype(str)
        out["ref"] = df["ref"].fillna("N").astype(str).str.upper()
        out["alt"] = df["alt"].fillna("N").astype(str).str.upper()

        # Protein position + explicit missingness indicator (non-coding / splice)
        prot = pd.to_numeric(df["protein_position"], errors="coerce")
        out["protein_position"] = prot
        out["protein_position_is_missing"] = prot.isna().astype(float)

        # Allele frequencies: NEVER equate missing with zero
        for col in AF_COLUMNS:
            vals = pd.to_numeric(df[col], errors="coerce")
            out[f"{col}_is_missing"] = vals.isna().astype(float)
            out[f"{col}_is_zero"] = (vals == 0.0).astype(float)
            # Log10 transform on non-missing values (keep NaN for pipeline imputer / native NaN handling)
            out[f"{col}_log10"] = np.where(vals.notna(), np.log10(np.clip(vals, 0.0, 1.0) + 1e-7), np.nan)

        # Basic sequence features
        seqs = df["sequence_101bp"].fillna("").astype(str).str.upper()
        gc_count = seqs.str.count("G") + seqs.str.count("C")
        seq_len = seqs.str.len().replace(0, np.nan)
        out["seq_gc_content"] = (gc_count / seq_len).fillna(0.5)

        out["is_transition"] = [
            1.0 if (r, a) in TRANSITIONS else 0.0
            for r, a in zip(out["ref"], out["alt"])
        ]

        return out
