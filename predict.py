"""Required CardioVUS prediction interface (offline & deterministic).

Usage:
    python predict.py --input <variants.csv> --model <model.joblib> --output <predictions.csv>

Outputs a CSV with columns `variant_id,score`, exactly one row per input
variant in input order, and strictly finite numerical priority scores
(higher = higher expert-review priority).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Ensure local modules (e.g., features.py) are importable from any working directory
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from features import validate_input_schema  # noqa: E402


def score_dataframe(artifact: dict, df: pd.DataFrame) -> np.ndarray:
    """Compute finite priority scores from a saved model artifact."""
    validate_input_schema(df)

    if "predict_fn" in artifact and callable(artifact["predict_fn"]):
        scores = np.asarray(artifact["predict_fn"](df), dtype=float)
    elif "pipeline" in artifact:
        model = artifact["pipeline"]
        if hasattr(model, "predict_proba"):
            scores = np.asarray(model.predict_proba(df)[:, 1], dtype=float)
        elif hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(df), dtype=float)
        else:
            scores = np.asarray(model.predict(df), dtype=float)
    elif "models" in artifact:
        # Support weighted ensembles saved as list of (weight, pipeline) pairs
        weights = []
        preds = []
        for weight, model in artifact["models"]:
            if hasattr(model, "predict_proba"):
                p = np.asarray(model.predict_proba(df)[:, 1], dtype=float)
            else:
                p = np.asarray(model.predict(df), dtype=float)
            weights.append(float(weight))
            preds.append(p)
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()
        scores = np.average(np.vstack(preds), axis=0, weights=w)
    else:
        raise ValueError("Unsupported model artifact structure.")

    if scores.shape != (len(df),):
        raise ValueError(f"Expected {len(df)} scores, got shape {scores.shape}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Model produced non-finite (NaN or Inf) scores.")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score CardioVUS variants offline.")
    parser.add_argument("--input", required=True, type=Path, help="Input variants CSV.")
    parser.add_argument("--model", required=True, type=Path, help="Saved joblib model artifact.")
    parser.add_argument("--output", required=True, type=Path, help="Output predictions CSV.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if "variant_id" not in df.columns:
        raise ValueError("Input CSV must contain 'variant_id'.")
    if df["variant_id"].duplicated().any():
        raise ValueError("Input CSV contains duplicate variant_id values.")

    artifact = joblib.load(args.model)
    scores = score_dataframe(artifact, df)

    out_df = pd.DataFrame(
        {
            "variant_id": df["variant_id"].astype(str).values,
            "score": scores,
        }
    )

    if len(out_df) != len(df):
        raise RuntimeError("Output row count mismatch.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False, float_format="%.8f")
    print(f"Wrote {len(out_df)} predictions to {args.output} (min={scores.min():.4f}, max={scores.max():.4f})")


if __name__ == "__main__":
    main()
