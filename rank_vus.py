"""Generate `vus_ranked.csv` using the exact same offline scoring function as `predict.py`.

Outputs `variant_id,score,rank` ordered highest priority score first (rank 1 = highest).
Note: Scores are relative review-priority rankings, NOT clinical pathogenicity classifications.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from predict import score_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank all VUS variants using the saved model.")
    parser.add_argument("--input", type=Path, default=Path("data/vus.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("vus_ranked.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    artifact = joblib.load(args.model)
    scores = score_dataframe(artifact, df)

    out = pd.DataFrame(
        {
            "variant_id": df["variant_id"].astype(str).values,
            "score": scores,
        }
    )
    # Deterministic descending sort (tie-break by variant_id ascending)
    out = out.sort_values(["score", "variant_id"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1, dtype=int)

    assert len(out) == len(df), "Row count mismatch in VUS ranking."
    assert out["variant_id"].nunique() == len(df), "Duplicate variant_id in VUS ranking."
    assert np.all(np.isfinite(out["score"].values)), "Non-finite scores in VUS ranking."

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, float_format="%.8f")
    print(
        f"Wrote {len(out)} ranked VUS to {args.output} "
        f"(top score={out['score'].iloc[0]:.4f}, median={out['score'].median():.4f}, min={out['score'].iloc[-1]:.4f})"
    )


if __name__ == "__main__":
    main()
