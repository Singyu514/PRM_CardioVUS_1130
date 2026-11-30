"""Lightweight checklist, not a scientific/clinical validation."""
from pathlib import Path
import sys

ROOT = Path(__file__).parent
REQUIRED = ["README.md", "predict.py", "hpo/trials.csv", "vus_ranked.csv", "report.md", "PLAN.md", "pyproject.toml"]


def main():
    missing = [p for p in REQUIRED if not (ROOT / p).is_file()]
    for name in REQUIRED:
        print(("OK      " if name not in missing else "MISSING ") + name)
    models = list((ROOT / "models").glob("*")) if (ROOT / "models").exists() else []
    print("MODEL   " + (str(models[0]) if models else "MISSING model file"))
    if models and not missing:
        print("READY (files only; run smoke prediction as well)")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
