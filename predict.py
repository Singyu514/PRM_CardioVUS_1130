"""Implement this student interface. Keep offline and deterministic."""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.parse_args()
    raise NotImplementedError("Team: implement scoring and one-row-per-input CSV output")


if __name__ == "__main__":
    main()
