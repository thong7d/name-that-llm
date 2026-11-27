"""Strict validator for Kaggle Name That LLM submission.parquet."""

import argparse
from pathlib import Path
import pandas as pd

from src.config import load_config


def validate_submission(
    sub_path: Path | str,
    test_path: Path | str,
    valid_labels: list[str],
) -> None:
    """Validate submission.parquet schema, IDs, nulls, and exact 18 label names."""
    sub_df = pd.read_parquet(sub_path)
    test_df = pd.read_csv(test_path)

    expected_cols = ["id", "model"]
    if list(sub_df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(sub_df.columns)}")

    if len(sub_df) != len(test_df):
        raise ValueError(f"Row count mismatch: submission={len(sub_df)} vs test={len(test_df)}")

    if sub_df["id"].isna().any() or sub_df["model"].isna().any():
        raise ValueError("Submission contains null values.")

    if sub_df["id"].duplicated().any():
        raise ValueError("Submission contains duplicate IDs.")

    if set(sub_df["id"].astype(str)) != set(test_df["id"].astype(str)):
        raise ValueError("Submission IDs do not match test.csv IDs.")

    invalid_labels = set(sub_df["model"].unique()) - set(valid_labels)
    if invalid_labels:
        raise ValueError(f"Invalid model labels found: {sorted(invalid_labels)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="Path to submission.parquet")
    parser.add_argument("--test", required=True, help="Path to test.csv")
    args = parser.parse_args()

    cfg = load_config()
    validate_submission(args.path, args.test, cfg["labels"])
    print(f"VALID submission: {args.path}")


if __name__ == "__main__":
    main()
