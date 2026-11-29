"""Freeze 5-fold StratifiedGroupKFold split grouped by prompt_id."""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import PROJECT_ROOT, load_config


def create_folds(
    train_df: pd.DataFrame,
    valid_labels: list[str],
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign deterministic 5-fold StratifiedGroupKFold(groups=prompt_id) and verify 0 leakage."""
    unknown = set(train_df["model"].unique()) - set(valid_labels)
    if unknown:
        raise ValueError(f"Unknown labels in train_df: {sorted(unknown)}")

    df = train_df.copy().reset_index(drop=True)
    df["fold"] = -1

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["model"], df["prompt_id"])):
        df.loc[val_idx, "fold"] = fold_idx

    if (df["fold"] < 0).any():
        raise RuntimeError("Some rows were not assigned a fold.")

    # Verify strict prompt_id isolation across folds
    prompt_folds = df.groupby("prompt_id")["fold"].nunique()
    leaked = prompt_folds[prompt_folds > 1]
    if not leaked.empty:
        raise AssertionError(f"Prompt leakage detected across folds: {leaked.to_dict()}")

    return df


def main() -> None:
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    proc_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    train_path = raw_dir / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Download competition data first.")

    train_df = pd.read_csv(train_path)
    folds_df = create_folds(
        train_df=train_df,
        valid_labels=cfg["labels"],
        n_splits=cfg["competition"]["n_folds"],
        seed=cfg["competition"]["seed"],
    )

    out_path = proc_dir / "folds_5_sgkf.parquet"
    folds_df.to_parquet(out_path, index=False)
    print(f"Saved {len(folds_df)} rows to {out_path}")
    print(folds_df["fold"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
