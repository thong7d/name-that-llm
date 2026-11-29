"""Audit and decontaminate external Open Pool v16 passages (run on Kaggle CPU 30GB RAM)."""

import argparse
from pathlib import Path
import pandas as pd

from src.config import PROJECT_ROOT, load_config


def clean_open_pool(
    pool_df: pd.DataFrame,
    train_df: pd.DataFrame,
    valid_labels: list[str],
    extra_claude_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Filter misrouted Gemini-3.7, invalid labels, train duplicates, and balance weights."""
    df = pool_df.copy()

    # 1. Keep only the 18 valid competition labels
    model_col = "model" if "model" in df.columns else "label"
    df = df[df[model_col].isin(valid_labels)].copy()
    if model_col != "model":
        df = df.rename(columns={model_col: "model"})

    # 2. Remove gemini-3.7-flash routing risk and near-train-prompt leakage rows
    for risk_col in ("flag_gemini37_routing_risk", "flag_near_train_prompt", "flag_train_prompt_regen"):
        if risk_col in df.columns:
            risk_mask = df[risk_col].fillna(False).astype(bool)
            df = df[~risk_mask].copy()

    # 3. Filter low-fidelity kimi-k3 or non-single-turn if flags exist
    if "is_single_turn" in df.columns:
        df = df[df["is_single_turn"].fillna(True).astype(bool)].copy()

    # 4. Ensure match_weight exists and is positive
    if "match_weight" not in df.columns:
        df["match_weight"] = 1.0
    df["match_weight"] = df["match_weight"].fillna(1.0).astype(float).clip(lower=0.05)

    # 5. Optionally merge extra Claude API passages with class-balance safeguard
    if extra_claude_df is not None and not extra_claude_df.empty:
        ec = extra_claude_df.copy()
        ec_col = "model" if "model" in ec.columns else "label"
        if ec_col in ec.columns:
            if ec_col != "model":
                ec = ec.rename(columns={ec_col: "model"})
            ec = ec[ec["model"].isin(valid_labels)].copy()
            ec["match_weight"] = 1.0
            df = pd.concat([df[["text", "model", "match_weight"]], ec[["text", "model", "match_weight"]]], ignore_index=True)
        else:
            df = df[["text", "model", "match_weight"]].copy()
    else:
        df = df[["text", "model", "match_weight"]].copy()

    # 6. Drop nulls, short/empty passages, and exact duplicates against train.csv
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.split().str.len() >= 20].copy()
    train_texts = set(train_df["text"].astype(str))
    df = df[~df["text"].isin(train_texts)].drop_duplicates(subset=["text"]).reset_index(drop=True)

    # 7. Normalize sample_weight so no single class (e.g. Claude) overwhelms GLM
    counts = df["model"].value_counts()
    median_cnt = float(counts.median())
    class_scale = (median_cnt / counts).clip(upper=3.0).to_dict()
    df["sample_weight"] = df["match_weight"] * df["model"].map(class_scale)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-path", required=True, help="Path to open-pool parquet/csv")
    parser.add_argument("--extra-claude-path", default=None, help="Optional extra Claude API passages")
    parser.add_argument("--out-path", default=None, help="Output parquet path")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    proc_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(raw_dir / "train.csv")
    pool_path = Path(args.pool_path)
    pool_df = pd.read_parquet(pool_path) if pool_path.suffix == ".parquet" else pd.read_csv(pool_path)

    extra_df = None
    if args.extra_claude_path:
        ep = Path(args.extra_claude_path)
        extra_df = pd.read_parquet(ep) if ep.suffix == ".parquet" else pd.read_csv(ep)

    cleaned = clean_open_pool(pool_df, train_df, cfg["labels"], extra_df)
    out_path = Path(args.out_path) if args.out_path else (proc_dir / "clean_open_pool.parquet")
    cleaned.to_parquet(out_path, index=False)
    print(f"Cleaned Open Pool: {len(pool_df)} -> {len(cleaned)} rows saved to {out_path}")
    print(cleaned["model"].value_counts().to_string())


if __name__ == "__main__":
    main()
