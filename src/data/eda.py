"""Forensic EDA on Name That LLM train.csv and test.csv."""

import pandas as pd

from src.config import PROJECT_ROOT, get_label_to_lab, load_config


def run_eda() -> None:
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    train_df = pd.read_csv(raw_dir / "train.csv")
    test_df = pd.read_csv(raw_dir / "test.csv")
    label_to_lab = get_label_to_lab(cfg)

    print(f"train shape: {train_df.shape}, test shape: {test_df.shape}")
    print(f"unique prompt_id: {train_df['prompt_id'].nunique()}")
    print(f"unique models: {train_df['model'].nunique()} (expected {len(cfg['labels'])})")
    missing_labels = set(cfg["labels"]) - set(train_df["model"].unique())
    extra_labels = set(train_df["model"].unique()) - set(cfg["labels"])
    print(f"missing_labels={missing_labels}, extra_labels={extra_labels}")

    word_counts = train_df["text"].astype(str).str.split().str.len()
    print(
        f"word count: min={word_counts.min()}, p5={word_counts.quantile(0.05):.1f}, "
        f"mean={word_counts.mean():.1f}, p95={word_counts.quantile(0.95):.1f}, max={word_counts.max()}"
    )

    df = train_df.copy()
    df["lab"] = df["model"].map(label_to_lab)
    text_s = df["text"].astype(str)
    df["curly_quote"] = text_s.str.contains(r"[’“”]", regex=True)
    df["straight_quote"] = text_s.str.contains(r"['\"]", regex=True)
    df["spaced_em_dash"] = text_s.str.contains(" — ", regex=False)
    df["em_dash"] = text_s.str.contains("—", regex=False)

    lab_stats = df.groupby("lab")[["curly_quote", "straight_quote", "spaced_em_dash", "em_dash"]].mean()
    print("\nTypography rate by AI Lab:")
    print(lab_stats.round(3).to_string())


if __name__ == "__main__":
    run_eda()
