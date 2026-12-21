"""Phase 10.1: Pre-fit and cache 5-fold OpenPool 4-View SVC v2 on 482k Open Pool v23 (Kaggle CPU, 0 GPU quota)."""

from pathlib import Path
import sys
import time
import zipfile
import numpy as np
import pandas as pd

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")

repo_dir = next(
    (p.parent.parent for p in INPUT_ROOT.rglob("competition.yaml") if (p.parent.parent / "src" / "config.py").exists()),
    None,
)
if repo_dir is None:
    repo_dir = WORK_DIR / "_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    for zp in INPUT_ROOT.rglob("*.zip"):
        if "ntl-repo" in str(zp):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(repo_dir)

sys.path.insert(0, str(repo_dir))
from src.config import get_label_to_lab, load_config  # noqa: E402
from src.models.sparse_svc import predict_from_saved_openpool_svc, run_cv  # noqa: E402


def locate_file(filename: str) -> Path:
    matches = list(INPUT_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Missing {filename} under {INPUT_ROOT}")
    return matches[0]


def main() -> None:
    t0 = time.time()
    cfg = load_config(repo_dir / "configs" / "competition.yaml")
    labels = cfg["labels"]
    label_to_lab = get_label_to_lab(cfg)

    folds_df = pd.read_parquet(locate_file("folds_5_sgkf.parquet"))
    test_df = pd.read_csv(locate_file("test.csv"))
    pool_path = locate_file("ntl_open_pool.parquet")
    pool_df = pd.read_parquet(pool_path)

    # Normalize v23 open-pool schema, enforce strict train leak guard, and cap to 360k stratified highest-w rows
    pool_df = pool_df[pool_df["model"].isin(labels)].copy()
    if "sample_weight" not in pool_df.columns:
        pool_df["sample_weight"] = pool_df["w"].fillna(1.0).astype(np.float32) if "w" in pool_df.columns else 1.0
    pool_df["text"] = pool_df["text"].fillna("").astype(str)
    train_texts_set = set(folds_df["text"].fillna("").astype(str).str.strip().tolist())
    pool_df = pool_df[~pool_df["text"].str.strip().isin(train_texts_set)]
    pool_df = pool_df.drop_duplicates(subset=["text"], keep="first")

    per_class = 13_000  # <= 234k balanced highest-w rows (matches Phase 5A 238k safe RAM ceiling on 30GB Kaggle CPU)
    pool_df = (
        pool_df.sort_values("sample_weight", ascending=False)
        .groupby("model", group_keys=False)
        .head(per_class)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    print(f"[Phase 10.1 SVC v2] Using {len(pool_df)} leak-free v23 pool rows from {pool_path}", flush=True)

    save_dir = WORK_DIR / "openpool_svc_v2_models"
    oof_svc, test_svc = run_cv(
        folds_df=folds_df,
        test_df=test_df,
        labels=labels,
        label_to_lab=label_to_lab,
        mode="4view-svc",
        pool_df=pool_df[["text", "model", "sample_weight"]],
        sim_k=2,
        sim_seeds=100,
        save_dir=save_dir,
    )
    np.save(WORK_DIR / "oof_svc_482k_v23.npy", oof_svc)

    reloaded = predict_from_saved_openpool_svc(save_dir, test_df)
    max_diff = float(np.max(np.abs(reloaded - test_svc)))
    print(
        f"[Phase 10.1 SVC v2] Saved to {save_dir} | reload max_diff={max_diff:.2e} | took={time.time() - t0:.1f}s",
        flush=True,
    )
    assert max_diff < 1e-6, f"Reload mismatch: {max_diff}"


if __name__ == "__main__":
    main()
