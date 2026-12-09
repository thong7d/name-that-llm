"""Phase 5A.2: Pre-fit and cache 5-fold OpenPool 4-View SVC on Kaggle CPU (0 GPU quota)."""

from pathlib import Path
import sys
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
    cfg = load_config(repo_dir / "configs" / "competition.yaml")
    labels = cfg["labels"]
    label_to_lab = get_label_to_lab(cfg)

    folds_df = pd.read_parquet(locate_file("folds_5_sgkf.parquet"))
    pool_df = pd.read_parquet(locate_file("clean_open_pool.parquet"))
    test_df = pd.read_csv(locate_file("test.csv"))

    save_dir = WORK_DIR / "openpool_svc_models"
    oof_svc, test_svc = run_cv(
        folds_df=folds_df,
        test_df=test_df,
        labels=labels,
        label_to_lab=label_to_lab,
        mode="4view-svc",
        pool_df=pool_df,
        sim_k=2,
        sim_seeds=100,
        save_dir=save_dir,
    )
    np.save(WORK_DIR / "oof_exp002_4view_svc_openpool.npy", oof_svc)

    # Verify exact round-trip reload matches online prediction
    reloaded = predict_from_saved_openpool_svc(save_dir, test_df)
    max_diff = float(np.max(np.abs(reloaded - test_svc)))
    print(f"[Phase 5A.2] Saved pre-fitted OpenPool-SVC to {save_dir} | reload max_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-6, f"Reload mismatch: {max_diff}"


if __name__ == "__main__":
    main()
