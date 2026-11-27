"""Phase 1 Kaggle CPU Script (30GB RAM): Clean Open Pool v16 + Train 4-View LinearSVC."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO_DIR = Path("/kaggle/input/ntl-repo")
if not REPO_DIR.exists():
    REPO_DIR = Path("/kaggle/working/repo")
sys.path.insert(0, str(REPO_DIR))

from src.config import load_config, get_label_to_lab  # noqa: E402
from src.data.make_folds import create_folds  # noqa: E402
from src.data.clean_open_pool import clean_open_pool  # noqa: E402
from src.models.sparse_svc import run_cv  # noqa: E402
from src.inference.validate_submission import validate_submission  # noqa: E402

COMP_DIR = Path("/kaggle/input/competitions/name-that-llm")
if not COMP_DIR.exists():
    COMP_DIR = Path("/kaggle/input/name-that-llm")

POOL_DIR = Path("/kaggle/input/name-that-llm-open-pool")
EXTRA_CLAUDE_DIR = Path("/kaggle/input/ntl-extra-api-passages")
WORK_DIR = Path("/kaggle/working")

cfg = load_config(REPO_DIR / "configs" / "competition.yaml")
train_df = pd.read_csv(COMP_DIR / "train.csv")
test_df = pd.read_csv(COMP_DIR / "test.csv")

folds_df = create_folds(
    train_df=train_df,
    valid_labels=cfg["labels"],
    n_splits=cfg["competition"]["n_folds"],
    seed=cfg["competition"]["seed"],
)
folds_df.to_parquet(WORK_DIR / "folds_5_sgkf.parquet", index=False)

pool_files = list(POOL_DIR.rglob("*.parquet")) + list(POOL_DIR.rglob("*.csv"))
assert pool_files, f"No parquet/csv found in {POOL_DIR}"
main_pool_file = max(pool_files, key=lambda p: p.stat().st_size)
print(f"Loading main Open Pool file: {main_pool_file} ({main_pool_file.stat().st_size / 1e6:.1f} MB)", flush=True)
pool_raw = pd.read_parquet(main_pool_file) if main_pool_file.suffix == ".parquet" else pd.read_csv(main_pool_file)

extra_df = None
if EXTRA_CLAUDE_DIR.exists():
    ec_files = list(EXTRA_CLAUDE_DIR.rglob("*.parquet")) + list(EXTRA_CLAUDE_DIR.rglob("*.csv"))
    if ec_files:
        ec_file = max(ec_files, key=lambda p: p.stat().st_size)
        print(f"Loading extra Claude file: {ec_file}", flush=True)
        extra_df = pd.read_parquet(ec_file) if ec_file.suffix == ".parquet" else pd.read_csv(ec_file)

clean_pool = clean_open_pool(pool_raw, train_df, cfg["labels"], extra_df)
clean_pool.to_parquet(WORK_DIR / "clean_open_pool.parquet", index=False)
print(f"Cleaned Open Pool: {len(pool_raw)} -> {len(clean_pool)} rows", flush=True)

oof_probs, test_probs = run_cv(
    folds_df=folds_df,
    test_df=test_df,
    labels=cfg["labels"],
    label_to_lab=get_label_to_lab(cfg),
    mode="4view-svc",
    pool_df=clean_pool,
    sim_k=cfg["validation"]["sim_test_k"],
    sim_seeds=cfg["validation"]["sim_test_seeds"],
)

np.save(WORK_DIR / "oof_exp001_4view_svc.npy", oof_probs)

preds = [cfg["labels"][i] for i in np.argmax(test_probs, axis=1)]
sub = pd.DataFrame({"id": test_df["id"], "model": preds})
sub_path = WORK_DIR / "submission.parquet"
sub.to_parquet(sub_path, index=False)
validate_submission(sub_path, COMP_DIR / "test.csv", cfg["labels"])
print(f"Phase 1 complete. Validated submission at {sub_path}", flush=True)
