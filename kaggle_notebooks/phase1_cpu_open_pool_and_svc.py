"""Phase 1 Kaggle CPU Script (30GB RAM): Clean Open Pool v16 + Train 4-View LinearSVC.

Attach Kaggle Inputs:
1. Competition: name-that-llm
2. Dataset: crtproduction/name-that-llm-open-pool (v16)
3. (Optional) Dataset: seyitkaangunes/ntl-extra-api-passages
4. Your GitHub repo or private dataset containing `src/` and `configs/`
"""

from pathlib import Path
import sys
import pandas as pd

# Point to where your repo is mounted on Kaggle (e.g. /kaggle/input/ntl-repo or /kaggle/working/repo)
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

pool_files = list(POOL_DIR.glob("*.parquet")) + list(POOL_DIR.glob("*.csv"))
assert pool_files, f"No parquet/csv found in {POOL_DIR}"
pool_raw = pd.read_parquet(pool_files[0]) if pool_files[0].suffix == ".parquet" else pd.read_csv(pool_files[0])

extra_df = None
if EXTRA_CLAUDE_DIR.exists():
    ec_files = list(EXTRA_CLAUDE_DIR.glob("*.parquet")) + list(EXTRA_CLAUDE_DIR.glob("*.csv"))
    if ec_files:
        extra_df = pd.read_parquet(ec_files[0]) if ec_files[0].suffix == ".parquet" else pd.read_csv(ec_files[0])

clean_pool = clean_open_pool(pool_raw, train_df, cfg["labels"], extra_df)
clean_pool.to_parquet(WORK_DIR / "clean_open_pool.parquet", index=False)
print(f"Cleaned Open Pool: {len(pool_raw)} -> {len(clean_pool)} rows")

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

import numpy as np  # noqa: E402
np.save(WORK_DIR / "oof_exp001_4view_svc.npy", oof_probs)

preds = [cfg["labels"][i] for i in np.argmax(test_probs, axis=1)]
sub = pd.DataFrame({"id": test_df["id"], "model": preds})
sub_path = WORK_DIR / "submission.parquet"
sub.to_parquet(sub_path, index=False)
validate_submission(sub_path, COMP_DIR / "test.csv", cfg["labels"])
print(f"Phase 1 complete. Validated submission at {sub_path}")
