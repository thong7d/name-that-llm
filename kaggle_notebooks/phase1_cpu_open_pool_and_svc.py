"""Phase 1 Kaggle CPU Script (30GB RAM): Clean Open Pool v16 + Train 4-View LinearSVC."""

from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")


def locate_repo_dir() -> Path:
    """Locate repo containing src/ and configs/ regardless of Kaggle mount layout."""
    for p in INPUT_ROOT.rglob("competition.yaml"):
        candidate = p.parent.parent
        if (candidate / "src" / "config.py").exists():
            return candidate

    # Fallback: extract zip archives from ntl-repo if Kaggle kept them zipped
    extract_dir = WORK_DIR / "_repo"
    extract_dir.mkdir(parents=True, exist_ok=True)
    for zp in INPUT_ROOT.rglob("*.zip"):
        if "ntl-repo" in str(zp):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(extract_dir)
    if (extract_dir / "src" / "config.py").exists():
        return extract_dir

    # Last fallback: list /kaggle/input layout for debugging
    layout = [str(x) for x in sorted(INPUT_ROOT.rglob("*"))[:80]]
    raise FileNotFoundError(f"Could not find src/config.py under {INPUT_ROOT}. Layout sample: {layout}")


REPO_DIR = locate_repo_dir()
print(f"Resolved REPO_DIR: {REPO_DIR}", flush=True)
sys.path.insert(0, str(REPO_DIR))

from src.config import load_config, get_label_to_lab  # noqa: E402
from src.data.make_folds import create_folds  # noqa: E402
from src.data.clean_open_pool import clean_open_pool  # noqa: E402
from src.models.sparse_svc import run_cv  # noqa: E402
from src.inference.validate_submission import validate_submission  # noqa: E402


def locate_competition_dir() -> Path:
    for p in INPUT_ROOT.rglob("train.csv"):
        if (p.parent / "test.csv").exists():
            return p.parent
    raise FileNotFoundError(f"Could not locate train.csv + test.csv under {INPUT_ROOT}")


def locate_open_pool_file(comp_dir: Path) -> Path:
    candidates = []
    for ext in ("*.parquet", "*.csv"):
        for p in INPUT_ROOT.rglob(ext):
            if comp_dir in p.parents:
                continue
            if "extra-api-passages" in str(p):
                continue
            if p.stat().st_size > 10_000_000:
                candidates.append(p)
    if not candidates:
        all_files = [f"{p} ({p.stat().st_size})" for p in INPUT_ROOT.rglob("*") if p.is_file()][:60]
        raise FileNotFoundError(f"Could not locate Open Pool file >10MB. Files: {all_files}")
    return max(candidates, key=lambda p: p.stat().st_size)


def locate_extra_claude_file() -> Path | None:
    candidates = [
        p for ext in ("*.parquet", "*.csv")
        for p in INPUT_ROOT.rglob(ext)
        if "extra-api-passages" in str(p)
    ]
    return max(candidates, key=lambda p: p.stat().st_size) if candidates else None


COMP_DIR = locate_competition_dir()
MAIN_POOL_FILE = locate_open_pool_file(COMP_DIR)
EXTRA_CLAUDE_FILE = locate_extra_claude_file()

print(f"COMP_DIR: {COMP_DIR}", flush=True)
print(f"MAIN_POOL_FILE: {MAIN_POOL_FILE} ({MAIN_POOL_FILE.stat().st_size / 1e6:.1f} MB)", flush=True)
print(f"EXTRA_CLAUDE_FILE: {EXTRA_CLAUDE_FILE}", flush=True)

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

pool_raw = pd.read_parquet(MAIN_POOL_FILE) if MAIN_POOL_FILE.suffix == ".parquet" else pd.read_csv(MAIN_POOL_FILE)
extra_df = None
if EXTRA_CLAUDE_FILE is not None:
    extra_df = (
        pd.read_parquet(EXTRA_CLAUDE_FILE)
        if EXTRA_CLAUDE_FILE.suffix == ".parquet"
        else pd.read_csv(EXTRA_CLAUDE_FILE)
    )

print(f"Open Pool raw columns: {list(pool_raw.columns)}, shape: {pool_raw.shape}", flush=True)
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
