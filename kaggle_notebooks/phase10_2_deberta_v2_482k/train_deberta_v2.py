"""Phase 10.2 Kaggle 2xT4 DDP: Two-Stage DeBERTa-v3-Large v2 (desklib init) on 482k Open Pool v23 (len=512)."""

from pathlib import Path
import sys
import zipfile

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
from src.models.kaggle_encoder_runner import run_encoder_job  # noqa: E402

run_encoder_job(
    backbone="desklib-deberta-v3-large",
    stage1_max_rows=180_000,
    stage2_epochs=5,
    max_length=512,
    batch_size=4,
    grad_accum=4,
    pool_filename="ntl_open_pool.parquet",
    out_subdir="deberta_v2_482k_512",
)
