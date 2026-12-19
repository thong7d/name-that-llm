"""Kaggle GPU T4x2 launcher for Two-Stage Bidirectional Encoders."""

import os
from pathlib import Path
import subprocess
import sys
import zipfile
import torch

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")


def locate_repo_dir() -> Path:
    for p in INPUT_ROOT.rglob("competition.yaml"):
        candidate = p.parent.parent
        if (candidate / "src" / "config.py").exists():
            return candidate
    extract_dir = WORK_DIR / "_repo"
    extract_dir.mkdir(parents=True, exist_ok=True)
    for zp in INPUT_ROOT.rglob("*.zip"):
        if "ntl-repo" in str(zp):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(extract_dir)
    if (extract_dir / "src" / "config.py").exists():
        return extract_dir
    raise FileNotFoundError(f"Could not find src/config.py under {INPUT_ROOT}")


def locate_file(filename: str) -> Path:
    matches = list(INPUT_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not locate {filename} under {INPUT_ROOT}")
    return matches[0]


def run_encoder_job(
    backbone: str,
    stage1_max_rows: int = 120_000,
    stage2_epochs: int = 5,
    max_length: int = 384,
    batch_size: int = 8,
    grad_accum: int = 2,
    pool_filename: str = "clean_open_pool.parquet",
    out_subdir: str | None = None,
) -> None:
    repo_dir = locate_repo_dir()
    folds_path = locate_file("folds_5_sgkf.parquet")
    pool_path = locate_file(pool_filename)
    test_path = locate_file("test.csv")
    out_dir = WORK_DIR / (out_subdir or backbone)

    n_gpus = max(1, torch.cuda.device_count())
    print(
        f"Running {backbone} on {n_gpus} GPU(s); repo={repo_dir}; pool={pool_path}; "
        f"len={max_length}; bs={batch_size}x{grad_accum}; s1={stage1_max_rows}",
        flush=True,
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={n_gpus}",
        "-m", "src.models.encoder_two_stage",
        "--backbone", backbone,
        "--folds-path", str(folds_path),
        "--pool-path", str(pool_path),
        "--test-path", str(test_path),
        "--config-path", str(repo_dir / "configs" / "competition.yaml"),
        "--out-dir", str(out_dir),
        "--max-length", str(max_length),
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--stage1-epochs", "1",
        "--stage1-max-rows", str(stage1_max_rows),
        "--stage2-epochs", str(stage2_epochs),
    ]
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
