"""Kaggle 2xT4 Kernel 3A: Two-Stage Qwen3-8B-Base Multi-Layer QLoRA."""

import os
from pathlib import Path
import subprocess
import sys
import zipfile
import torch

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")

repo_dir = next((p.parent.parent for p in INPUT_ROOT.rglob("competition.yaml") if (p.parent.parent / "src" / "config.py").exists()), None)
if repo_dir is None:
    repo_dir = WORK_DIR / "_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    for zp in INPUT_ROOT.rglob("*.zip"):
        if "ntl-repo" in str(zp):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(repo_dir)

# Ensure bitsandbytes is available on Kaggle image
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.45.0"], check=True)

folds_path = next(INPUT_ROOT.rglob("folds_5_sgkf.parquet"))
pool_path = next(INPUT_ROOT.rglob("clean_open_pool.parquet"))
n_gpus = max(1, torch.cuda.device_count())

env = os.environ.copy()
env["PYTHONPATH"] = str(repo_dir)
env["TOKENIZERS_PARALLELISM"] = "false"

cmd = [
    sys.executable, "-m", "torch.distributed.run",
    f"--nproc_per_node={n_gpus}",
    "-m", "src.models.llm_two_stage_trainer",
    "--model-id", "Qwen/Qwen3-8B-Base",
    "--run-name", "qwen3_8b_lora",
    "--folds-path", str(folds_path),
    "--pool-path", str(pool_path),
    "--config-path", str(repo_dir / "configs" / "competition.yaml"),
    "--out-dir", str(WORK_DIR / "qwen3_8b_lora"),
    "--stage1-max-rows", "18000",
    "--stage2-epochs", "4",
]
subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
