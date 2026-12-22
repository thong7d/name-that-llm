"""Unit tests for Phase 11 Qwen3-Embedding-8B branch registration and submission script syntax."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_run_branch_accepts_qwen3_emb_8b_lora() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "src.inference.run_branch", "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "qwen3_emb_8b_lora" in res.stdout


def test_phase11_submit_syntax_and_metadata() -> None:
    sub_dir = PROJECT_ROOT / "kaggle_notebooks" / "phase11_submit"
    script_path = sub_dir / "submit_phase11.py"
    meta_path = sub_dir / "kernel-metadata.json"

    source = script_path.read_text(encoding="utf-8")
    ast.parse(source)
    assert "qwen3_emb_8b_lora" in source
    assert "max_w = [0.12, 1.0, 1.0, 1.0, 1.0]" in source

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["code_file"] == "submit_phase11.py"
    assert meta["enable_internet"] == "false"
    assert "phamtohng/ntl-phase10-3-qwen3-emb-8b" in meta["dataset_sources"]
    assert "qwen-lm/qwen-3-embedding/Transformers/8b/1" in meta["model_sources"]
    assert "qwen-lm/qwen-3/Transformers/8b-base/1" in meta["model_sources"]
    assert "phamtohng/ntl-phase5b-qwen3-8b-wpca" not in meta["dataset_sources"]
    assert "phamtohng/ntl-phase7-2-llama31-8b-wpca" not in meta["dataset_sources"]
