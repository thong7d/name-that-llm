"""Unit tests for Phase 16: 4 Equal Bi-Cluster NF4 readers, fast_copy_dir, max_k=6, and submission metadata."""

import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from src.models.bicluster_reader import fast_copy_dir, make_clusters


def test_run_bicluster_cli_supports_phase16_flags_without_torch():
    res = subprocess.run(
        [sys.executable, "-m", "src.inference.run_bicluster", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--max-k", "--gpu0-layers", "--precopy", "--wheels-assets", "--pack-tokens"):
        assert flag in res.stdout


def test_fast_copy_dir_preserves_exact_bytes(tmp_path: Path):
    src = tmp_path / "src_model"
    dst = tmp_path / "dst_model"
    src.mkdir()
    payloads = {
        "config.json": b'{"model_type": "gemma4"}',
        "shard-01.bin": bytes(range(256)) * 128,
        "shard-02.bin": b"NF4WEIGHTS" * 512,
    }
    for name, data in payloads.items():
        (src / name).write_bytes(data)

    fast_copy_dir(str(src), str(dst), log=lambda *_a: None, threads=2, chunk=4096)
    for name, data in payloads.items():
        assert (dst / name).read_bytes() == data


def test_make_clusters_max_k_6_keeps_six_reply_group_together():
    groups = np.zeros(6, dtype=np.int32)
    n_tok = [150] * 6
    clusters_k4 = make_clusters(groups, n_tok, max_k=4, max_tokens=1900, overhead=12)
    clusters_k6 = make_clusters(groups, n_tok, max_k=6, max_tokens=1900, overhead=12)
    assert len(clusters_k4) == 2
    assert len(clusters_k6) == 1
    assert clusters_k6[0] == [0, 1, 2, 3, 4, 5]


def test_phase16_submission_script_and_metadata():
    root = Path("kaggle_notebooks/phase16_submit")
    script_path = root / "submit_phase16.py"
    meta_path = root / "kernel-metadata.json"

    src = script_path.read_text(encoding="utf-8")
    ast.parse(src)
    assert "cluster_phi4_soup3_v22_v18r12_final" in src
    assert "cluster_q14_soup_v20_v18r_final" in src
    assert "cluster_mistral24b_soup_v20_v18r_final" in src
    assert "cluster_gemma4_31b_soup3_v21r_final" in src
    assert "gpu0_layers=26" in src
    assert "precopy=True" in src
    assert "features_384.csv" in src
    assert "prompt_group_ids=None" in src
    # Verify zero duplicate specialist reloads or slow Qwen27B in lean Phase 16
    assert "cluster_claude5_" not in src
    assert "cluster_gemflash_" not in src
    assert "run_qwen27b_nf4" not in src

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "phamtohng/ntl-phase-16-4-equal-bicluster-nf4"
    assert meta["title"] == "NTL Phase 16 4 Equal BiCluster NF4"
    assert meta["enable_internet"] == "false"
    assert meta["enable_gpu"] == "true"
    assert "chesteryuan/mistral-small-24b-base-2501-nf4" in meta["dataset_sources"]
    assert "naotaka1128/ntl-gemma4-31b-text-nf4/Transformers/default/1" in meta["model_sources"]
    assert "mistral-ai/mistral-small-24b/Transformers/mistral-small-24b-base-2501/1" not in meta["model_sources"]
