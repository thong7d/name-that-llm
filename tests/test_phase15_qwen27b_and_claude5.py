"""Unit tests for Phase 15 Qwen3.8-27B NF4 worker, Claude-5 specialist fusion, and submission metadata."""

import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from src.config import load_config
from src.inference.run_qwen27b_nf4 import (
    R27_LABELS_DEFAULT,
    align_r27_logits_to_probs,
    compute_dynamic_pack_size,
)
from src.models.bicluster_reader import apply_bicluster_family_specialist, log_softmax_np


def test_run_qwen27b_nf4_cli_help_without_torch():
    res = subprocess.run(
        [sys.executable, "-m", "src.inference.run_qwen27b_nf4", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--query-csv" in res.stdout
    assert "--wheels-assets" in res.stdout
    assert "--shard" in res.stdout


def test_align_r27_logits_to_competition_label_order():
    cfg = load_config("configs/competition.yaml")
    dst_labels = list(cfg["labels"])
    assert len(R27_LABELS_DEFAULT) == 18
    assert set(R27_LABELS_DEFAULT) == set(dst_labels)
    assert R27_LABELS_DEFAULT != dst_labels  # Verify permutation is non-trivial (Claude vs Gemini & GLM vs Qwen)

    logits = np.full((18, 18), -5.0, dtype=np.float32)
    for row_idx in range(18):
        logits[row_idx, row_idx] = 6.0

    aligned_logits, aligned_probs = align_r27_logits_to_probs(logits, R27_LABELS_DEFAULT, dst_labels, temp=1.0)
    assert aligned_logits.shape == (18, 18)
    assert aligned_probs.shape == (18, 18)
    assert np.allclose(aligned_probs.sum(axis=1), 1.0, atol=1e-6)
    for row_idx, expected_label in enumerate(R27_LABELS_DEFAULT):
        pred_label = dst_labels[int(np.argmax(aligned_probs[row_idx]))]
        assert pred_label == expected_label


def test_dynamic_pack_size_bounds():
    assert compute_dynamic_pack_size(64, 8) == 8
    assert compute_dynamic_pack_size(512, 8) == 3
    assert compute_dynamic_pack_size(2048, 8) == 1


def test_claude5_dual_specialist_preserves_family_mass():
    cfg = load_config("configs/competition.yaml")
    labels = list(cfg["labels"])
    c5_labels = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"]
    c5_idx = [labels.index(lbl) for lbl in c5_labels]
    non_c5_idx = [i for i in range(len(labels)) if i not in c5_idx]

    rng = np.random.default_rng(15)
    raw = rng.dirichlet(np.ones(len(labels)), size=10)
    rows = np.array([0, 2, 5, 7], dtype=np.int64)

    # Simulate two hot-cache specialists (Phi-4 + Qwen3-14B) strongly preferring claude-sonnet-5 (idx 4)
    p1 = log_softmax_np(np.tile(np.array([-2.0, -2.0, -2.0, -2.0, 4.0]), (len(rows), 1)))
    p2 = log_softmax_np(np.tile(np.array([-1.5, -2.5, -2.0, -1.0, 3.5]), (len(rows), 1)))
    c1 = np.zeros_like(p1)
    c2 = np.zeros_like(p2)
    multi = np.array([True, False, True, False], dtype=bool)

    updated, _ = apply_bicluster_family_specialist(
        raw, labels, c5_labels, 0.5 * (p1 + p2), 0.5 * (c1 + c2), multi, rows, lam=0.25, twin=0.15,
    )
    assert np.allclose(updated.sum(axis=1), 1.0, atol=1e-9)
    # Exact Claude-5 family total mass preserved on routed rows, non-Claude classes untouched
    assert np.allclose(updated[rows][:, c5_idx].sum(axis=1), raw[rows][:, c5_idx].sum(axis=1), atol=1e-8)
    assert np.allclose(updated[rows][:, non_c5_idx], raw[rows][:, non_c5_idx], atol=1e-8)
    # Unrouted rows untouched
    unrouted = [i for i in range(10) if i not in set(rows.tolist())]
    assert np.allclose(updated[unrouted], raw[unrouted], atol=1e-12)


def test_phase15_submission_script_and_metadata():
    root = Path("kaggle_notebooks/phase15_submit")
    script_path = root / "submit_phase15.py"
    meta_path = root / "kernel-metadata.json"

    src = script_path.read_text(encoding="utf-8")
    ast.parse(src)
    assert "run_isolated_qwen27b_nf4" in src
    assert "cluster_claude5_phi4_v23_soup_final" in src
    assert "cluster_claude5_q14_v23_soup_final" in src
    assert "features_384.csv" in src
    assert "prompt_group_ids=None" in src

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "phamtohng/ntl-phase-15-qwen27b-3bicluster-claude5"
    assert meta["title"] == "NTL Phase 15 Qwen27B 3BiCluster Claude5"
    assert meta["enable_internet"] == "false"
    assert meta["enable_gpu"] == "true"
    required_ds = {
        "phamtohng/ntl-repo",
        "stupidxie/ntl-v20-models",
        "nischaydnk/ntl-27b-adapters-pub",
        "nischaydnk/ntl-27b-nf4-shard1",
        "nischaydnk/ntl-27b-nf4-shard2",
        "nischaydnk/ntl-27b-nf4-shard3",
        "nischaydnk/ntl-27b-nf4-shard4",
        "takasuh168/qwen38-27b-nf4-name-that-llm",
        "lightningv08/ntl-olmo2-native24-final-inference-assets",
    }
    assert required_ds.issubset(set(meta["dataset_sources"]))
