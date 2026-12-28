"""Unit tests for Phase 17: Class-LM GPT-4 worker, Sibling Collision assignment, and submission metadata."""

import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.config import load_config
from src.inference.run_classlm_gpt4 import (
    CLM_GPT4_LABELS,
    apply_clm_gpt4_update,
    clm_head_proba,
    extract_clm_tag_features,
)
from src.postproc.sibling_collision import DEFAULT_SIBLING_LIMITS, assign_sibling_collisions


def test_run_classlm_gpt4_cli_help_without_torch():
    res = subprocess.run(
        [sys.executable, "-m", "src.inference.run_classlm_gpt4", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--base-dir", "--assets-dir", "--train-csv", "--query-csv", "--out-npz"):
        assert flag in res.stdout


def test_extract_clm_tag_features_shape_and_head_proba():
    rng = np.random.default_rng(17)
    lp = rng.normal(loc=-2.5, scale=0.8, size=(4, 128))
    feats = extract_clm_tag_features(lp)
    assert feats.shape == (54,)
    assert np.isfinite(feats).all()

    head = {
        "mean": np.zeros(54).tolist(),
        "scale": np.ones(54).tolist(),
        "coef": rng.normal(scale=0.05, size=(4, 54)).tolist(),
        "intercept": [0.0, 0.0, 0.0, 0.0],
    }
    p = clm_head_proba(feats[None, :], head)
    assert p.shape == (1, 4)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-9)


def test_apply_clm_gpt4_update_preserves_family_mass_and_enforces_guard():
    cfg = load_config("configs/competition.yaml")
    labels = list(cfg["labels"])
    gpt_idx = [labels.index(lbl) for lbl in CLM_GPT4_LABELS]
    non_gpt_idx = [i for i in range(len(labels)) if i not in gpt_idx]

    rng = np.random.default_rng(42)
    base = rng.dirichlet(np.ones(len(labels)), size=12)
    # Give rows 0..9 strong gpt-5.5 lead so small CLM adjustments stay under 25% changed
    for i in range(10):
        base[i] = np.full(len(labels), 0.01)
        base[i, gpt_idx[0]] = 0.50
        base[i, gpt_idx[1]] = 0.25
        base[i, gpt_idx[2]] = 0.06
        base[i, gpt_idx[3]] = 0.05
        base[i] /= base[i].sum()

    rows = np.arange(10, dtype=np.int64)
    clm_p = np.tile(np.array([0.55, 0.30, 0.10, 0.05]), (10, 1))
    clm_p[0] = np.array([0.05, 0.85, 0.05, 0.05])  # flip only row 0 -> 10% <= 25%

    updated, n_chg, share = apply_clm_gpt4_update(base, labels, rows, clm_p, clm_weight=0.60, max_changed_share=0.25)
    assert n_chg == 1
    assert share == pytest.approx(0.10)
    assert np.allclose(updated.sum(axis=1), 1.0, atol=1e-9)
    assert np.allclose(updated[rows][:, gpt_idx].sum(axis=1), base[rows][:, gpt_idx].sum(axis=1), atol=1e-8)
    assert np.allclose(updated[rows][:, non_gpt_idx], base[rows][:, non_gpt_idx], atol=1e-8)

    # Guard trips when > 25% of >=8 rows flip
    extreme_clm = np.tile(np.array([0.01, 0.97, 0.01, 0.01]), (10, 1))
    with pytest.raises(RuntimeError, match="max 25.0%"):
        apply_clm_gpt4_update(base, labels, rows, extreme_clm, clm_weight=0.90, max_changed_share=0.25)


def test_assign_sibling_collisions_resolves_duplicate_and_respects_lock():
    cfg = load_config("configs/competition.yaml")
    labels = list(cfg["labels"])
    luna = labels.index("gpt-5.6-luna")
    sol = labels.index("gpt-5.6-sol")

    n = 40
    z = np.full((n, len(labels)), -6.0, dtype=np.float64)
    # Put two lexically similar passages in prompt group 0 both predicting gpt-5.6-luna, with row 1 close to sol
    z[0, luna] = -0.10
    z[0, sol] = -1.20
    z[1, luna] = -0.20
    z[1, sol] = -0.35
    for i in range(2, n):
        z[i, i % len(labels)] = -0.1

    texts = [
        "Quantum entanglement connects two distant particles instantaneously across space.",
        "Quantum entanglement connects two distant particles immediately across space.",
    ] + [f"Unrelated passage topic number {i} with distinct vocabulary alpha{i}." for i in range(2, n)]
    groups = np.array([0, 0] + list(range(1, n - 1)), dtype=np.int32)

    preds, changed = assign_sibling_collisions(z, labels, texts, groups, limits=DEFAULT_SIBLING_LIMITS)
    assert changed == 1
    assert preds[0] == luna
    assert preds[1] == sol

    # Locking row 1 prevents reassignment
    locked = np.zeros(n, dtype=bool)
    locked[1] = True
    preds_locked, changed_locked = assign_sibling_collisions(
        z, labels, texts, groups, locked_mask=locked, limits=DEFAULT_SIBLING_LIMITS
    )
    assert changed_locked == 0
    assert preds_locked[1] == luna


def test_phase17_submission_script_and_metadata():
    root = Path("kaggle_notebooks/phase17_submit")
    script_path = root / "submit_phase17.py"
    meta_path = root / "kernel-metadata.json"

    src = script_path.read_text(encoding="utf-8")
    ast.parse(src)
    assert "run_isolated_qwen27b_nf4" in src
    assert "run_clm_gpt4_stage" in src
    assert "assign_sibling_collisions" in src
    assert "cluster_gemma4_31b_soup3_v21r_final" in src
    assert "precopy=True" in src
    assert "prompt_dp_mix=0.0" in src

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "phamtohng/ntl-phase-17-qwen27b-4bicluster-clmgpt4"
    assert meta["title"] == "NTL Phase 17 Qwen27B 4BiCluster CLMGPT4"
    assert meta["enable_internet"] == "false"
    assert meta["enable_gpu"] == "true"
    required_ds = {
        "phamtohng/ntl-repo",
        "chesteryuan/mistral-small-24b-base-2501-nf4",
        "nischaydnk/ntl-27b-adapters-pub",
        "nischaydnk/ntl-27b-nf4-shard1",
        "nischaydnk/ntl-27b-nf4-shard4",
        "takasuh168/qwen38-27b-nf4-name-that-llm",
        "sanpier/ntl-classlm-gpt4",
    }
    assert required_ds.issubset(set(meta["dataset_sources"]))
    assert "naotaka1128/ntl-gemma4-31b-text-nf4/Transformers/default/1" in meta["model_sources"]
    assert "qwen-lm/qwen-3/Transformers/4b-base/1" in meta["model_sources"]
