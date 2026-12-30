"""Unit tests for Phase 19: Kimi-K3 INT3 probe selection, mass-preserving pairwise update, typography guard, and metadata."""

import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.config import load_config
from src.inference.run_kimi_probe import (
    apply_kimi_probe_update,
    balanced_splits,
    select_kimi_probe_candidates,
)


def test_run_kimi_probe_cli_help_without_torch():
    res = subprocess.run(
        [sys.executable, "-m", "src.inference.run_kimi_probe", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--query-csv", "--queue-npy", "--out-npz", "--token-limit"):
        assert flag in res.stdout


def test_balanced_splits_balances_token_load():
    lengths = [500, 480, 300, 290, 120, 110]
    splits = balanced_splits(lengths, ["cuda:0", "cuda:1"])
    assert len(splits) == 2
    l0 = sum(lengths[i] for i in splits[0][1])
    l1 = sum(lengths[i] for i in splits[1][1])
    assert abs(l0 - l1) <= 20
    assert sorted(splits[0][1] + splits[1][1]) == [0, 1, 2, 3, 4, 5]


def test_select_kimi_probe_candidates_prioritizes_near_kimi_and_skips_glm_and_locked():
    cfg = load_config("configs/competition.yaml")
    labels = list(cfg["labels"])
    kimi = labels.index("kimi-k3")
    qwen = labels.index("qwen3.8-max")
    glm = labels.index("glm-5.3")
    luna = labels.index("gpt-5.6-luna")
    sol = labels.index("gpt-5.6-sol")

    z = np.full((5, len(labels)), -6.0, dtype=np.float64)
    # Row 0: close kimi vs qwen (near Kimi -> priority #1)
    z[0, qwen], z[0, kimi] = -0.5, -0.8
    # Row 1: locked near Kimi -> must be excluded
    z[1, qwen], z[1, kimi] = -0.5, -0.6
    # Row 2: GLM winner -> must be excluded
    z[2, glm], z[2, kimi] = -0.5, -0.7
    # Row 3: close gpt-5.6 sibling pair -> excluded from extra
    z[3, luna], z[3, sol] = -0.5, -0.7
    # Row 4: close non-GLM non-sibling pair -> extra candidate #2
    z[4, qwen], z[4, luna] = -0.5, -0.9

    locked = np.array([False, True, False, False, False])
    q = select_kimi_probe_candidates(z, labels, locked_mask=locked)
    assert q.tolist() == [0, 4]


def test_apply_kimi_probe_update_preserves_pair_mass_and_guards():
    cfg = load_config("configs/competition.yaml")
    labels = list(cfg["labels"])
    kimi = labels.index("kimi-k3")
    qwen = labels.index("qwen3.8-max")
    gem = labels.index("gemini-3.6-flash")

    n = 16
    probs = np.full((n, len(labels)), 0.005, dtype=np.float64)
    for i in range(n):
        probs[i, qwen] = 0.45
        probs[i, kimi] = 0.40
        probs[i] /= probs[i].sum()
    # Row 1 has top-2 (qwen, gemini-3.6-flash) with em-dash -> typography must block flip to gemini
    probs[1, kimi] = 0.005
    probs[1, gem] = 0.42
    probs[1] /= probs[1].sum()

    texts = ["Plain clean text without special dashes."] * n
    texts[1] = "This text has an em-dash—which forbids gemini."

    sel = np.arange(12, dtype=np.int64)
    probe = np.zeros((12, len(labels)), dtype=np.float64)
    probe[0, kimi] = 6.0  # flip row 0 to kimi (1/12 = 8.3% <= 25%)
    probe[1, gem] = 8.0   # blocked by em-dash typography rule

    updated, n_chg = apply_kimi_probe_update(
        probs, labels, texts, sel, probe, probe_weight=0.08, max_read_change_frac=0.25, max_global_change_frac=0.10
    )
    assert n_chg == 1
    assert updated[0].argmax() == kimi
    assert updated[1].argmax() == qwen  # blocked by em-dash
    assert np.allclose(updated.sum(axis=1), 1.0, atol=1e-9)
    # Exact pairwise mass preserved on row 0
    assert np.isclose(updated[0, qwen] + updated[0, kimi], probs[0, qwen] + probs[0, kimi], atol=1e-8)

    # Guard trips if >25% of read rows flip
    extreme = np.zeros((12, len(labels)), dtype=np.float64)
    extreme[:, kimi] = 10.0
    with pytest.raises(RuntimeError, match="exceeding guard"):
        apply_kimi_probe_update(probs, labels, texts, sel, extreme, probe_weight=0.10, max_read_change_frac=0.25)


def test_phase19_submission_script_and_metadata():
    root = Path("kaggle_notebooks/phase19_submit")
    script_path = root / "submit_phase19.py"
    meta_path = root / "kernel-metadata.json"

    src = script_path.read_text(encoding="utf-8")
    ast.parse(src)
    assert "run_kimi_probe_stage" in src
    assert "run_clm_gpt4_stage" in src
    assert "run_qwen27b_nf4" not in src  # Slow 27B dropped to prevent budget starvation
    assert "prompt_dp_mix=0.35" in src
    assert "s_multi, s_single = 0.70, 0.50" in src

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "phamtohng/ntl-phase-19-4bicluster-clmgpt4-kimik3"
    assert meta["title"] == "NTL Phase 19 4BiCluster CLMGPT4 KimiK3"
    assert meta["enable_internet"] == "false"
    assert meta["enable_gpu"] == "true"
    assert "siddhantrajhans/name-that-llm-pipeline-code" in meta["dataset_sources"]
    assert "siddhantrajhans/name-that-llm-pipeline-weights" in meta["dataset_sources"]
    assert "nischaydnk/ntl-27b-adapters-pub" not in meta["dataset_sources"]
    kimi_parts = [m for m in meta["model_sources"] if "kimi-k3-int3-t4" in m]
    assert len(kimi_parts) == 8
    assert "andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p7/2" in kimi_parts
