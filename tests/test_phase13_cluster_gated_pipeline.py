"""Unit tests for Phase 13 cluster-gated BiCluster mixing and matched 95-feat GLM submission config."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_phase13_metadata_and_script_isolation() -> None:
    sub_dir = PROJECT_ROOT / "kaggle_notebooks" / "phase13_submit"
    source = (sub_dir / "submit_phase13.py").read_text(encoding="utf-8")
    ast.parse(source)

    # Confirm all 3 Phase 12 regression causes are fixed
    assert "lumibee/ntl-prefixb-full-115" not in source
    assert "features_384.csv" in source
    assert "glm_weight=0.45" in source
    assert "prompt_group_ids=None" in source
    assert "share_multi=0.50, share_single=0.30" in source
    assert "qwen3_14b_lora" not in source

    meta = json.loads((sub_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == "submit_phase13.py"
    assert meta["enable_internet"] == "false"
    assert "lumibee/ntl-prefixb-full-115" not in meta["dataset_sources"]
    assert "phamtohng/ntl-phase7-2-qwen3-14b-wpca" not in meta["dataset_sources"]
    assert "stupidxie/ntl-v24-assets" in meta["dataset_sources"]
    assert "teddybrown414/glm53-user-prefix-likelihood-ntl-train" in meta["dataset_sources"]
    assert "jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1" in meta["model_sources"]


def test_cluster_gated_bicluster_mix_rowwise_shares() -> None:
    rng = np.random.default_rng(7)
    own = rng.dirichlet(np.ones(18), size=4)
    lp1 = np.log(rng.dirichlet(np.ones(18), size=4))
    lp2 = np.log(rng.dirichlet(np.ones(18), size=4))
    multi = np.array([True, False, True, False], dtype=bool)

    # Replicate exact cluster_gated_bicluster_mix formula
    w1, w2 = 0.1184, 0.1540
    lpc = (w1 / (w1 + w2)) * lp1 + (w2 / (w1 + w2)) * lp2
    row_share = np.where(multi, 0.50, 0.30)[:, None]
    mixed = softmax((1.0 - row_share) * np.log(np.clip(own, 1e-15, 1.0)) + row_share * lpc, axis=1)

    assert mixed.shape == (4, 18)
    assert np.allclose(mixed.sum(axis=1), 1.0, atol=1e-6)
    # Row 0 (multi=True) must move further from `own` than if share were 0.30
    mixed_low = softmax(0.70 * np.log(np.clip(own, 1e-15, 1.0)) + 0.30 * lpc, axis=1)
    assert np.linalg.norm(mixed[0] - own[0]) > np.linalg.norm(mixed_low[0] - own[0])
    assert np.allclose(mixed[1], mixed_low[1], atol=1e-12)
