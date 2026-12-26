"""Unit tests for Phase 14 3-Family Bi-Cluster (Mistral-24B NF4) and mass-preserving Gemini-Flash specialist."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.config import load_config
from src.models.bicluster_reader import apply_bicluster_family_specialist

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_apply_bicluster_family_specialist_preserves_mass_and_unrouted_rows() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "competition.yaml")
    labels = cfg["labels"]
    fam = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
    l2i = {l: i for i, l in enumerate(labels)}
    fam_idx = [l2i[l] for l in fam]

    rng = np.random.default_rng(123)
    probs = rng.dirichlet(np.ones(len(labels)), size=6)
    rows = np.array([0, 2, 4], dtype=np.int64)
    plain_lp = np.log(np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]))
    cent_lp = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.7, 0.2], [0.2, 0.1, 0.7]]))
    multi = np.array([True, False, True], dtype=bool)

    out, _ = apply_bicluster_family_specialist(
        probs, labels, fam, plain_lp, cent_lp, multi, rows, lam=0.25, twin=0.15
    )
    assert out.shape == probs.shape
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)
    # Unrouted rows remain byte-for-byte identical
    for r in (1, 3, 5):
        assert np.allclose(out[r], probs[r], atol=1e-12)
    # Routed rows preserve exact Gemini-Flash total family mass and all non-Flash classes
    non_fam = [i for i in range(len(labels)) if i not in fam_idx]
    for r in rows:
        assert np.isclose(out[r, fam_idx].sum(), probs[r, fam_idx].sum(), atol=1e-6)
        assert np.allclose(out[r, non_fam], probs[r, non_fam], atol=1e-6)


def test_run_bicluster_accepts_target_labels_and_phase14_metadata() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "src.inference.run_bicluster", "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--target-labels" in res.stdout

    sub_dir = PROJECT_ROOT / "kaggle_notebooks" / "phase14_submit"
    source = (sub_dir / "submit_phase14.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "cluster_mistral24b_soup_v20_v18r_final" in source
    assert "cluster_gemflash_phi4_soup3_v22_v18r_final" in source
    assert "features_384.csv" in source
    assert "prompt_group_ids=None" in source

    meta = json.loads((sub_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == "submit_phase14.py"
    assert meta["enable_internet"] == "false"
    assert "stupidxie/ntl-v24-assets" in meta["dataset_sources"]
    assert "stupidxie/ntl-v20-models" in meta["dataset_sources"]
    assert "mistral-ai/mistral-small-24b/Transformers/mistral-small-24b-base-2501/1" in meta["model_sources"]
    assert "lumibee/ntl-prefixb-full-115" not in meta["dataset_sources"]
