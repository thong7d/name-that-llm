"""Unit tests for Phase 12 Bi-Cluster reader helpers, pb115 GLM feature parity, gated sibling residual, and submission script."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.models.bicluster_reader import build_cluster, make_clusters, make_packs, split_long_answers
from src.models.glm_streaming import build_pb115_matrix, extract_pb115_paired_features
from src.postproc.sibling_residual import GatedSiblingStyleResidual

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_bicluster_clustering_and_packing() -> None:
    groups = np.array([0, 0, 0, 0, 0, 1, 1, 2], dtype=np.int32)
    n_tok = [100, 120, 110, 90, 80, 200, 210, 50]
    clusters = make_clusters(groups, n_tok, max_k=4, max_tokens=1000, overhead=12)
    flat = sorted(i for cl in clusters for i in cl)
    assert flat == list(range(len(groups)))
    assert all(len(cl) <= 4 for cl in clusters)

    cfg = {"header_ids": [1, 2], "open_ids_list": [[10], [11], [12], [13]], "close_ids": [20, 21]}
    ids, spans = build_cluster(cfg, [[5, 6, 7], [8, 9]])
    assert len(spans) == 2
    assert ids[spans[0][0] : spans[0][1]] == [5, 6, 7]
    assert ids[spans[1][0] : spans[1][1]] == [8, 9]
    assert ids[spans[0][2]] == 21 and ids[spans[1][2]] == 21

    enc, tails = split_long_answers([[1, 2, 3, 4, 5], [6, 7]], capacity=2)
    assert len(enc) == 4
    assert tails == {0: [0, 2, 3]}
    packs = make_packs([100, 200, 150, 90], max_tokens=260)
    assert sorted(i for p in packs for i in p) == [0, 1, 2, 3]


def test_pb115_paired_features_exact_parity_if_present() -> None:
    e11_dir = PROJECT_ROOT / "data" / "external" / "e11b_audit"
    glm_dir = PROJECT_ROOT / "data" / "external" / "glm53_train"
    if not (e11_dir / "pb115_spec.json").exists():
        return
    spec = json.loads((e11_dir / "pb115_spec.json").read_text(encoding="utf-8"))
    tr_f = pd.read_csv(e11_dir / "pb115_flash_features.csv")
    tr_g = pd.read_csv(e11_dir / "pb115_glm53_features.csv")
    tr_p = pd.read_parquet(e11_dir / "pb115_paired_token_features.parquet")
    ids = tr_f["id"].astype(str).tolist()[:50]
    mat = build_pb115_matrix(tr_f, tr_g, tr_p, ids, spec["features_54"], spec["features_61"])
    assert mat.shape == (50, 115)
    assert np.isfinite(mat).all()

    if (glm_dir / "glm53flash_prefix_scores.npz").exists():
        ext = extract_pb115_paired_features(
            str(glm_dir / "glm53flash_prefix_scores.npz"),
            str(glm_dir / "glm53_prefix_scores.npz"),
        )
        for col in spec["features_61"]:
            assert col in ext.columns


def test_extract_pb115_handles_object_dtype_ids(tmp_path: Path) -> None:
    """Regression test for Phase 12 v1: ntl-segrun writes pandas object-dtype ids into .npz archives."""
    ids_obj = np.array(["row_a", "row_b"], dtype=object)
    scores = np.array(
        [[-1.0, 2.0, 5.0, 0.0], [-2.0, 1.0, 2.0, 3.0], [-0.5, 1.8, 4.0, 1.0], [-1.5, 2.2, 6.0, 0.0]],
        dtype=np.float32,
    )
    offsets = np.array([0, 2, 4], dtype=np.int64)
    f_path = tmp_path / "flash_scores.npz"
    g_path = tmp_path / "glm53_scores.npz"
    np.savez_compressed(f_path, ids=ids_obj, scores=scores, offsets=offsets)
    np.savez_compressed(g_path, ids=ids_obj, scores=scores * 0.9, offsets=offsets)
    df = extract_pb115_paired_features(str(f_path), str(g_path))
    assert len(df) == 2
    assert df["id"].tolist() == ["row_a", "row_b"]
    assert df.shape[1] == 62  # id + 61 paired features


def test_gated_sibling_residual_preserves_family_mass() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "competition.yaml")
    labels = cfg["labels"]
    rng = np.random.default_rng(42)
    n = 180
    y = np.tile(np.arange(len(labels)), n // len(labels))
    texts = [f"Sample passage number {i} — however, we might also consider it! ({i % 7})" for i in range(n)]
    base_p = rng.dirichlet(np.ones(len(labels)), size=n)

    model = GatedSiblingStyleResidual(labels=labels, lab_map=cfg["lab_map"], strength=0.10, C=0.03)
    model.fit(texts, y)
    out = model.transform(base_p, texts)
    assert out.shape == base_p.shape
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)
    # Family mass preservation check
    l2i = {l: i for i, l in enumerate(labels)}
    for models in cfg["lab_map"].values():
        idxs = [l2i[m] for m in models]
        assert np.allclose(out[:, idxs].sum(axis=1), base_p[:, idxs].sum(axis=1), atol=1e-6)


def test_phase12_cli_and_submission_metadata() -> None:
    res1 = subprocess.run(
        [sys.executable, "-m", "src.inference.run_branch", "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "qwen3_emb_8b_groups" in res1.stdout

    res2 = subprocess.run(
        [sys.executable, "-m", "src.inference.run_bicluster", "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--ckpt-dir" in res2.stdout

    sub_dir = PROJECT_ROOT / "kaggle_notebooks" / "phase12_submit"
    source = (sub_dir / "submit_phase12.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "qwen3_emb_8b_groups" in source
    assert "bicl_phi4" in source and "bicl_q14" in source

    meta = json.loads((sub_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == "submit_phase12.py"
    assert meta["enable_internet"] == "false"
    assert "stupidxie/ntl-v24-assets" in meta["dataset_sources"]
    assert "lumibee/ntl-prefixb-full-115" in meta["dataset_sources"]
    assert "jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1" in meta["model_sources"]
