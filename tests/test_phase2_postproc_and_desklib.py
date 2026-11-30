"""Unit tests for Phase 2 desklib key remapping, sibling residual mass invariance, and log-prob blend."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.make_folds import create_folds
from src.models.encoder_two_stage import remap_desklib_state_dict
from src.postproc.blend import blend_log_probs
from src.postproc.sibling_residual import cross_validated_sibling_residual


def test_remap_desklib_state_dict() -> None:
    sd = {
        "model.embeddings.word_embeddings.weight": "w0",
        "model.encoder.layer.0.attention.self.query_proj.weight": "w1",
        "classifier.weight": "c0",
        "pooler.dense.weight": "p0",
    }
    remapped = remap_desklib_state_dict(sd)
    assert "deberta.embeddings.word_embeddings.weight" in remapped
    assert "deberta.encoder.layer.0.attention.self.query_proj.weight" in remapped
    assert "classifier.weight" not in remapped
    assert "pooler.dense.weight" not in remapped


def test_sibling_residual_preserves_lab_probability_mass() -> None:
    cfg = load_config()
    labels = cfg["labels"]
    rng = np.random.default_rng(7)
    rows = []
    for p in range(10):
        for m in labels:
            rows.append({
                "id": f"{p}_{m}",
                "prompt_id": f"p_{p}",
                "text": f"Here is a “test” — passage for {m} on prompt {p} with extra words " * 3,
                "model": m,
            })
    folds_df = create_folds(pd.DataFrame(rows), valid_labels=labels, n_splits=5, seed=42)
    raw = rng.dirichlet(np.ones(18), size=len(folds_df))
    refined = cross_validated_sibling_residual(raw, folds_df, labels, cfg["lab_map"], max_alpha=0.08)

    assert np.allclose(refined.sum(axis=1), 1.0, atol=1e-6)
    l2i = {l: i for i, l in enumerate(labels)}
    for lab, models in cfg["lab_map"].items():
        idxs = [l2i[m] for m in models]
        assert np.allclose(raw[:, idxs].sum(axis=1), refined[:, idxs].sum(axis=1), atol=1e-6), f"Mass drift in {lab}"


def test_blend_log_probs_valid_distribution() -> None:
    rng = np.random.default_rng(1)
    p1 = rng.dirichlet(np.ones(18), size=10)
    p2 = rng.dirichlet(np.ones(18), size=10)
    blended = blend_log_probs([p1, p2], np.array([0.6, 0.4]))
    assert blended.shape == (10, 18)
    assert np.allclose(blended.sum(axis=1), 1.0, atol=1e-6)
    assert (blended >= 0).all()
