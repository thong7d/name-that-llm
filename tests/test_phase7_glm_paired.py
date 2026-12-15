"""Tests for Phase 7.3 token-aligned paired GLM feature extraction and hybrid CV."""

from pathlib import Path
import numpy as np
import pytest

from src.models.glm_streaming import extract_paired_token_features, fit_predict_glm_hybrid_cv


def test_extract_paired_token_features_and_hybrid_cv(tmp_path: Path) -> None:
    rng = np.random.default_rng(73)
    n_rows = 30
    ids = np.array([f"id_{i}" for i in range(n_rows)], dtype=object)
    lens = rng.integers(25, 60, size=n_rows)
    offsets = np.zeros(n_rows + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens)
    total_tok = int(offsets[-1])

    f_scores = np.column_stack([
        rng.normal(-2.0, 1.0, size=total_tok),
        rng.uniform(0.5, 4.5, size=total_tok),
        rng.uniform(2.0, 10.0, size=total_tok),
        rng.integers(0, 50, size=total_tok),
    ]).astype(np.float32)
    g_scores = np.column_stack([
        rng.normal(-1.8, 1.0, size=total_tok),
        rng.uniform(0.5, 4.5, size=total_tok),
        rng.uniform(2.0, 10.0, size=total_tok),
        rng.integers(0, 50, size=total_tok),
    ]).astype(np.float32)

    f_path = tmp_path / "flash_scores.npz"
    g_path = tmp_path / "glm53_scores.npz"
    np.savez(f_path, ids=ids, scores=f_scores, offsets=offsets)
    np.savez(g_path, ids=ids, scores=g_scores, offsets=offsets)

    df = extract_paired_token_features(str(f_path), str(g_path))
    assert len(df) == n_rows
    assert "pair:dlp_he25" in df.columns
    assert "pair:dlp_early_shift" in df.columns
    feat_cols = [c for c in df.columns if c != "id"]
    X = df[feat_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(X).all()

    y = np.arange(n_rows) % 3
    folds = np.arange(n_rows) % 5
    oof, test_p = fit_predict_glm_hybrid_cv(X, y, folds, test_features=X[:5], C=0.1)
    assert oof.shape == (n_rows, 3)
    assert test_p is not None and test_p.shape == (5, 3)
    assert np.allclose(oof.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(test_p.sum(axis=1), 1.0, atol=1e-6)
