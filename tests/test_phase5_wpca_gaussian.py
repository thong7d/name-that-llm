"""Unit tests for Phase 5B Multi-Layer Hidden-State Whitened-PCA Gaussian Head."""

import numpy as np

from src.models.wpca_gaussian import WPCAGaussianHead, fit_predict_wpca_gaussian_cv


def test_wpca_gaussian_head_separates_clusters_and_roundtrips() -> None:
    rng = np.random.default_rng(42)
    n_classes = 6
    per_class = 40
    dim = 64
    means = rng.normal(0.0, 2.5, size=(n_classes, dim))
    X = np.vstack([means[c] + rng.normal(0.0, 1.0, size=(per_class, dim)) for c in range(n_classes)])
    y = np.repeat(np.arange(n_classes), per_class)

    head = WPCAGaussianHead(n_components=24, temperature=1.0).fit(X, y)
    probs = head.predict_proba(X)
    assert probs.shape == (len(y), n_classes)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert (probs.argmax(axis=1) == y).mean() > 0.95

    restored = WPCAGaussianHead.from_state_dict(head.state_dict())
    assert np.allclose(restored.predict_proba(X), probs, atol=1e-10)


def test_fit_predict_wpca_gaussian_cv_shapes_and_accuracy() -> None:
    rng = np.random.default_rng(7)
    n_classes = 4
    per_class = 30
    dim = 48
    means = rng.normal(0.0, 2.0, size=(n_classes, dim))
    X = np.vstack([means[c] + rng.normal(0.0, 1.0, size=(per_class, dim)) for c in range(n_classes)])
    y = np.repeat(np.arange(n_classes), per_class)
    folds = np.arange(len(y)) % 5
    X_test = means + rng.normal(0.0, 0.5, size=(n_classes, dim))

    oof, test_p = fit_predict_wpca_gaussian_cv(X, y, folds, test_embeddings=X_test, n_components=16)
    assert oof.shape == (len(y), n_classes)
    assert test_p is not None and test_p.shape == (n_classes, n_classes)
    assert (oof.argmax(axis=1) == y).mean() > 0.90
