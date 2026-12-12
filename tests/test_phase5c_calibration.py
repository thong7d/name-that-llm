"""Unit tests for Phase 5C.1 Per-Model Temperature Scaling and Nested OOF Log-Loss Weighting."""

import numpy as np
from scipy.special import softmax
from sklearn.metrics import log_loss

from src.postproc.calibration import (
    apply_temperature,
    fit_nested_logloss_weights,
    fit_per_model_temperatures_oof,
)


def test_temperature_scaling_improves_overconfident_logloss() -> None:
    rng = np.random.default_rng(11)
    n, c = 200, 4
    y = rng.integers(0, c, size=n)
    folds = np.arange(n) % 5
    logits = rng.normal(0.0, 1.0, size=(n, c))
    logits[np.arange(n), y] += 1.5
    # Artificially over-confident (T=0.25)
    raw_probs = softmax(logits * 4.0, axis=1)

    temps, cal_list = fit_per_model_temperatures_oof([raw_probs], y, folds, n_classes=c)
    assert temps[0] > 1.5
    assert log_loss(y, cal_list[0]) < log_loss(y, raw_probs)
    assert np.allclose(apply_temperature(raw_probs, temps[0]).sum(axis=1), 1.0, atol=1e-6)


def test_nested_logloss_weights_respect_model_cap() -> None:
    rng = np.random.default_rng(21)
    n, c = 250, 4
    y = rng.integers(0, c, size=n)
    folds = np.arange(n) % 5
    logits1 = rng.normal(0.0, 0.8, size=(n, c))
    logits1[np.arange(n), y] += 2.0
    logits2 = rng.normal(0.0, 1.0, size=(n, c))
    logits2[np.arange(n), y] += 1.2
    p1 = softmax(logits1, axis=1)
    p2 = softmax(logits2, axis=1)

    w, blend = fit_nested_logloss_weights([p1, p2], y, folds, max_weights=[0.20, 1.0], n_classes=c)
    assert w[0] <= 0.20 + 1e-4
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert blend.shape == (n, c)
