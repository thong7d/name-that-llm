"""Unit tests for Phase 3 Tầng 3 post-processing and Multi-Layer LoRA helpers."""

import numpy as np

from src.config import load_config
from src.models.llm_multilayer_lora import select_layer_indices
from src.postproc.pipeline import apply_soft_typography_filter, damped_soft_sinkhorn


def test_select_layer_indices_distinct_and_shallow_biased() -> None:
    qwen_layers = select_layer_indices(36)
    olmo_layers = select_layer_indices(32)
    assert len(qwen_layers) == 8
    assert len(olmo_layers) == 8
    assert qwen_layers[0] <= 3
    assert olmo_layers[0] <= 3
    assert qwen_layers == sorted(set(qwen_layers))
    assert olmo_layers == sorted(set(olmo_layers))


def test_soft_typography_filter_never_produces_nan_or_zero() -> None:
    cfg = load_config()
    labels = cfg["labels"]
    rng = np.random.default_rng(42)
    probs = rng.dirichlet(np.ones(18), size=3)
    texts = [
        "She said, “Hello world!” and it’s fine.",
        "This has a spaced — em-dash inside.",
        "Plain neutral passage without special quotes.",
    ]
    out = apply_soft_typography_filter(probs, texts, labels, cfg["lab_map"], penalty=0.15)
    assert np.all(np.isfinite(out))
    assert np.all(out > 0.0)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)


def test_damped_soft_sinkhorn_valid_and_bounded() -> None:
    rng = np.random.default_rng(9)
    probs = rng.dirichlet(np.array([5.0] + [0.5] * 17), size=100)
    out = damped_soft_sinkhorn(probs, alpha=0.30, rho=0.35)
    assert out.shape == (100, 18)
    assert np.all(np.isfinite(out))
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)
    # Column mean of weakest classes should increase relative to raw skewed predictions
    assert out.mean(axis=0).min() > probs.mean(axis=0).min()
