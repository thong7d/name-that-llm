"""Unit tests for Phase 4 User-Prefix GLM routing, Dynamic Time Budget, and Guarded Blend."""

import numpy as np

from src.config import load_config
from src.models.glm_streaming import (
    DynamicTimeBudget,
    apply_guarded_glm_fable_blend,
    format_user_prefix,
    select_glm_priority_indices,
)


def test_format_user_prefix_contains_gmask_and_word_count() -> None:
    s = format_user_prefix("word " * 50)
    assert s.startswith("[gMASK]<|system|>Reasoning Effort: Low<|user|>")
    assert "about 50 words" in s
    assert "<|assistant|>" in s


def test_select_glm_priority_indices_orders_by_glm_mass() -> None:
    cfg = load_config()
    labels = cfg["labels"]
    l2i = {l: i for i, l in enumerate(labels)}
    probs = np.full((10, 18), 1.0 / 18.0)
    probs[7, l2i["glm-5.3"]] = 0.7
    probs[2, l2i["glm-5.3-flash"]] = 0.6
    top_idx = select_glm_priority_indices(probs, labels, top_frac=0.20)
    assert list(top_idx) == [7, 2]


def test_guarded_glm_fable_blend_touches_only_routed_rows() -> None:
    cfg = load_config()
    labels = cfg["labels"]
    rng = np.random.default_rng(3)
    s1 = rng.dirichlet(np.ones(18), size=8)
    g = rng.dirichlet(np.ones(18), size=8)
    mask = np.array([True, False, True, False, False, False, False, False])
    out = apply_guarded_glm_fable_blend(s1, g, mask, labels, glm_weight=0.4)
    assert np.allclose(out[~mask], s1[~mask], atol=1e-12)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)


def test_guarded_glm_fable_blend_handles_zero_integer_index() -> None:
    cfg = load_config()
    labels = cfg["labels"]
    rng = np.random.default_rng(7)
    s1 = rng.dirichlet(np.ones(18), size=3)
    g = rng.dirichlet(np.ones(18), size=3)
    idx_zero = np.array([0], dtype=np.int64)
    out = apply_guarded_glm_fable_blend(s1, g, idx_zero, labels, glm_weight=0.4)
    assert not np.allclose(out[0], s1[0], atol=1e-12)
    assert np.allclose(out[1:], s1[1:], atol=1e-12)


def test_dynamic_time_budget_respects_margin() -> None:
    budget = DynamicTimeBudget(max_total_seconds=100.0, safety_margin=0.10)
    assert budget.should_continue(estimated_next_step_seconds=10.0)
    assert not budget.should_continue(estimated_next_step_seconds=95.0)
