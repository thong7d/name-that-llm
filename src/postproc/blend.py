"""Nelder-Mead Log-Probability Ensemble Optimizer (maximizing OOF k=2 Balanced Accuracy)."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from src.eval.metrics import evaluate_oof_simulated_test


def blend_log_probs(probs_list: list[np.ndarray], weights: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute weighted geometric mean (log-probability blend) across models."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    if w.sum() <= 0:
        w = np.ones(len(probs_list), dtype=np.float64)
    w /= w.sum()

    log_sum = np.zeros_like(probs_list[0], dtype=np.float64)
    for wi, p in zip(w, probs_list):
        if wi > 0:
            log_sum += wi * np.log(np.clip(p, eps, 1.0))
    return softmax(log_sum, axis=1)


def optimize_log_prob_weights(
    oof_list: list[np.ndarray],
    y_true: np.ndarray,
    prompt_ids: np.ndarray,
    k: int = 2,
    n_seeds: int = 40,
) -> tuple[np.ndarray, float]:
    """Optimize non-negative log-probability weights via Nelder-Mead on OOF k=2."""
    n_models = len(oof_list)
    if n_models == 1:
        score, _ = evaluate_oof_simulated_test(y_true, prompt_ids, oof_list[0], k=k, n_seeds=n_seeds)
        return np.array([1.0]), score

    def objective(raw_w: np.ndarray) -> float:
        w = np.maximum(raw_w, 0.0)
        if w.sum() <= 1e-8:
            return 0.0
        blended = blend_log_probs(oof_list, w)
        score, _ = evaluate_oof_simulated_test(y_true, prompt_ids, blended, k=k, n_seeds=n_seeds)
        return -score

    init_w = np.ones(n_models, dtype=np.float64) / n_models
    res = minimize(objective, init_w, method="Nelder-Mead", options={"maxiter": 150, "xatol": 1e-3})
    best_w = np.maximum(res.x, 0.0)
    if best_w.sum() <= 1e-8:
        best_w = init_w
    best_w /= best_w.sum()

    final_probs = blend_log_probs(oof_list, best_w)
    final_score, _ = evaluate_oof_simulated_test(y_true, prompt_ids, final_probs, k=k, n_seeds=100)
    return best_w, final_score
