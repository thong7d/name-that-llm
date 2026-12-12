"""Phase 5C.1: Per-Model Temperature Scaling + Nested OOF Log-Loss Simplex Weighting."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.metrics import log_loss


def apply_temperature(probs: np.ndarray, temperature: float, eps: float = 1e-12) -> np.ndarray:
    """Apply temperature scaling to a probability matrix in log-probability space."""
    logp = np.log(np.clip(probs, eps, 1.0))
    return softmax(logp / max(float(temperature), 1e-4), axis=1)


def fit_per_model_temperatures_oof(
    oof_list: list[np.ndarray],
    y_true: np.ndarray,
    folds: np.ndarray,
    n_classes: int = 18,
    eps: float = 1e-12,
) -> tuple[list[float], list[np.ndarray]]:
    """Fit nested OOF temperature T_m per model minimizing log-loss and return (mean_T, cal_oof_list)."""
    unique_folds = sorted(np.unique(folds))
    labels = list(range(n_classes))
    mean_temps: list[float] = []
    cal_oofs: list[np.ndarray] = []

    for m in oof_list:
        logp = np.log(np.clip(m, eps, 1.0))
        cal = np.zeros_like(m, dtype=np.float64)
        t_folds: list[float] = []
        for f in unique_folds:
            tr = folds != f
            va = folds == f
            res = minimize_scalar(
                lambda t: log_loss(y_true[tr], softmax(logp[tr] / t, axis=1), labels=labels),
                bounds=(0.1, 10.0),
                method="bounded",
            )
            t_f = float(res.x)
            t_folds.append(t_f)
            cal[va] = softmax(logp[va] / t_f, axis=1)
        mean_temps.append(float(np.mean(t_folds)))
        cal_oofs.append(cal)

    return mean_temps, cal_oofs


def fit_nested_logloss_weights(
    cal_oof_list: list[np.ndarray],
    y_true: np.ndarray,
    folds: np.ndarray,
    max_weights: list[float] | None = None,
    n_classes: int = 18,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit nested OOF simplex log-prob blend weights minimizing log-loss with optional per-model caps."""
    n_models = len(cal_oof_list)
    unique_folds = sorted(np.unique(folds))
    labels = list(range(n_classes))
    caps = max_weights if max_weights is not None else [1.0] * n_models
    bounds = [(0.0, float(c)) for c in caps]
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    init_w = np.array([min(1.0 / n_models, c) for c in caps], dtype=np.float64)
    init_w /= max(init_w.sum(), eps)

    oof_blend = np.zeros_like(cal_oof_list[0], dtype=np.float64)
    w_folds = []
    logs_all = [np.log(np.clip(m, eps, 1.0)) for m in cal_oof_list]

    for f in unique_folds:
        tr = folds != f
        va = folds == f
        l_tr = [lp[tr] for lp in logs_all]
        l_va = [lp[va] for lp in logs_all]

        def obj(w: np.ndarray) -> float:
            ws = np.maximum(w, 0.0)
            ws /= max(ws.sum(), eps)
            logits = sum(wi * lt for wi, lt in zip(ws, l_tr))
            return float(log_loss(y_true[tr], softmax(logits, axis=1), labels=labels))

        res = minimize(obj, init_w, method="SLSQP", bounds=bounds, constraints=cons)
        wf = np.maximum(res.x, 0.0)
        wf /= max(wf.sum(), eps)
        w_folds.append(wf)
        oof_blend[va] = softmax(sum(wi * lv for wi, lv in zip(wf, l_va)), axis=1)

    mean_w = np.mean(w_folds, axis=0)
    mean_w /= max(mean_w.sum(), eps)
    return mean_w, oof_blend
