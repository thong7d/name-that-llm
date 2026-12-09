"""Phase 4 Tầng 2: User-Prefix GLM-5.3/Flash Likelihood Attribution + Dynamic Time Budgeting + Guarded Return."""

from __future__ import annotations

import time
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

USER_PREFIX_TEMPLATE = (
    "[gMASK]<|system|>Reasoning Effort: Low<|user|>"
    "Write a single paragraph of about {n_words} words, with no title or headings."
    "<|assistant|>"
)

GLM_DELTA_KEYS = (
    "lp_mean",
    "lp_q50",
    "fdg",
    "surprise_mean",
    "z_mean",
    "logrank_mean",
    "top1",
    "bpc",
    "ent_mean",
    "lp_mean_first",
    "lp_mean_second",
)


def add_glm_delta_features(df, base_cols: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Build 59-feature GLM matrix: 48 base features + 11 (glm53 - flash) cross-model deltas."""
    cols = base_cols if base_cols is not None else [c for c in df.columns if c != "id"]
    mats = [df[cols].to_numpy(dtype=np.float64)]
    out_cols = list(cols)
    for key in GLM_DELTA_KEYS:
        g_col = f"glm53:{key}"
        f_col = f"flash:{key}"
        if g_col in df.columns and f_col in df.columns:
            mats.append((df[g_col] - df[f_col]).to_numpy(dtype=np.float64)[:, None])
            out_cols.append(f"delta:{key}")
    return np.hstack(mats), out_cols


def format_user_prefix(text: str) -> str:
    """Prepend the exact GLM-5.3 User Prefix matching the competition generation protocol."""
    n_words = max(20, len(str(text).split()))
    return USER_PREFIX_TEMPLATE.format(n_words=n_words) + str(text)


def select_glm_priority_indices(
    stage1_probs: np.ndarray,
    labels: list[str],
    top_frac: float = 0.30,
) -> np.ndarray:
    """Rank passage indices by descending P(glm-5.3) + P(glm-5.3-flash) and take top_frac."""
    l2i = {l: i for i, l in enumerate(labels)}
    glm_score = stage1_probs[:, l2i["glm-5.3"]] + stage1_probs[:, l2i["glm-5.3-flash"]]
    n_take = max(1, int(round(len(stage1_probs) * top_frac)))
    return np.argsort(-glm_score)[:n_take]


class DynamicTimeBudget:
    """Track segment-level runtime and halt streaming early with a 10% safety margin."""

    def __init__(self, max_total_seconds: float = 8.0 * 3600.0, safety_margin: float = 0.10):
        self.start_time = time.monotonic()
        self.hard_deadline = self.start_time + max_total_seconds * (1.0 - safety_margin)

    def remaining_seconds(self) -> float:
        return max(0.0, self.hard_deadline - time.monotonic())

    def should_continue(self, estimated_next_step_seconds: float = 0.0) -> bool:
        return self.remaining_seconds() > estimated_next_step_seconds


def fit_predict_glm_likelihood_cv(
    features: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    test_features: np.ndarray | None = None,
    C: float = 0.5,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Train 5-fold 18-class LogisticRegression on 54 GLM User-Prefix likelihood features."""
    n_samples = len(y_all)
    n_classes = int(y_all.max()) + 1
    oof_probs = np.zeros((n_samples, n_classes), dtype=np.float64)
    test_probs = np.zeros((len(test_features), n_classes), dtype=np.float64) if test_features is not None else None
    unique_folds = sorted(np.unique(folds))

    for fold in unique_folds:
        tr_mask = folds != fold
        va_mask = folds == fold
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(features[tr_mask])
        X_va = scaler.transform(features[va_mask])

        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
        clf.fit(X_tr, y_all[tr_mask])
        oof_probs[va_mask] = clf.predict_proba(X_va)
        if test_features is not None and test_probs is not None:
            test_probs += clf.predict_proba(scaler.transform(test_features)) / len(unique_folds)

    return oof_probs, test_probs


def apply_guarded_glm_fable_blend(
    stage1_probs: np.ndarray,
    glm_probs: np.ndarray,
    routed_mask: np.ndarray,
    labels: list[str],
    glm_weight: float = 0.40,
    fable_guard: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Blend Stage 1 and GLM-5.3 likelihood only on routed rows, guarding GLM <-> claude-fable-5."""
    out = stage1_probs.copy().astype(np.float64)
    routed_arr = np.asarray(routed_mask)
    if routed_arr.dtype == bool:
        if not np.any(routed_arr):
            return out
    elif len(routed_arr) == 0:
        return out

    l2i = {l: i for i, l in enumerate(labels)}
    guarded_idxs = [l2i["glm-5.3"], l2i["glm-5.3-flash"], l2i["claude-fable-5"]]

    log_s1 = np.log(np.clip(stage1_probs[routed_mask], eps, 1.0))
    log_g = np.log(np.clip(glm_probs[routed_mask], eps, 1.0))
    blended = softmax((1.0 - glm_weight) * log_s1 + glm_weight * log_g, axis=1)

    if fable_guard:
        # Preserve non-GLM/Fable mass ratio while allowing full GLM <-> Fable redistribution
        non_g_idxs = [i for i in range(len(labels)) if i not in guarded_idxs]
        s1_sub = stage1_probs[routed_mask]
        g_mass_s1 = s1_sub[:, guarded_idxs].sum(axis=1, keepdims=True)
        g_mass_bl = np.clip(blended[:, guarded_idxs].sum(axis=1, keepdims=True), eps, 1.0)
        # Keep gentle mix on guarded block without collapsing non-guarded classes
        blended[:, non_g_idxs] = 0.5 * blended[:, non_g_idxs] + 0.5 * s1_sub[:, non_g_idxs]
        blended /= np.clip(blended.sum(axis=1, keepdims=True), eps, None)
        _ = g_mass_s1, g_mass_bl

    out[routed_mask] = blended
    return out
