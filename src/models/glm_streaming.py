"""Phase 4 Tầng 2: User-Prefix GLM-5.3/Flash Likelihood Attribution + Dynamic Time Budgeting + Guarded Return."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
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


def _safe_mean(arr: np.ndarray, mask: np.ndarray, fallback: float) -> float:
    return float(arr[mask].mean()) if np.any(mask) else float(fallback)


def extract_paired_token_features(
    flash_npz_path: str,
    glm53_npz_path: str,
) -> pd.DataFrame:
    """Extract token-aligned differential, high-entropy, and early-window features from paired GLM .npz scores."""
    f_npz = np.load(flash_npz_path, allow_pickle=False)
    g_npz = np.load(glm53_npz_path, allow_pickle=False)

    f_ids = [str(x) for x in f_npz["ids"]]
    g_ids = [str(x) for x in g_npz["ids"]]
    f_map = {rid: i for i, rid in enumerate(f_ids)}
    g_map = {rid: i for i, rid in enumerate(g_ids)}
    common_ids = [rid for rid in g_ids if rid in f_map]

    f_scores = f_npz["scores"]
    f_off = f_npz["offsets"]
    g_scores = g_npz["scores"]
    g_off = g_npz["offsets"]

    rows: list[dict[str, float | str]] = []
    for rid in common_ids:
        fi = f_map[rid]
        gi = g_map[rid]
        sf = f_scores[f_off[fi] : f_off[fi + 1]].astype(np.float64)
        sg = g_scores[g_off[gi] : g_off[gi + 1]].astype(np.float64)
        n = min(len(sf), len(sg))
        if n == 0:
            continue
        sf = sf[:n]
        sg = sg[:n]

        lp_f, h_f, m2_f, r_f = sf[:, 0], sf[:, 1], sf[:, 2], sf[:, 3]
        lp_g, h_g, m2_g, r_g = sg[:, 0], sg[:, 1], sg[:, 2], sg[:, 3]

        dlp = lp_g - lp_f
        dh = h_g - h_f
        h_avg = 0.5 * (h_f + h_g)
        var_f = np.maximum(m2_f - h_f * h_f, 1e-9)
        var_g = np.maximum(m2_g - h_g * h_g, 1e-9)
        zf = (lp_f + h_f) / np.sqrt(var_f)
        zg = (lp_g + h_g) / np.sqrt(var_g)

        dlp_mean = float(dlp.mean())
        q = np.quantile(dlp, [0.10, 0.25, 0.50, 0.75, 0.90])
        h_q75 = float(np.quantile(h_avg, 0.75))

        he15 = h_avg > 1.5
        he25 = h_avg > 2.5
        he35 = h_avg > 3.5
        top25h = h_avg >= h_q75

        n16 = min(16, n)
        n32 = min(32, n)
        n64 = min(64, n)
        dlp_first32 = float(dlp[:n32].mean())
        dlp_rest32 = float(dlp[n32:].mean()) if n > n32 else dlp_first32

        if np.std(lp_f) > 1e-9 and np.std(lp_g) > 1e-9:
            lp_corr = float(np.corrcoef(lp_f, lp_g)[0, 1])
        else:
            lp_corr = 0.0

        rows.append(
            {
                "id": rid,
                "pair:dlp_mean": dlp_mean,
                "pair:dlp_std": float(dlp.std()),
                "pair:dlp_abs_mean": float(np.abs(dlp).mean()),
                "pair:dlp_q10": float(q[0]),
                "pair:dlp_q25": float(q[1]),
                "pair:dlp_q50": float(q[2]),
                "pair:dlp_q75": float(q[3]),
                "pair:dlp_q90": float(q[4]),
                "pair:frac_g_gt_f": float((dlp > 0.0).mean()),
                "pair:frac_g_gt_f_05": float((dlp > 0.5).mean()),
                "pair:frac_f_gt_g_05": float((dlp < -0.5).mean()),
                "pair:dlp_he15": _safe_mean(dlp, he15, dlp_mean),
                "pair:dlp_he25": _safe_mean(dlp, he25, dlp_mean),
                "pair:dlp_he35": _safe_mean(dlp, he35, dlp_mean),
                "pair:dlp_top25h": _safe_mean(dlp, top25h, dlp_mean),
                "pair:frac_g_he25": float((dlp[he25] > 0.0).mean()) if np.any(he25) else float((dlp > 0.0).mean()),
                "pair:dlp_first16": float(dlp[:n16].mean()),
                "pair:dlp_first32": dlp_first32,
                "pair:dlp_first64": float(dlp[:n64].mean()),
                "pair:dlp_rest32": dlp_rest32,
                "pair:dlp_early_shift": dlp_first32 - dlp_rest32,
                "pair:lp_g_first16": float(lp_g[:n16].mean()),
                "pair:lp_f_first16": float(lp_f[:n16].mean()),
                "pair:lp_g_first32": float(lp_g[:n32].mean()),
                "pair:lp_f_first32": float(lp_f[:n32].mean()),
                "pair:h_g_first32": float(h_g[:n32].mean()),
                "pair:h_f_first32": float(h_f[:n32].mean()),
                "pair:dh_mean": float(dh.mean()),
                "pair:dh_std": float(dh.std()),
                "pair:top1_both": float(((r_g == 0) & (r_f == 0)).mean()),
                "pair:top1_g_only": float(((r_g == 0) & (r_f > 0)).mean()),
                "pair:top1_f_only": float(((r_f == 0) & (r_g > 0)).mean()),
                "pair:logrank_diff": float((np.log1p(r_g) - np.log1p(r_f)).mean()),
                "pair:z_diff_mean": float((zg - zf).mean()),
                "pair:fdg_diff": float((lp_g + h_g).sum() / np.sqrt(var_g.sum()) - (lp_f + h_f).sum() / np.sqrt(var_f.sum())),
                "pair:lp_corr": lp_corr,
            }
        )
    return pd.DataFrame(rows)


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


def fit_predict_glm_hybrid_cv(
    features: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    test_features: np.ndarray | None = None,
    C: float = 0.05,
    lr_weight: float = 0.55,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Train 5-fold hybrid LogReg + GBDT (LightGBM if available, else HistGBDT) on GLM features."""
    try:
        from lightgbm import LGBMClassifier
        use_lgb = True
    except ImportError:
        LGBMClassifier = None
        use_lgb = False

    n_samples = len(y_all)
    n_classes = int(y_all.max()) + 1
    oof_lr = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_gb = np.zeros((n_samples, n_classes), dtype=np.float64)
    test_lr = np.zeros((len(test_features), n_classes), dtype=np.float64) if test_features is not None else None
    test_gb = np.zeros((len(test_features), n_classes), dtype=np.float64) if test_features is not None else None
    unique_folds = sorted(np.unique(folds))

    X_clean = np.nan_to_num(np.asarray(features, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    T_clean = np.nan_to_num(np.asarray(test_features, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) if test_features is not None else None

    for fold in unique_folds:
        tr_mask = folds != fold
        va_mask = folds == fold
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_clean[tr_mask])
        X_va = scaler.transform(X_clean[va_mask])

        clf_lr = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
        clf_lr.fit(X_tr, y_all[tr_mask])
        oof_lr[va_mask] = clf_lr.predict_proba(X_va)

        if use_lgb and LGBMClassifier is not None:
            clf_gb = LGBMClassifier(
                n_estimators=220,
                learning_rate=0.04,
                num_leaves=15,
                subsample_for_bin=2000,
                colsample_bytree=0.7,
                subsample=0.8,
                reg_lambda=5.0,
                class_weight="balanced",
                random_state=42 + int(fold),
                n_jobs=-1,
                verbose=-1,
            )
        else:
            clf_gb = HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.04,
                max_leaf_nodes=15,
                l2_regularization=5.0,
                class_weight="balanced",
                random_state=42 + int(fold),
            )
        clf_gb.fit(X_clean[tr_mask], y_all[tr_mask])
        oof_gb[va_mask] = clf_gb.predict_proba(X_clean[va_mask])

        if T_clean is not None and test_lr is not None and test_gb is not None:
            test_lr += clf_lr.predict_proba(scaler.transform(T_clean)) / len(unique_folds)
            test_gb += clf_gb.predict_proba(T_clean) / len(unique_folds)

    oof_blend = lr_weight * oof_lr + (1.0 - lr_weight) * oof_gb
    test_blend = (lr_weight * test_lr + (1.0 - lr_weight) * test_gb) if (test_lr is not None and test_gb is not None) else None
    return oof_blend, test_blend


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
