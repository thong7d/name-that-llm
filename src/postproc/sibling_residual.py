"""Within-Family Sibling Residual post-processing (preserves exact 6-lab probability mass)."""

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features.stylometry import extract_stylometry_matrix


class WithinFamilySiblingResidual:
    """Refine probabilities among sibling models within the same AI lab without altering lab totals."""

    def __init__(self, labels: list[str], lab_map: dict[str, list[str]], max_alpha: float = 0.08, C: float = 0.2):
        self.labels = labels
        self.label_to_idx = {l: i for i, l in enumerate(labels)}
        self.lab_map = lab_map
        self.max_alpha = max_alpha
        self.C = C
        self.family_models: dict[str, tuple[list[int], StandardScaler, LogisticRegression]] = {}

    def fit(self, texts: pd.Series | list[str], y_true: np.ndarray) -> "WithinFamilySiblingResidual":
        X_style = extract_stylometry_matrix(texts)
        self.family_models.clear()

        for lab, models in self.lab_map.items():
            if len(models) < 2:
                continue
            idxs = [self.label_to_idx[m] for m in models]
            mask = np.isin(y_true, idxs)
            if mask.sum() < 20:
                continue
            scaler = StandardScaler()
            X_lab = scaler.fit_transform(X_style[mask])
            y_lab = np.array([idxs.index(y) for y in y_true[mask]])
            clf = LogisticRegression(C=self.C, max_iter=1000, class_weight="balanced")
            clf.fit(X_lab, y_lab)
            self.family_models[lab] = (idxs, scaler, clf)
        return self

    def transform(self, base_probs: np.ndarray, texts: pd.Series | list[str], alpha: float | None = None) -> np.ndarray:
        """Apply conservative bounded logit residual inside each multi-model family."""
        eff_alpha = self.max_alpha if alpha is None else min(alpha, self.max_alpha)
        X_style = extract_stylometry_matrix(texts)
        eps = 1e-12
        out = base_probs.copy().astype(np.float64)

        for lab, (idxs, scaler, clf) in self.family_models.items():
            fam_probs = np.clip(out[:, idxs], eps, 1.0)
            fam_mass = fam_probs.sum(axis=1, keepdims=True)
            log_fam = np.log(fam_probs)

            style_probs = np.clip(clf.predict_proba(scaler.transform(X_style)), eps, 1.0)
            log_style = np.log(style_probs)
            log_style -= log_style.mean(axis=1, keepdims=True)

            refined_within = softmax(log_fam + eff_alpha * log_style, axis=1)
            out[:, idxs] = fam_mass * refined_within

        out /= np.clip(out.sum(axis=1, keepdims=True), eps, None)
        return out


def cross_validated_sibling_residual(
    base_oof: np.ndarray,
    folds_df: pd.DataFrame,
    labels: list[str],
    lab_map: dict[str, list[str]],
    max_alpha: float = 0.08,
) -> np.ndarray:
    """Apply WithinFamilySiblingResidual strictly Out-of-Fold (zero leakage)."""
    label_to_idx = {l: i for i, l in enumerate(labels)}
    y_all = folds_df["model"].map(label_to_idx).to_numpy()
    out_oof = np.zeros_like(base_oof, dtype=np.float64)

    for fold in sorted(folds_df["fold"].unique()):
        tr_mask = (folds_df["fold"] != fold).to_numpy()
        va_mask = (folds_df["fold"] == fold).to_numpy()
        model = WithinFamilySiblingResidual(labels=labels, lab_map=lab_map, max_alpha=max_alpha)
        model.fit(folds_df.loc[tr_mask, "text"].astype(str), y_all[tr_mask])
        out_oof[va_mask] = model.transform(base_oof[va_mask], folds_df.loc[va_mask, "text"].astype(str))
    return out_oof
