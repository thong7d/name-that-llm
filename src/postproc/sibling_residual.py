"""Within-Family Sibling Residual post-processing (preserves exact lab probability mass)."""

import re
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.stylometry import extract_stylometry_matrix

_RES_MARKERS = (
    ",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”",
    "'", '"', "(", ")", "[", "]", "*", "**", " - ", "  ",
)
_RES_FUNCTIONS = (
    "the", "and", "but", "which", "however", "therefore", "moreover", "because",
    "perhaps", "might", "would", "could", "should", "also", "although", "overall",
    "finally", "we", "you", "i",
)
_RES_WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def extract_sibling_style_features(texts: pd.Series | list[str]) -> np.ndarray:
    """Extract 51-dim punctuation/function-word/shape stylometry for margin-gated sibling refinement."""
    rows = []
    for raw in texts:
        v = "" if raw is None else str(raw)
        counts = np.array([v.count(m) for m in _RES_MARKERS], dtype=np.float64)
        toks = _RES_WORDS.findall(v)
        n, chars = max(1, len(toks)), max(1, len(v))
        lens = np.array([len(t) for t in toks] or [0], dtype=float)
        low = [t.lower() for t in toks]
        shape = [
            np.log1p(len(toks)),
            np.log1p(len(v)),
            chars / n,
            len(set(low)) / n,
            lens.mean(),
            lens.std(),
            sum(c.isupper() for c in v) / chars,
            sum(c.isdigit() for c in v) / chars,
            sum(ord(c) > 127 for c in v) / chars,
            sum(c.isspace() for c in v) / chars,
        ]
        rows.append(np.r_[shape, counts / n, [low.count(w) / n for w in _RES_FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)


class GatedSiblingStyleResidual:
    """Margin-gated mass-preserving within-family stylometric residual (verified +0.0005 OOF k=2 at s=0.10)."""

    def __init__(self, labels: list[str], lab_map: dict[str, list[str]], strength: float = 0.10, C: float = 0.03):
        self.labels = list(labels)
        self.label_to_idx = {l: i for i, l in enumerate(labels)}
        self.families = [
            np.array([self.label_to_idx[m] for m in models if m in self.label_to_idx], dtype=np.int64)
            for models in lab_map.values()
            if len([m for m in models if m in self.label_to_idx]) >= 2
        ]
        self.strength = float(strength)
        self.C = float(C)
        self.models: list[tuple[np.ndarray, object]] = []

    def fit(self, texts: pd.Series | list[str], y_true: np.ndarray) -> "GatedSiblingStyleResidual":
        x = extract_sibling_style_features(texts)
        y = np.asarray(y_true, dtype=np.int64)
        self.models = []
        for cols in self.families:
            sel = np.isin(y, cols)
            if sel.sum() < 20:
                continue
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=self.C, max_iter=500, class_weight="balanced", random_state=166),
            )
            clf.fit(x[sel], y[sel])
            self.models.append((cols, clf))
        return self

    def transform(self, base_probs: np.ndarray, texts: pd.Series | list[str], strength: float | None = None) -> np.ndarray:
        eff_s = self.strength if strength is None else float(strength)
        if eff_s <= 0.0 or not self.models:
            return base_probs.copy()
        x = extract_sibling_style_features(texts)
        z = np.log(np.clip(np.asarray(base_probs, dtype=np.float64), 1e-12, 1.0))
        out_z = z.copy()
        for cols, clf in self.models:
            p_f = softmax(out_z[:, cols], axis=1)
            q_raw = clf.predict_proba(x)
            col_pos = {int(c): j for j, c in enumerate(cols)}
            q_f = np.full_like(p_f, 1e-15)
            for ci, cls_id in enumerate(clf.classes_):
                if int(cls_id) in col_pos:
                    q_f[:, col_pos[int(cls_id)]] = q_raw[:, ci]
            q_f = np.maximum(q_f, 1e-15)
            q_f /= q_f.sum(axis=1, keepdims=True)
            top = np.partition(p_f, -2, axis=1)[:, -2:]
            gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0.0, 1.0) * eff_s
            mixed = (1.0 - gate[:, None]) * p_f + gate[:, None] * q_f
            out_z[:, cols] = logsumexp(out_z[:, cols], axis=1, keepdims=True) + np.log(np.maximum(mixed, 1e-15))
        return softmax(out_z, axis=1)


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
