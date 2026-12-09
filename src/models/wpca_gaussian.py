"""Multi-Layer Hidden-State Whitened-PCA Gaussian Head (Ledoit-Wolf shrinkage) for Phase 5B."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class WPCAGaussianHead:
    """Whitened-PCA + Ledoit-Wolf shrunk shared-covariance Gaussian classifier (LDA/Mahalanobis)."""

    def __init__(
        self,
        n_components: int = 256,
        temperature: float = 1.0,
        reg_eps: float = 1e-4,
    ):
        self.n_components = n_components
        self.temperature = temperature
        self.reg_eps = reg_eps
        self.scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.classes_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.shrinkage_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "WPCAGaussianHead":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y)

        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(X)

        max_d = min(self.n_components, Xs.shape[0] - len(self.classes_) - 1, Xs.shape[1])
        max_d = max(2, max_d)
        self.pca = PCA(n_components=max_d, whiten=True, random_state=42)
        Z = self.pca.fit_transform(Xs)

        means = np.zeros((len(self.classes_), Z.shape[1]), dtype=np.float64)
        residuals = np.empty_like(Z)
        for idx, c in enumerate(self.classes_):
            mask = y == c
            mu = Z[mask].mean(axis=0)
            means[idx] = mu
            residuals[mask] = Z[mask] - mu

        lw = LedoitWolf(assume_centered=True)
        lw.fit(residuals)
        cov = lw.covariance_ + self.reg_eps * np.eye(Z.shape[1], dtype=np.float64)
        self.precision_ = np.linalg.inv(cov)
        self.means_ = means
        self.shrinkage_ = float(lw.shrinkage_)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        assert self.scaler is not None and self.pca is not None
        assert self.means_ is not None and self.precision_ is not None
        Xs = self.scaler.transform(np.asarray(X, dtype=np.float64))
        Z = self.pca.transform(Xs)
        # Shared-covariance Gaussian discriminant: -0.5 * (z - mu)^T Sigma^-1 (z - mu)
        # Expanding gives z^T Sigma^-1 mu - 0.5 * mu^T Sigma^-1 mu (constant z^T Sigma^-1 z cancels in softmax)
        W = self.means_ @ self.precision_  # (C, d)
        b = -0.5 * np.sum(W * self.means_, axis=1)  # (C,)
        logits = Z @ W.T + b[None, :]
        return logits / max(self.temperature, 1e-6)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.predict_logits(X), axis=1)

    def state_dict(self) -> dict:
        assert self.scaler is not None and self.pca is not None
        return {
            "n_components": self.n_components,
            "temperature": self.temperature,
            "reg_eps": self.reg_eps,
            "scaler_mean": self.scaler.mean_,
            "scaler_scale": self.scaler.scale_,
            "pca_mean": self.pca.mean_,
            "pca_components": self.pca.components_,
            "pca_explained_variance": self.pca.explained_variance_,
            "classes": self.classes_,
            "means": self.means_,
            "precision": self.precision_,
            "shrinkage": self.shrinkage_,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "WPCAGaussianHead":
        obj = cls(
            n_components=int(state["n_components"]),
            temperature=float(state["temperature"]),
            reg_eps=float(state["reg_eps"]),
        )
        scaler = StandardScaler()
        scaler.mean_ = state["scaler_mean"]
        scaler.scale_ = state["scaler_scale"]
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)
        obj.scaler = scaler

        pca = PCA(n_components=len(state["pca_components"]), whiten=True)
        pca.mean_ = state["pca_mean"]
        pca.components_ = state["pca_components"]
        pca.explained_variance_ = state["pca_explained_variance"]
        pca.n_features_in_ = state["pca_components"].shape[1]
        obj.pca = pca

        obj.classes_ = state["classes"]
        obj.means_ = state["means"]
        obj.precision_ = state["precision"]
        obj.shrinkage_ = float(state.get("shrinkage", 0.0))
        return obj


def fit_predict_wpca_gaussian_cv(
    embeddings: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    test_embeddings: np.ndarray | None = None,
    n_components: int = 256,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """5-fold CV fit/predict for WPCAGaussianHead on multi-layer LLM hidden-state embeddings."""
    n_samples = len(y_all)
    n_classes = int(y_all.max()) + 1
    oof_probs = np.zeros((n_samples, n_classes), dtype=np.float64)
    test_probs = np.zeros((len(test_embeddings), n_classes), dtype=np.float64) if test_embeddings is not None else None
    unique_folds = sorted(np.unique(folds))

    for fold in unique_folds:
        tr = folds != fold
        va = folds == fold
        head = WPCAGaussianHead(n_components=n_components, temperature=temperature).fit(embeddings[tr], y_all[tr])
        oof_probs[va] = head.predict_proba(embeddings[va])
        if test_embeddings is not None and test_probs is not None:
            test_probs += head.predict_proba(test_embeddings) / len(unique_folds)

    return oof_probs, test_probs
