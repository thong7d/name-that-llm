"""Phase 6 Within-Family Specialist Probability Redistribution (Google Flash & OpenAI GPT-5.6)."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax

SPECIALIST_FAMILIES: dict[str, list[str]] = {
    "google_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "openai_gpt56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
}


def apply_within_family_specialist(
    base_probs: np.ndarray,
    spec_probs: np.ndarray,
    labels: list[str],
    family_labels: list[str],
    alpha: float = 0.35,
    min_family_mass: float = 0.20,
    eps: float = 1e-12,
) -> np.ndarray:
    """Redistribute probability mass strictly inside `family_labels` without altering outside mass."""
    out = base_probs.copy().astype(np.float64)
    if alpha <= 0.0:
        return out
    l2i = {l: i for i, l in enumerate(labels)}
    idxs = [l2i[l] for l in family_labels]

    fam_p = np.clip(base_probs[:, idxs].astype(np.float64), eps, 1.0)
    fam_mass = fam_p.sum(axis=1, keepdims=True)
    active = (fam_mass[:, 0] >= min_family_mass) & np.isfinite(spec_probs).all(axis=1) & (spec_probs.sum(axis=1) > 0.5)
    if not np.any(active):
        return out

    base_cond = fam_p[active] / np.clip(fam_mass[active], eps, None)
    spec_cond = np.clip(spec_probs[active].astype(np.float64), eps, 1.0)
    spec_cond = spec_cond / np.clip(spec_cond.sum(axis=1, keepdims=True), eps, None)

    blended_cond = softmax((1.0 - alpha) * np.log(base_cond) + alpha * np.log(spec_cond), axis=1)
    out[np.ix_(active, idxs)] = fam_mass[active] * blended_cond
    out /= np.clip(out.sum(axis=1, keepdims=True), eps, None)
    return out
