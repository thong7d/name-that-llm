"""Unit tests for Phase 6 Within-Family Specialist probability redistribution."""

import numpy as np

from src.config import load_config
from src.models.within_family_specialist import SPECIALIST_FAMILIES, apply_within_family_specialist


def test_within_family_specialist_preserves_outside_mass() -> None:
    cfg = load_config()
    labels = cfg["labels"]
    fam = SPECIALIST_FAMILIES["google_flash"]
    l2i = {l: i for i, l in enumerate(labels)}
    fam_idx = [l2i[l] for l in fam]
    other_idx = [i for i in range(len(labels)) if i not in fam_idx]

    rng = np.random.default_rng(123)
    base = rng.dirichlet(np.ones(18), size=10)
    # Make first 4 rows high Google Flash mass
    base[:4, fam_idx] += 0.5
    base /= base.sum(axis=1, keepdims=True)

    spec = np.tile(np.array([0.1, 0.8, 0.1]), (10, 1))
    out = apply_within_family_specialist(base, spec, labels, fam, alpha=0.5, min_family_mass=0.30)

    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(out[:, other_idx], base[:, other_idx], atol=1e-6)
    assert np.all(out[:4, l2i["gemini-3.7-flash"]] > base[:4, l2i["gemini-3.7-flash"]])
