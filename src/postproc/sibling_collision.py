"""Within-family sibling collision resolution inside inferred prompt groups.

When >= 2 passages in the same prompt cluster are predicted as the exact same model
within a family (e.g., two passages both predicted as gpt-5.6-luna), solves a local
linear_sum_assignment over sibling classes subject to lexical-similarity, per-row gap,
total group-cost, global change-share, and typography guardrails.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_SIBLING_LIMITS: dict[str, tuple[float, float]] = {
    "gpt": (0.16, 0.55),
    "claude": (0.16, 0.55),
    "gemini": (0.16, 0.55),
    "glm": (0.16, 0.55),
}


def _violates_hard_typography(text: str, label: str) -> bool:
    if " — " in text and label not in {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}:
        return True
    if label.startswith(("claude-", "glm-")) and any(ch in text for ch in "’‘“”"):
        return True
    if "—" in text and label.startswith("gemini-"):
        return True
    return False


def assign_sibling_collisions(
    log_probs: np.ndarray,
    labels: list[str],
    texts: list[str],
    groups: np.ndarray,
    current_preds: np.ndarray | None = None,
    locked_mask: np.ndarray | None = None,
    limits: dict[str, tuple[float, float]] | None = None,
    max_row_gap: float = 0.85,
    max_global_change_frac: float = 0.025,
) -> tuple[np.ndarray, int]:
    """Resolve within-family duplicate label collisions inside prompt groups.

    Returns (updated_pred_indices, n_changed).
    """
    z = np.asarray(log_probs, dtype=np.float64)
    n, n_classes = z.shape
    if n_classes != len(labels) or len(texts) != n or len(groups) != n:
        raise ValueError(f"Shape mismatch: z={z.shape}, labels={len(labels)}, texts={len(texts)}, groups={len(groups)}")
    if not np.isfinite(z).all():
        raise ValueError("Non-finite log_probs passed to assign_sibling_collisions")

    cur = np.argmax(z, axis=1).astype(np.int64) if current_preds is None else np.asarray(current_preds, dtype=np.int64).copy()
    groups_arr = np.asarray(groups)
    limits_map = DEFAULT_SIBLING_LIMITS if limits is None else limits
    eligible = (cur == np.argmax(z, axis=1))
    if locked_mask is not None:
        eligible &= ~np.asarray(locked_mask, dtype=bool)

    result = cur.copy()
    if n < 2 or not limits_map or not eligible.any():
        return result, 0

    family = np.array([lbl.partition("-")[0] for lbl in labels])
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    try:
        words = tfidf.fit_transform(texts)
    except ValueError as exc:
        if "empty vocabulary" in str(exc):
            return result, 0
        raise

    order = np.argsort(groups_arr, kind="stable")
    splits = 1 + np.flatnonzero(np.diff(groups_arr[order]))
    blocks = np.split(order, splits)
    proposals: list[tuple[float, np.ndarray, np.ndarray]] = []

    for block in blocks:
        if not (2 <= len(block) <= n_classes):
            continue
        sim = (words[block] @ words[block].T).toarray()
        np.fill_diagonal(sim, 0.0)
        for fam, (lex_floor, group_budget) in limits_map.items():
            local = np.flatnonzero(family[cur[block]] == fam)
            cols = np.flatnonzero(family == fam)
            if not (2 <= len(local) <= len(cols)):
                continue
            rows = block[local]
            old = cur[rows]
            if len(np.unique(old)) == len(rows):
                continue
            if float(sim[np.ix_(local, local)].max(axis=1).min()) < float(lex_floor):
                continue
            scores_here = z[np.ix_(rows, cols)]
            gap = z[rows, old][:, None] - scores_here
            allowed = (gap <= float(max_row_gap)) & (eligible[rows, None] | (old[:, None] == cols[None, :]))
            rr, cc = linear_sum_assignment(np.where(allowed, -scores_here, 1e6))
            if not allowed[rr, cc].all():
                continue
            proposed = cols[cc]
            changed = old != proposed
            loss = float(gap[rr, cc].sum())
            if changed.any() and loss <= float(group_budget):
                proposals.append((loss, rows[changed], proposed[changed]))

    remaining = max(1, int(float(max_global_change_frac) * n))
    for _, rows, proposed in sorted(proposals, key=lambda x: x[0]):
        if len(rows) <= remaining:
            result[rows] = proposed
            remaining -= len(rows)

    for i in np.flatnonzero(cur != result):
        if _violates_hard_typography(texts[i], labels[int(result[i])]):
            result[i] = cur[i]

    return result, int((result != cur).sum())
