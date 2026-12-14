"""Phase 7.1: Capped prompt clustering, prompt-centering, and exact injective 2^C bitmask DP."""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def tfidf_prompt_similarity(texts: list[str], max_features: int = 30000) -> np.ndarray:
    """Compute cosine similarity matrix between passages using word TF-IDF (content-focused for prompt matching)."""
    vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=max_features,
        sublinear_tf=True,
        min_df=2,
        max_df=0.85,
        stop_words="english",
    )
    x = vec.fit_transform(texts)
    sim = (x @ x.T).toarray().astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    return sim


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute symmetric cosine similarity matrix from dense (N, D) embeddings."""
    x = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-12)
    sim = x @ x.T
    np.fill_diagonal(sim, 0.0)
    return sim


def capped_agglomerative_clustering(
    similarity: np.ndarray,
    cap: int = 18,
    thr: float = 0.15,
) -> tuple[np.ndarray, dict[int, float]]:
    """Average-link agglomerative clustering capped at `cap` items per cluster.

    Returns:
        group_ids: int32 array of shape (N,) assigning each row to a contiguous cluster id 0..G-1.
        group_cohesion: dict mapping group_id -> mean pairwise similarity inside that cluster (1.0 for singletons).
    """
    n = int(similarity.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int32), {}
    if n == 1:
        return np.zeros(1, dtype=np.int32), {0: 1.0}

    orig_sim = np.asarray(similarity, dtype=np.float32)
    scores = orig_sim.copy()
    np.fill_diagonal(scores, -np.inf)

    active = np.ones(n, dtype=bool)
    sizes = np.ones(n, dtype=np.int32)
    members: list[list[int]] = [[i] for i in range(n)]

    best_nb = np.argmax(scores, axis=1)
    best_val = scores[np.arange(n), best_nb]

    while True:
        cand_vals = np.where(active, best_val, -np.inf)
        a = int(np.argmax(cand_vals))
        val = float(cand_vals[a])
        if val < thr or not np.isfinite(val):
            break
        b = int(best_nb[a])
        if b < 0 or not active[b] or a == b:
            # Recompute stale row a
            row = scores[a]
            nb = int(np.argmax(row))
            best_nb[a] = nb
            best_val[a] = float(row[nb])
            continue
        if sizes[a] + sizes[b] > cap:
            scores[a, b] = -np.inf
            scores[b, a] = -np.inf
            for u in (a, b):
                nb = int(np.argmax(scores[u]))
                best_nb[u] = nb
                best_val[u] = float(scores[u, nb])
            continue

        # Merge b into a
        sa, sb = int(sizes[a]), int(sizes[b])
        s_new = sa + sb
        new_row = (sa * scores[a] + sb * scores[b]) / float(s_new)
        new_row[~active] = -np.inf
        new_row[a] = -np.inf
        new_row[b] = -np.inf
        if s_new >= cap:
            new_row[:] = -np.inf
        else:
            too_big = (sizes + s_new) > cap
            new_row[too_big] = -np.inf

        scores[a, :] = new_row
        scores[:, a] = new_row
        scores[b, :] = -np.inf
        scores[:, b] = -np.inf

        active[b] = False
        sizes[a] = s_new
        members[a].extend(members[b])
        members[b] = []

        # Update cached best neighbors only for rows that need it
        nb_a = int(np.argmax(scores[a]))
        best_nb[a] = nb_a
        best_val[a] = float(scores[a, nb_a])
        best_val[b] = -np.inf

        # Any active row whose best_nb was a or b must recompute; others just check column a
        need_recompute = active & ((best_nb == a) | (best_nb == b))
        need_recompute[a] = False
        for k in np.flatnonzero(need_recompute):
            nb_k = int(np.argmax(scores[k]))
            best_nb[k] = nb_k
            best_val[k] = float(scores[k, nb_k])

        others = active & (~need_recompute)
        others[a] = False
        idx_o = np.flatnonzero(others)
        if len(idx_o) > 0:
            col_a = scores[idx_o, a]
            improved = col_a > best_val[idx_o]
            if np.any(improved):
                imp_idx = idx_o[improved]
                best_nb[imp_idx] = a
                best_val[imp_idx] = col_a[improved]

    group_ids = np.empty(n, dtype=np.int32)
    group_cohesion: dict[int, float] = {}
    gid = 0
    for root in np.flatnonzero(active):
        idxs = members[int(root)]
        group_ids[idxs] = gid
        if len(idxs) == 1:
            group_cohesion[gid] = 1.0
        else:
            sub = orig_sim[np.ix_(idxs, idxs)]
            m = len(idxs)
            cohesion = float((sub.sum() - np.trace(sub)) / (m * (m - 1)))
            group_cohesion[gid] = cohesion
        gid += 1
    return group_ids, group_cohesion


@lru_cache(maxsize=8)
def _build_subset_tables(n_classes: int):
    """Precompute bitmask levels and compressed transition tables for exact injective DP."""
    if n_classes > 18:
        raise ValueError(f"Exact bitmask DP supports at most 18 classes, got {n_classes}")
    n_masks = 1 << n_classes
    masks = np.arange(n_masks, dtype=np.int32)
    # Vectorized popcount for masks < 2^18
    pop = np.zeros(n_masks, dtype=np.int8)
    for b in range(n_classes):
        pop += ((masks >> b) & 1).astype(np.int8)

    levels: list[np.ndarray] = [np.flatnonzero(pop == k).astype(np.int32) for k in range(n_classes + 1)]
    pos_in_level = np.empty(n_masks, dtype=np.int32)
    for lvl in levels:
        pos_in_level[lvl] = np.arange(len(lvl), dtype=np.int32)

    # For each level k (0..C-1) and each class c (0..C-1):
    # src_idx: positions in level k where bit c is 0
    # dst_idx: corresponding positions in level k+1 after setting bit c
    edges: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for k in range(n_classes):
        lvl = levels[k]
        lvl_edges: list[tuple[np.ndarray, np.ndarray]] = []
        for c in range(n_classes):
            bit = 1 << c
            src = np.flatnonzero((lvl & bit) == 0).astype(np.int32)
            dst = pos_in_level[lvl[src] | bit]
            lvl_edges.append((src, dst))
        edges.append(lvl_edges)
    return levels, edges


def distinct_author_marginals(
    log_unary: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Compute exact marginal probabilities P(y_i = c | all y_j distinct) via O(k * 2^C) max-rescaled DP.

    Uses level-wise max rescaling in linear space (pure SIMD multiply-add, ~15-20x faster than logaddexp)
    while staying numerically exact (no underflow/overflow) in float64.
    """
    u = np.asarray(log_unary, dtype=np.float64) / float(temperature)
    k, c_dim = u.shape
    if k == 0:
        return np.zeros((0, c_dim), dtype=np.float64)
    if k == 1:
        z = u[0] - np.max(u[0])
        p = np.exp(z)
        return (p / p.sum())[None, :]
    if k > c_dim:
        raise ValueError(f"Group size {k} exceeds number of classes {c_dim}")

    # Shift each row by its max (invariant to injective assignments: constant factor cancels in normalization)
    u_shifted = u - np.max(u, axis=1, keepdims=True)
    w = np.exp(np.clip(u_shifted, -700.0, 0.0))

    levels, edges = _build_subset_tables(c_dim)

    # Forward pass with level-wise max rescaling (scaling factors cancel per row in exact marginals)
    fwd: list[np.ndarray] = [np.ones(1, dtype=np.float64)]
    for i in range(k):
        prev = fwd[i]
        nxt = np.zeros(len(levels[i + 1]), dtype=np.float64)
        row_w = w[i]
        lvl_edges = edges[i]
        for c in range(c_dim):
            wc = row_w[c]
            if wc == 0.0:
                continue
            src, dst = lvl_edges[c]
            nxt[dst] += prev[src] * wc
        mx = float(nxt.max())
        if mx > 0.0:
            nxt /= mx
        fwd.append(nxt)

    # Backward pass with level-wise max rescaling + exact row-normalized marginals
    bwd_next = np.ones(len(levels[k]), dtype=np.float64)
    probs = np.zeros((k, c_dim), dtype=np.float64)

    for i in range(k - 1, -1, -1):
        prev_fwd = fwd[i]
        bwd_cur = np.zeros(len(levels[i]), dtype=np.float64)
        row_w = w[i]
        lvl_edges = edges[i]
        for c in range(c_dim):
            wc = row_w[c]
            if wc == 0.0:
                continue
            src, dst = lvl_edges[c]
            edge_b = bwd_next[dst] * wc
            bwd_cur[src] += edge_b
            probs[i, c] = float(np.dot(prev_fwd[src], edge_b))
        row_sum = float(probs[i].sum())
        if row_sum > 0.0:
            probs[i] /= row_sum
        else:
            p_fb = w[i]
            probs[i] = p_fb / max(float(p_fb.sum()), 1e-12)
        mx = float(bwd_cur.max())
        if mx > 0.0:
            bwd_cur /= mx
        bwd_next = bwd_cur

    return probs


def apply_prompt_matching_dp(
    probs: np.ndarray,
    similarity: np.ndarray,
    cap: int = 18,
    thr: float = 0.20,
    temperature: float = 1.0,
    mix: float = 0.50,
    min_group_size: int = 2,
    min_cohesion: float = 0.0,
    group_ids_override: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Cluster passages into inferred prompt groups and mix unary probs with exact injective DP marginals."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    log_p = np.log(p)

    if group_ids_override is not None:
        group_ids = np.asarray(group_ids_override, dtype=np.int32)
        group_cohesion = {int(g): 1.0 for g in np.unique(group_ids)}
    else:
        group_ids, group_cohesion = capped_agglomerative_clustering(similarity, cap=cap, thr=thr)

    out = p.copy()
    n_groups_applied = 0
    n_rows_applied = 0
    for gid in np.unique(group_ids):
        idxs = np.flatnonzero(group_ids == gid)
        k = len(idxs)
        coh = group_cohesion.get(int(gid), 0.0)
        if k < min_group_size or k > p.shape[1] or coh < min_cohesion:
            continue
        dp_p = distinct_author_marginals(log_p[idxs], temperature=temperature)
        blended = (1.0 - mix) * p[idxs] + mix * dp_p
        blended /= blended.sum(axis=1, keepdims=True)
        out[idxs] = blended
        n_groups_applied += 1
        n_rows_applied += k

    stats = {
        "n_groups_total": float(len(np.unique(group_ids))),
        "n_groups_applied": float(n_groups_applied),
        "n_rows_applied": float(n_rows_applied),
        "frac_rows_applied": float(n_rows_applied / max(len(p), 1)),
    }
    return out, stats


def prompt_center_embeddings(
    embeddings: np.ndarray,
    group_ids: np.ndarray,
    alpha: float = 0.5,
    min_group_size: int = 2,
) -> np.ndarray:
    """Subtract alpha * group_mean within inferred prompt clusters to suppress prompt-topic variance."""
    x = np.asarray(embeddings, dtype=np.float32).copy()
    gids = np.asarray(group_ids, dtype=np.int32)
    for gid in np.unique(gids):
        idxs = np.flatnonzero(gids == gid)
        if len(idxs) >= min_group_size:
            mean_vec = x[idxs].mean(axis=0, keepdims=True)
            x[idxs] -= alpha * mean_vec
    return x
