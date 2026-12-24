"""Complete Tầng 3 Forensic Post-Processing Pipeline (4 steps)."""

import re
import numpy as np
import pandas as pd

from src.postproc.blend import blend_log_probs
from src.postproc.prompt_matching import apply_prompt_matching_dp, tfidf_prompt_similarity
from src.postproc.sibling_residual import WithinFamilySiblingResidual


def apply_soft_typography_filter(
    probs: np.ndarray,
    texts: pd.Series | list[str],
    labels: list[str],
    lab_map: dict[str, list[str]],
    penalty: float = 0.15,
) -> np.ndarray:
    """Apply calibrated soft multiplicative penalty for typography invariant violations (never -inf)."""
    out = np.clip(probs.copy().astype(np.float64), 1e-12, 1.0)
    l2i = {l: i for i, l in enumerate(labels)}

    no_curly_idxs = [l2i[m] for lab in ("Anthropic", "ZAI") for m in lab_map.get(lab, []) if m in l2i]
    no_spaced_em_idxs = [
        l2i[m] for lab in ("Google", "OpenAI", "Qwen", "Moonshot") for m in lab_map.get(lab, []) if m in l2i
    ]

    for row_idx, raw in enumerate(texts):
        t = "" if raw is None else str(raw)
        if ("’" in t or "“" in t or "”" in t) and no_curly_idxs:
            out[row_idx, no_curly_idxs] *= penalty
        if " — " in t and no_spaced_em_idxs:
            out[row_idx, no_spaced_em_idxs] *= penalty

    out /= np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out


def damped_soft_sinkhorn(
    probs: np.ndarray,
    alpha: float = 0.30,
    rho: float = 0.35,
    n_iters: int = 15,
    eps: float = 1e-12,
) -> np.ndarray:
    """Damped Soft Sinkhorn-Knopp balancing toward blended uniform prior t = (1-rho)*p_pred + rho*p_prior."""
    n, k = probs.shape
    p = np.clip(probs.astype(np.float64), eps, 1.0)
    p /= p.sum(axis=1, keepdims=True)

    if alpha <= 0.0:
        return p

    p_pred = p.mean(axis=0)
    p_prior = np.full(k, 1.0 / k, dtype=np.float64)
    target_col = (1.0 - rho) * p_pred + rho * p_prior
    target_col = np.clip(target_col, eps, None)
    target_col /= target_col.sum()
    target_col *= n  # column sums should total n

    # Softly temper probability matrix with damping alpha
    M = p.copy()
    for _ in range(n_iters):
        M = M / np.clip(M.sum(axis=1, keepdims=True), eps, None)
        col_sums = np.clip(M.sum(axis=0, keepdims=True), eps, None)
        M = M * ((target_col[None, :] / col_sums) ** alpha)

    M /= np.clip(M.sum(axis=1, keepdims=True), eps, None)
    return M


def run_tang3_postproc(
    probs_list: list[np.ndarray],
    weights: np.ndarray,
    texts: pd.Series | list[str],
    labels: list[str],
    lab_map: dict[str, list[str]],
    sibling_model: WithinFamilySiblingResidual | None = None,
    typo_penalty: float = 0.15,
    sinkhorn_alpha: float = 0.30,
    sinkhorn_rho: float = 0.35,
    prompt_dp_mix: float = 0.0,
    prompt_dp_thr: float = 0.15,
    prompt_dp_temp: float = 1.0,
    prompt_similarity: np.ndarray | None = None,
    prompt_group_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Run Tầng 3 steps: Log-Prob Blend -> Sibling Residual -> Soft Typo -> Prompt Injective DP -> Damped Sinkhorn."""
    p = blend_log_probs(probs_list, weights)
    if sibling_model is not None:
        p = sibling_model.transform(p, texts)
    if typo_penalty < 1.0:
        p = apply_soft_typography_filter(p, texts, labels, lab_map, penalty=typo_penalty)
    if prompt_dp_mix > 0.0 and len(p) >= 2:
        text_list = ["" if raw is None else str(raw) for raw in texts]
        if prompt_group_ids is not None:
            sim = np.zeros((len(p), len(p)), dtype=np.float32)
        else:
            sim = prompt_similarity if prompt_similarity is not None else tfidf_prompt_similarity(text_list)
        p, dp_stats = apply_prompt_matching_dp(
            p,
            sim,
            cap=len(labels),
            thr=prompt_dp_thr,
            temperature=prompt_dp_temp,
            mix=prompt_dp_mix,
            min_group_size=2,
            group_ids_override=prompt_group_ids,
        )
        print(
            f"[Tang 3 Prompt-DP] thr={prompt_dp_thr:.2f} mix={prompt_dp_mix:.2f} "
            f"groups={int(dp_stats['n_groups_applied'])}/{int(dp_stats['n_groups_total'])} "
            f"rows={int(dp_stats['n_rows_applied'])}/{len(p)} ({dp_stats['frac_rows_applied']:.1%})",
            flush=True,
        )
    if sinkhorn_alpha > 0.0:
        p = damped_soft_sinkhorn(p, alpha=sinkhorn_alpha, rho=sinkhorn_rho)
    return p
