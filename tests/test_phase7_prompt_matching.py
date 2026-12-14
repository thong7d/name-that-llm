"""Tests for Phase 7.1 exact injective 2^C bitmask DP and capped prompt clustering."""

from itertools import permutations
import numpy as np

from src.postproc.prompt_matching import (
    apply_prompt_matching_dp,
    capped_agglomerative_clustering,
    distinct_author_marginals,
)


def _brute_force_marginals(log_unary: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    u = log_unary / temperature
    k, c = u.shape
    weights = np.zeros((k, c), dtype=np.float64)
    all_scores = []
    all_perms = list(permutations(range(c), k))
    for perm in all_perms:
        all_scores.append(sum(u[i, perm[i]] for i in range(k)))
    scores = np.array(all_scores, dtype=np.float64)
    scores -= scores.max()
    probs_perm = np.exp(scores)
    probs_perm /= probs_perm.sum()
    for perm, wp in zip(all_perms, probs_perm):
        for i, cls in enumerate(perm):
            weights[i, cls] += wp
    return weights


def test_distinct_author_marginals_matches_bruteforce_exact() -> None:
    rng = np.random.default_rng(7)
    log_u = rng.normal(size=(4, 7))
    dp = distinct_author_marginals(log_u, temperature=1.3)
    bf = _brute_force_marginals(log_u, temperature=1.3)
    assert np.allclose(dp, bf, atol=1e-12)
    assert np.allclose(dp.sum(axis=1), 1.0, atol=1e-12)
    # Column sums <= 1 (each author appears at most once)
    assert (dp.sum(axis=0) <= 1.0 + 1e-12).all()


def test_distinct_author_marginals_full_18_classes_valid() -> None:
    rng = np.random.default_rng(42)
    log_u = rng.normal(size=(18, 18))
    dp = distinct_author_marginals(log_u, temperature=1.0)
    assert dp.shape == (18, 18)
    assert np.isfinite(dp).all()
    assert np.allclose(dp.sum(axis=1), 1.0, atol=1e-10)
    # For k == C == 18, marginals form a doubly stochastic matrix!
    assert np.allclose(dp.sum(axis=0), 1.0, atol=1e-10)


def test_capped_clustering_respects_cap_and_threshold() -> None:
    # Build 2 tight blocks of size 5 and 4, zero similarity between blocks
    sim = np.zeros((9, 9), dtype=np.float32)
    sim[:5, :5] = 0.8
    sim[5:, 5:] = 0.7
    np.fill_diagonal(sim, 0.0)

    gids, cohesion = capped_agglomerative_clustering(sim, cap=4, thr=0.5)
    # Block of 5 must split into cap<=4 (4 + 1), block of 4 stays 4
    counts = sorted(np.bincount(gids).tolist())
    assert counts == [1, 4, 4]
    assert all(v >= 0.69 for v in cohesion.values())


def test_apply_prompt_matching_dp_improves_conflicting_pair() -> None:
    # Two rows from same prompt; row 0 is strongly class 0, row 1 is slightly class 0 vs class 1
    probs = np.array([
        [0.90, 0.08, 0.02],
        [0.52, 0.45, 0.03],
    ])
    sim = np.array([[0.0, 0.9], [0.9, 0.0]], dtype=np.float32)
    out, stats = apply_prompt_matching_dp(probs, sim, cap=3, thr=0.5, temperature=1.0, mix=1.0)
    assert stats["n_groups_applied"] == 1.0
    assert int(np.argmax(out[0])) == 0
    assert int(np.argmax(out[1])) == 1


def test_tang3_with_prompt_dp_handles_3_dummy_rows() -> None:
    from src.config import load_config
    from src.postproc.pipeline import run_tang3_postproc

    cfg = load_config()
    labels = cfg["labels"]
    rng = np.random.default_rng(123)
    probs = rng.dirichlet(np.ones(len(labels)), size=3)
    texts = [
        "Quantum computing uses qubits and superposition to solve linear algebra problems.",
        "Quantum computing leverages qubits and superposition for solving linear algebra tasks.",
        "Baking sourdough bread requires flour, water, salt, and wild yeast fermentation.",
    ]
    out = run_tang3_postproc(
        [probs], np.array([1.0]), texts, labels, cfg["lab_map"],
        sibling_model=None, typo_penalty=0.15, sinkhorn_alpha=0.20, sinkhorn_rho=0.30,
        prompt_dp_mix=0.65, prompt_dp_thr=0.15, prompt_dp_temp=1.0,
    )
    assert out.shape == (3, len(labels))
    assert np.isfinite(out).all()
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)

