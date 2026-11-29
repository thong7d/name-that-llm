"""Unit tests for Phase 1 stylometry features, Open Pool decontamination, and chunked 4-View SVC."""

import pandas as pd

from src.config import get_label_to_lab, load_config
from src.data.clean_open_pool import clean_open_pool
from src.data.make_folds import create_folds
from src.features.stylometry import FEATURE_NAMES, extract_stylometry_matrix
from src.models.sparse_svc import run_cv


def test_stylometry_matrix_shape_and_typography() -> None:
    texts = [
        "Here is a “quoted” sentence — with spaced em-dash and it’s fine.",
        "Here is a \"straight\" quote and it's also 20 words long to test basic counts.",
    ]
    mat = extract_stylometry_matrix(texts)
    assert mat.shape == (2, len(FEATURE_NAMES))
    idx_curly_s = FEATURE_NAMES.index("curly_single_quote_cnt")
    idx_straight_s = FEATURE_NAMES.index("straight_single_quote_cnt")
    idx_spaced_em = FEATURE_NAMES.index("spaced_em_dash_cnt")

    assert mat[0, idx_curly_s] == 1.0
    assert mat[0, idx_spaced_em] == 1.0
    assert mat[1, idx_straight_s] == 1.0
    assert mat[1, idx_spaced_em] == 0.0


def test_clean_open_pool_filters_routing_risk_and_train_leaks() -> None:
    cfg = load_config()
    long_ok = "word " * 25
    long_leak = "leaked passage " * 15

    train_df = pd.DataFrame([{"id": "1", "prompt_id": "p1", "text": long_leak, "model": "gpt-5.5"}])
    pool_df = pd.DataFrame([
        {"text": long_ok + "A", "model": "gemini-3.7-flash", "flag_gemini37_routing_risk": True, "match_weight": 1.0},
        {"text": long_ok + "C", "model": "gpt-5.5", "flag_gemini37_routing_risk": False, "flag_near_train_prompt": True, "match_weight": 1.0},
        {"text": long_ok + "B", "model": "gemini-3.7-flash", "flag_gemini37_routing_risk": False, "flag_near_train_prompt": False, "match_weight": 0.8},
        {"text": long_leak, "model": "gpt-5.5", "flag_gemini37_routing_risk": False, "match_weight": 1.0},
        {"text": "too short", "model": "claude-opus-5", "flag_gemini37_routing_risk": False, "match_weight": 1.0},
    ])

    cleaned = clean_open_pool(pool_df, train_df, cfg["labels"])
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["model"] == "gemini-3.7-flash"


def test_run_cv_4view_svc_with_pool_smoke() -> None:
    cfg = load_config()
    labels = cfg["labels"]
    rows = []
    for p in range(10):
        for m in labels:
            rows.append({
                "id": f"{p}_{m}",
                "prompt_id": f"p_{p}",
                "text": f"Prompt {p} written in distinct style by model {m} with extra tokens " * 4,
                "model": m,
            })
    folds_df = create_folds(pd.DataFrame(rows), valid_labels=labels, n_splits=5, seed=42)
    pool_rows = [
        {"text": f"External clean pool text for {m} number {i} with enough words " * 4, "model": m, "sample_weight": 1.0}
        for i in range(5)
        for m in labels
    ]
    pool_df = pd.DataFrame(pool_rows)
    test_df = pd.DataFrame([{"id": "t1", "text": "Test passage written in distinct style by gpt-5.5 " * 4}])

    oof, test_probs = run_cv(
        folds_df=folds_df,
        test_df=test_df,
        labels=labels,
        label_to_lab=get_label_to_lab(cfg),
        mode="4view-svc",
        pool_df=pool_df,
        sim_k=2,
        sim_seeds=5,
    )
    assert oof.shape == (len(folds_df), 18)
    assert test_probs.shape == (1, 18)
