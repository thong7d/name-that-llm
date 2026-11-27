"""Unit tests for Phase 1 stylometry features and Open Pool decontamination."""

import pandas as pd

from src.config import load_config
from src.data.clean_open_pool import clean_open_pool
from src.features.stylometry import FEATURE_NAMES, extract_stylometry_matrix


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
        {"text": long_ok + "B", "model": "gemini-3.7-flash", "flag_gemini37_routing_risk": False, "match_weight": 0.8},
        {"text": long_leak, "model": "gpt-5.5", "flag_gemini37_routing_risk": False, "match_weight": 1.0},
        {"text": "too short", "model": "claude-opus-5", "flag_gemini37_routing_risk": False, "match_weight": 1.0},
    ])

    cleaned = clean_open_pool(pool_df, train_df, cfg["labels"])
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["model"] == "gemini-3.7-flash"
