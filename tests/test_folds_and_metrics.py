"""Unit tests for Phase 0 folds, Dual-CV metrics, and submission validation."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.make_folds import create_folds
from src.eval.metrics import evaluate_oof_full, evaluate_oof_simulated_test
from src.inference.validate_submission import validate_submission


def test_create_folds_no_prompt_leakage() -> None:
    cfg = load_config()
    labels = cfg["labels"]
    rows = []
    for p in range(20):
        for m in labels:
            rows.append({"id": f"{p}_{m}", "prompt_id": f"p_{p}", "text": "sample text", "model": m})
    df = pd.DataFrame(rows)
    folded = create_folds(df, valid_labels=labels, n_splits=5, seed=42)
    assert set(folded["fold"].unique()) == {0, 1, 2, 3, 4}
    assert (folded.groupby("prompt_id")["fold"].nunique() == 1).all()


def test_simulated_k2_deterministic() -> None:
    rng = np.random.default_rng(0)
    y_true = np.tile(np.arange(18), 10)
    prompt_ids = np.repeat(np.arange(10), 18)
    probs = rng.uniform(0, 1, size=(180, 18))

    full_score = evaluate_oof_full(y_true, probs)
    m1, s1 = evaluate_oof_simulated_test(y_true, prompt_ids, probs, k=2, n_seeds=20, base_seed=42)
    m2, s2 = evaluate_oof_simulated_test(y_true, prompt_ids, probs, k=2, n_seeds=20, base_seed=42)
    assert 0.0 <= full_score <= 1.0
    assert m1 == pytest.approx(m2)
    assert s1 == pytest.approx(s2)


def test_validate_submission_catches_bad_label(tmp_path) -> None:
    cfg = load_config()
    test_csv = tmp_path / "test.csv"
    sub_pq = tmp_path / "submission.parquet"

    pd.DataFrame({"id": ["1", "2"], "prompt_id": ["p1", "p2"], "text": ["a", "b"]}).to_csv(test_csv, index=False)
    pd.DataFrame({"id": ["1", "2"], "model": [cfg["labels"][0], "bad-model-name"]}).to_parquet(sub_pq, index=False)

    with pytest.raises(ValueError, match="Invalid model labels"):
        validate_submission(sub_pq, test_csv, cfg["labels"])
