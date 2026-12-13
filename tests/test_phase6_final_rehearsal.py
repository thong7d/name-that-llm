"""Phase 6.1: 4,000-row Stress Rehearsal for Final Full Power & Shake-up Hedge pipelines."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import load_config
from src.inference.validate_submission import validate_submission
from src.models.glm_streaming import apply_guarded_glm_fable_blend, select_glm_priority_indices
from src.postproc.blend import blend_log_probs
from src.postproc.calibration import apply_temperature
from src.postproc.pipeline import run_tang3_postproc


def test_phase6_4000_row_full_and_hedge_pipelines(tmp_path: Path) -> None:
    cfg = load_config()
    labels = cfg["labels"]
    n_rows = 4000
    n_classes = len(labels)
    rng = np.random.default_rng(2026)

    test_df = pd.DataFrame(
        {
            "id": [f"test_{i:04d}" for i in range(n_rows)],
            "text": [f"Sample essay passage number {i} with — em-dash and punctuation." for i in range(n_rows)],
        }
    )
    test_csv = tmp_path / "test.csv"
    test_df.to_csv(test_csv, index=False)

    stage1_models = [rng.dirichlet(np.ones(n_classes), size=n_rows) for _ in range(5)]
    temps = [0.46, 1.12, 1.18, 1.08, 1.92]
    cal_models = [apply_temperature(p, t) for p, t in zip(stage1_models, temps)]

    # Full Power (SVC<=0.20 + Sinkhorn 0.20/0.30)
    p_s1_full = blend_log_probs(cal_models, np.array([0.20, 0.19, 0.27, 0.32, 0.02]))
    glm_p = rng.dirichlet(np.ones(n_classes), size=n_rows)
    idx_full = select_glm_priority_indices(p_s1_full, labels, top_frac=0.25)
    assert len(idx_full) == 1000
    p_s2_full = apply_guarded_glm_fable_blend(p_s1_full, glm_p, idx_full, labels, glm_weight=0.40, fable_guard=True)
    p_final_full = run_tang3_postproc(
        [p_s2_full], np.array([1.0]), test_df["text"].tolist(), labels, cfg["lab_map"],
        sibling_model=None, typo_penalty=0.15, sinkhorn_alpha=0.20, sinkhorn_rho=0.30,
    )
    assert np.isfinite(p_final_full).all()
    assert np.allclose(p_final_full.sum(axis=1), 1.0, atol=1e-5)

    sub_full = tmp_path / "sub_full.parquet"
    pd.DataFrame({"id": test_df["id"], "model": [labels[i] for i in p_final_full.argmax(axis=1)]}).to_parquet(sub_full, index=False)
    validate_submission(sub_full, test_csv, labels)

    # Shake-up Hedge (SVC<=0.15 + No Sinkhorn)
    p_s1_hedge = blend_log_probs(cal_models, np.array([0.15, 0.21, 0.28, 0.34, 0.02]))
    p_s2_hedge = apply_guarded_glm_fable_blend(p_s1_hedge, glm_p, idx_full, labels, glm_weight=0.40, fable_guard=True)
    p_final_hedge = run_tang3_postproc(
        [p_s2_hedge], np.array([1.0]), test_df["text"].tolist(), labels, cfg["lab_map"],
        sibling_model=None, typo_penalty=0.15, sinkhorn_alpha=0.0, sinkhorn_rho=0.0,
    )
    assert np.isfinite(p_final_hedge).all()
    assert np.allclose(p_final_hedge.sum(axis=1), 1.0, atol=1e-5)

    sub_hedge = tmp_path / "sub_hedge.parquet"
    pd.DataFrame({"id": test_df["id"], "model": [labels[i] for i in p_final_hedge.argmax(axis=1)]}).to_parquet(sub_hedge, index=False)
    validate_submission(sub_hedge, test_csv, labels)
