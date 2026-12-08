"""Local OOF evaluation for Phase 4 (Phase 3 Stage 1 + Guarded GLM-5.3 Streaming + Tang 3)."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import load_config
from src.eval.metrics import evaluate_oof_full, evaluate_oof_simulated_test
from src.models.glm_streaming import apply_guarded_glm_fable_blend, select_glm_priority_indices
from src.postproc.blend import blend_log_probs, optimize_log_prob_weights
from src.postproc.pipeline import run_tang3_postproc
from src.postproc.sibling_residual import WithinFamilySiblingResidual


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "configs" / "competition.yaml")
    labels = cfg["labels"]
    label_to_idx = {l: i for i, l in enumerate(labels)}

    folds_df = pd.read_parquet(root / "data" / "processed" / "folds_5_sgkf.parquet")
    y_all = folds_df["model"].map(label_to_idx).to_numpy()
    pids = folds_df["prompt_id"].to_numpy()

    oof_svc = np.load(root / "oof" / "oof_exp002_4view_svc_openpool.npy")
    oof_deb = np.load(root / "oof" / "oof_exp003_deberta_v3_large.npy")
    oof_mod = np.load(root / "oof" / "oof_exp004_modernbert_large.npy")
    oof_qwen = np.load(root / "oof" / "oof_exp006_qwen3_8b_modal.npy")
    oof_glm = np.load(root / "oof" / "oof_exp008_glm53_user_prefix.npy")

    oof_list = [oof_svc, oof_deb, oof_mod, oof_qwen]
    weights, _ = optimize_log_prob_weights(oof_list, y_all, pids, k=2, n_seeds=40)
    stage1 = blend_log_probs(oof_list, weights)
    s1_k18 = evaluate_oof_full(y_all, stage1)
    s1_k2, s1_std = evaluate_oof_simulated_test(y_all, pids, stage1, k=2, n_seeds=100)
    print(f"[Stage 1 4-Model] OOF k=18: {s1_k18:.4f} | OOF k=2: {s1_k2:.4f} +/- {s1_std:.4f}")

    routed_mask = select_glm_priority_indices(stage1, labels, top_frac=0.30)
    stage2 = apply_guarded_glm_fable_blend(
        stage1_probs=stage1,
        glm_probs=oof_glm,
        routed_mask=routed_mask,
        labels=labels,
        glm_weight=0.40,
        fable_guard=True,
    )
    s2_k18 = evaluate_oof_full(y_all, stage2)
    s2_k2, s2_std = evaluate_oof_simulated_test(y_all, pids, stage2, k=2, n_seeds=100)
    print(f"[Stage 2 +GLM5.3 Guarded (top 30%)] OOF k=18: {s2_k18:.4f} | OOF k=2: {s2_k2:.4f} +/- {s2_std:.4f}")

    # Evaluate Tang 3 out-of-fold sibling residual + soft typo + damped sinkhorn
    sib = WithinFamilySiblingResidual(
        labels=labels,
        lab_map=cfg["lab_map"],
        max_alpha=cfg["postproc"]["sibling_residual_max_alpha"],
    )
    sib.fit(folds_df["text"].astype(str), y_all)
    stage3 = run_tang3_postproc(
        probs_list=[stage2],
        weights=np.array([1.0]),
        texts=folds_df["text"].astype(str).tolist(),
        labels=labels,
        lab_map=cfg["lab_map"],
        sibling_model=sib,
        typo_penalty=cfg["postproc"]["soft_typography_penalty"],
        sinkhorn_alpha=cfg["postproc"]["sinkhorn_alpha"],
        sinkhorn_rho=cfg["postproc"]["sinkhorn_rho"],
    )
    s3_k18 = evaluate_oof_full(y_all, stage3)
    s3_k2, s3_std = evaluate_oof_simulated_test(y_all, pids, stage3, k=2, n_seeds=100)
    print(f"[Stage 3 +Tang 3] OOF k=18: {s3_k18:.4f} | OOF k=2: {s3_k2:.4f} +/- {s3_std:.4f}")

    out_path = root / "oof" / "oof_exp009_phase4_blend.npy"
    np.save(out_path, stage3)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
