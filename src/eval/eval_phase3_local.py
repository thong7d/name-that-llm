"""Evaluate Phase 3 OOFs + Nelder-Mead Blend + 4-step Tầng 3 Post-Processing locally."""

import numpy as np
import pandas as pd

from src.config import get_label_to_lab, load_config
from src.eval.metrics import evaluate_oof_full, evaluate_oof_simulated_test, generate_error_audit
from src.postproc.blend import blend_log_probs, optimize_log_prob_weights
from src.postproc.pipeline import apply_soft_typography_filter, damped_soft_sinkhorn
from src.postproc.sibling_residual import cross_validated_sibling_residual


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet("data/processed/folds_5_sgkf.parquet")
    l2i = {l: i for i, l in enumerate(cfg["labels"])}
    y = df["model"].map(l2i).to_numpy()
    pids = df["prompt_id"].to_numpy()
    texts = df["text"].astype(str).tolist()
    l2lab = get_label_to_lab(cfg)

    for name, path in [
        ("exp006_qwen3_8b_modal", "oof/oof_exp006_qwen3_8b_modal.npy"),
        ("exp007_olmo2_7b_modal", "oof/oof_exp007_olmo2_7b_modal.npy"),
    ]:
        arr = np.load(path)
        k18 = evaluate_oof_full(y, arr)
        k2m, k2s = evaluate_oof_simulated_test(y, pids, arr, k=2, n_seeds=100)
        a = generate_error_audit(y, arr, cfg["labels"], l2lab)
        w3 = [(k, round(v, 3)) for k, v in a["worst_3"]]
        print(f"{name}: k18={k18:.4f} | k2={k2m:.4f}+/-{k2s:.4f} | within_fam={a['within_family_error_rate']:.1%} | worst3={w3}")

    p1 = np.load("oof/oof_exp001_4view_svc.npy")
    p2 = np.load("oof/oof_exp002_4view_svc_openpool.npy")
    p3 = np.load("oof/oof_exp003_deberta_v3_large.npy")
    p4 = np.load("oof/oof_exp004_modernbert_large.npy")
    p6 = np.load("oof/oof_exp006_qwen3_8b_modal.npy")
    p7 = np.load("oof/oof_exp007_olmo2_7b_modal.npy")

    for label, models in [
        ("Offline-Safe [SVC_tr, DeBERTa, ModernBERT, Qwen3-8B, OLMo2-7B]", [p1, p3, p4, p6, p7]),
        ("With-OpenPool-SVC [SVC_pool, DeBERTa, ModernBERT, Qwen3-8B, OLMo2-7B]", [p2, p3, p4, p6, p7]),
    ]:
        w, s = optimize_log_prob_weights(models, y, pids, k=2, n_seeds=40)
        b = blend_log_probs(models, w)
        k18_b = evaluate_oof_full(y, b)
        b_sib = cross_validated_sibling_residual(b, df, cfg["labels"], cfg["lab_map"], max_alpha=0.08)
        b_typo = apply_soft_typography_filter(b_sib, texts, cfg["labels"], cfg["lab_map"], penalty=0.15)
        b_sink = damped_soft_sinkhorn(b_typo, alpha=0.30, rho=0.35)
        s_sib, _ = evaluate_oof_simulated_test(y, pids, b_sib, k=2, n_seeds=100)
        s_typo, _ = evaluate_oof_simulated_test(y, pids, b_typo, k=2, n_seeds=100)
        s_sink, s_sink_std = evaluate_oof_simulated_test(y, pids, b_sink, k=2, n_seeds=100)
        print(f"\n[{label}]")
        print(f"  weights={np.round(w, 4)} | blend k18={k18_b:.4f}, k2={s:.4f}")
        print(f"  +Sibling={s_sib:.4f} | +SoftTypo={s_typo:.4f} | +DampedSinkhorn={s_sink:.4f} +/- {s_sink_std:.4f}")


if __name__ == "__main__":
    main()
