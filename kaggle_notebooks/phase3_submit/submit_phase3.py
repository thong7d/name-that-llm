"""Phase 3 Offline Multi-Paradigm Submission Notebook (Internet OFF, 2xT4, Subprocess Isolation)."""

import os
from pathlib import Path
import subprocess
import sys
import zipfile
import numpy as np
import pandas as pd

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/ntl_phase3_preds")
TMP_DIR.mkdir(parents=True, exist_ok=True)

repo_dir = next((p.parent.parent for p in INPUT_ROOT.rglob("competition.yaml") if (p.parent.parent / "src" / "config.py").exists()), None)
if repo_dir is None:
    repo_dir = WORK_DIR / "_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    for zp in INPUT_ROOT.rglob("*.zip"):
        if "ntl-repo" in str(zp):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(repo_dir)

sys.path.insert(0, str(repo_dir))
from src.config import get_label_to_lab, load_config  # noqa: E402
from src.eval.metrics import evaluate_oof_full, evaluate_oof_simulated_test  # noqa: E402
from src.inference.validate_submission import validate_submission  # noqa: E402
from src.models.sparse_svc import run_cv  # noqa: E402
from src.postproc.blend import optimize_log_prob_weights  # noqa: E402
from src.postproc.pipeline import run_tang3_postproc  # noqa: E402
from src.postproc.sibling_residual import WithinFamilySiblingResidual  # noqa: E402


def locate_file(filename: str) -> Path:
    matches = list(INPUT_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Missing {filename} under {INPUT_ROOT}")
    return matches[0]


def locate_base_model_dir(keyword: str) -> Path:
    for p in INPUT_ROOT.rglob("config.json"):
        if keyword in str(p).lower() and "fold_" not in str(p).lower():
            return p.parent
    raise FileNotFoundError(f"Could not locate base model config.json matching '{keyword}' under {INPUT_ROOT}")


def run_isolated_branch(branch: str, test_path: Path, model_root: Path, base_model_path: Path | None = None) -> np.ndarray:
    out_npy = TMP_DIR / f"{branch}_test.npy"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir)
    env["TOKENIZERS_PARALLELISM"] = "false"
    cmd = [
        sys.executable, "-m", "src.inference.run_branch",
        "--branch", branch,
        "--test-path", str(test_path),
        "--model-root", str(model_root),
        "--out-npy", str(out_npy),
    ]
    if base_model_path is not None:
        cmd.extend(["--base-model-path", str(base_model_path)])
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
    return np.load(out_npy)


def main() -> None:
    cfg = load_config(repo_dir / "configs" / "competition.yaml")
    labels = cfg["labels"]
    label_to_lab = get_label_to_lab(cfg)
    label_to_idx = {l: i for i, l in enumerate(labels)}

    test_path = locate_file("test.csv")
    folds_path = locate_file("folds_5_sgkf.parquet")
    test_df = pd.read_csv(test_path)
    folds_df = pd.read_parquet(folds_path)
    y_all = folds_df["model"].map(label_to_idx).to_numpy()
    pids = folds_df["prompt_id"].to_numpy()

    oof_deb_path = locate_file("oof_desklib-deberta-v3-large.npy")
    oof_mod_path = locate_file("oof_modernbert-large.npy")
    oof_qwen_path = locate_file("oof_qwen3_8b_lora.npy")
    oof_olmo_path = locate_file("oof_olmo2_7b_lora.npy")

    oof_deb = np.load(oof_deb_path)
    oof_mod = np.load(oof_mod_path)
    oof_qwen = np.load(oof_qwen_path)
    oof_olmo = np.load(oof_olmo_path)

    # Branch 1: CPU 4-View SVC (train-only, ~12s)
    oof_svc, test_svc = run_cv(
        folds_df=folds_df, test_df=test_df, labels=labels, label_to_lab=label_to_lab,
        mode="4view-svc", pool_df=None, sim_k=2, sim_seeds=100,
    )

    for name, oof in [("DeBERTa", oof_deb), ("ModernBERT", oof_mod), ("Qwen3-8B-LoRA", oof_qwen), ("OLMo2-7B-LoRA", oof_olmo)]:
        k18 = evaluate_oof_full(y_all, oof)
        k2m, k2s = evaluate_oof_simulated_test(y_all, pids, oof, k=2, n_seeds=100)
        print(f"[{name}] OOF k=18: {k18:.4f} | OOF k=2: {k2m:.4f} +/- {k2s:.4f}", flush=True)

    oof_list = [oof_svc, oof_deb, oof_mod, oof_qwen, oof_olmo]
    weights, blend_k2 = optimize_log_prob_weights(oof_list, y_all, pids, k=2, n_seeds=40)
    print(f"[Phase 3 Blend] weights={np.round(weights, 4)} | OOF k=2: {blend_k2:.4f}", flush=True)

    # Isolated GPU branches
    test_deb = run_isolated_branch("deberta", test_path, oof_deb_path.parent)
    test_mod = run_isolated_branch("modernbert", test_path, oof_mod_path.parent)
    test_qwen = run_isolated_branch("qwen3_8b_lora", test_path, oof_qwen_path.parent, locate_base_model_dir("qwen-3"))
    test_olmo = run_isolated_branch("olmo2_7b_lora", test_path, oof_olmo_path.parent, locate_base_model_dir("olmo-2"))

    sib = WithinFamilySiblingResidual(labels=labels, lab_map=cfg["lab_map"], max_alpha=cfg["postproc"]["sibling_residual_max_alpha"])
    sib.fit(folds_df["text"].astype(str), y_all)

    test_final = run_tang3_postproc(
        probs_list=[test_svc, test_deb, test_mod, test_qwen, test_olmo],
        weights=weights,
        texts=test_df["text"].astype(str).tolist(),
        labels=labels,
        lab_map=cfg["lab_map"],
        sibling_model=sib,
        typo_penalty=cfg["postproc"]["soft_typography_penalty"],
        sinkhorn_alpha=cfg["postproc"]["sinkhorn_alpha"],
        sinkhorn_rho=cfg["postproc"]["sinkhorn_rho"],
    )

    preds = [labels[i] for i in np.argmax(test_final, axis=1)]
    sub_df = pd.DataFrame({"id": test_df["id"], "model": preds})
    sub_path = WORK_DIR / "submission.parquet"
    sub_df.to_parquet(sub_path, index=False)
    validate_submission(sub_path, test_path, labels)
    print(f"Phase 3 submission validated at {sub_path} ({len(sub_df)} rows)", flush=True)


if __name__ == "__main__":
    main()
