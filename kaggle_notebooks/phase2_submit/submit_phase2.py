"""Phase 2 Offline Submission & OOF Blend Evaluator (Internet OFF, GPU T4, <5 min).

Mounts:
- name-that-llm
- phamtohng/ntl-repo
- phamtohng/ntl-phase-1-cpu-open-pool-and-4-view-svc
- phamtohng/ntl-phase-2-deberta-v3-large-two-stage
- phamtohng/ntl-phase-2-modernbert-large-two-stage
"""

import gc
from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")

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
from src.eval.metrics import evaluate_oof_full, evaluate_oof_simulated_test, generate_error_audit  # noqa: E402
from src.inference.validate_submission import validate_submission  # noqa: E402
from src.models.sparse_svc import run_cv  # noqa: E402
from src.postproc.blend import blend_log_probs, optimize_log_prob_weights  # noqa: E402
from src.postproc.sibling_residual import WithinFamilySiblingResidual, cross_validated_sibling_residual  # noqa: E402


def locate_file(filename: str) -> Path:
    matches = list(INPUT_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Missing {filename} under {INPUT_ROOT}")
    return matches[0]


class TextDataset(Dataset):
    def __init__(self, texts: list[str]):
        self.texts = texts

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


@torch.no_grad()
def predict_5fold_encoder(model_root: Path, texts: list[str], batch_size: int = 32, max_length: int = 384) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]

    fold_dirs = sorted([d for d in model_root.iterdir() if d.is_dir() and d.name.startswith("fold_")])
    assert len(fold_dirs) == 5, f"Expected 5 folds in {model_root}, found {fold_dirs}"

    tok = AutoTokenizer.from_pretrained(fold_dirs[0])
    ds = TextDataset(sorted_texts)

    def collate(batch: list[str]):
        return tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    avg_sorted = None

    for fdir in fold_dirs:
        is_modern = "modernbert" in str(model_root).lower()
        model = AutoModelForSequenceClassification.from_pretrained(
            fdir,
            attn_implementation="sdpa" if is_modern else None,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        ).to(device)
        model.eval()
        probs_chunks = []
        for enc in loader:
            input_ids = enc["input_ids"].to(device, non_blocking=True)
            attention_mask = enc["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs_chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        fold_probs = np.concatenate(probs_chunks, axis=0)
        avg_sorted = fold_probs / 5.0 if avg_sorted is None else (avg_sorted + fold_probs / 5.0)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    restored = np.empty_like(avg_sorted)
    restored[order] = avg_sorted
    return restored


def main() -> None:
    cfg = load_config(repo_dir / "configs" / "competition.yaml")
    labels = cfg["labels"]
    label_to_lab = get_label_to_lab(cfg)
    label_to_idx = {l: i for i, l in enumerate(labels)}

    test_path = locate_file("test.csv")
    folds_path = locate_file("folds_5_sgkf.parquet")
    oof_deb_path = locate_file("oof_desklib-deberta-v3-large.npy")
    oof_mod_path = locate_file("oof_modernbert-large.npy")

    test_df = pd.read_csv(test_path)
    folds_df = pd.read_parquet(folds_path)
    y_all = folds_df["model"].map(label_to_idx).to_numpy()
    pids = folds_df["prompt_id"].to_numpy()

    oof_deb = np.load(oof_deb_path)
    oof_mod = np.load(oof_mod_path)
    np.save(WORK_DIR / "oof_desklib-deberta-v3-large.npy", oof_deb)
    np.save(WORK_DIR / "oof_modernbert-large.npy", oof_mod)

    for name, oof in [("DeBERTa-v3-Large", oof_deb), ("ModernBERT-Large", oof_mod)]:
        k18 = evaluate_oof_full(y_all, oof)
        k2_m, k2_s = evaluate_oof_simulated_test(y_all, pids, oof, k=2, n_seeds=100)
        audit = generate_error_audit(y_all, oof, labels, label_to_lab)
        print(f"[{name}] OOF k=18: {k18:.4f} | OOF k=2: {k2_m:.4f} +/- {k2_s:.4f} | within_fam={audit['within_family_error_rate']:.1%}", flush=True)
        print(f"  worst3={[(k, round(v, 3)) for k, v in audit['worst_3']]}", flush=True)

    # Fast train-only 4-View SVC (~12s) for orthogonal sparse signal at inference
    oof_svc_tr, test_svc_tr = run_cv(
        folds_df=folds_df, test_df=test_df, labels=labels, label_to_lab=label_to_lab,
        mode="4view-svc", pool_df=None, sim_k=2, sim_seeds=100,
    )

    weights, blend_k2 = optimize_log_prob_weights([oof_deb, oof_mod, oof_svc_tr], y_all, pids, k=2, n_seeds=40)
    oof_blend = blend_log_probs([oof_deb, oof_mod, oof_svc_tr], weights)
    blend_k18 = evaluate_oof_full(y_all, oof_blend)
    print(f"[Phase 2 Blend] weights={np.round(weights, 4)} | OOF k=18: {blend_k18:.4f} | OOF k=2: {blend_k2:.4f}", flush=True)

    oof_refined = cross_validated_sibling_residual(
        oof_blend, folds_df, labels, cfg["lab_map"], max_alpha=cfg["postproc"]["sibling_residual_max_alpha"]
    )
    ref_k18 = evaluate_oof_full(y_all, oof_refined)
    ref_k2, ref_k2_s = evaluate_oof_simulated_test(y_all, pids, oof_refined, k=2, n_seeds=100)
    print(f"[Phase 2 + SiblingResidual] OOF k=18: {ref_k18:.4f} | OOF k=2: {ref_k2:.4f} +/- {ref_k2_s:.4f}", flush=True)
    np.save(WORK_DIR / "oof_exp005_phase2_blend.npy", oof_refined if ref_k2 >= blend_k2 else oof_blend)

    # Test inference
    test_texts = test_df["text"].astype(str).tolist()
    test_deb = predict_5fold_encoder(oof_deb_path.parent, test_texts)
    test_mod = predict_5fold_encoder(oof_mod_path.parent, test_texts)
    test_blend = blend_log_probs([test_deb, test_mod, test_svc_tr], weights)

    if ref_k2 >= blend_k2:
        sib = WithinFamilySiblingResidual(labels=labels, lab_map=cfg["lab_map"], max_alpha=cfg["postproc"]["sibling_residual_max_alpha"])
        sib.fit(folds_df["text"].astype(str), y_all)
        test_final = sib.transform(test_blend, test_texts)
    else:
        test_final = test_blend

    preds = [labels[i] for i in np.argmax(test_final, axis=1)]
    sub_df = pd.DataFrame({"id": test_df["id"], "model": preds})
    sub_path = WORK_DIR / "submission.parquet"
    sub_df.to_parquet(sub_path, index=False)
    validate_submission(sub_path, test_path, labels)
    print(f"Phase 2 submission validated at {sub_path} ({len(sub_df)} rows)", flush=True)


if __name__ == "__main__":
    main()
