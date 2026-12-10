"""Phase 5B: Two-Stage Open-Pool Qwen3 Multi-Layer LoRA + Whitened-PCA Gaussian Head (Colab Pro A100)."""

from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.config import get_label_to_lab, load_config
from src.eval.metrics import evaluate_oof_full, evaluate_oof_simulated_test, generate_error_audit
from src.models.llm_multilayer_lora import create_multilayer_lora_model, save_multilayer_lora
from src.models.wpca_gaussian import WPCAGaussianHead
from src.postproc.blend import blend_log_probs


def train_phase5b_two_stage(
    model_id: str,
    folds_path: Path,
    pool_path: Path,
    out_root: Path,
    stage1_max_rows: int = 72_000,
    stage1_epochs: int = 1,
    stage2_epochs: int = 4,
    batch_size: int = 24,
    grad_accum: int = 2,
    max_length: int = 384,
    lora_r: int = 32,
    lora_alpha: int = 64,
    stage1_lr: float = 1.5e-4,
    stage2_lr: float = 1.0e-4,
    wpca_dim: int = 256,
    on_checkpoint=None,
) -> dict:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import torch.nn.functional as F
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader, Dataset
    from transformers import get_cosine_schedule_with_warmup

    cfg = load_config()
    labels = cfg["labels"]
    label_to_idx = {l: i for i, l in enumerate(labels)}
    label_to_lab = get_label_to_lab(cfg)

    folds_df = pd.read_parquet(folds_path)
    pool_df = pd.read_parquet(pool_path)

    if stage1_max_rows and len(pool_df) > stage1_max_rows:
        per_class = stage1_max_rows // len(labels)
        pool_df = (
            pool_df.sort_values("sample_weight", ascending=False)
            .groupby("model", group_keys=False)
            .head(per_class)
            .sample(frac=1.0, random_state=42)
            .reset_index(drop=True)
        )

    print(
        f"[Phase5B] model={model_id} | stage1_rows={len(pool_df)} | train_rows={len(folds_df)} | "
        f"max_len={max_length} | r={lora_r} | wpca_dim={wpca_dim}",
        flush=True,
    )

    y_pool = pool_df["model"].map(label_to_idx).to_numpy()
    w_pool = pool_df["sample_weight"].clip(0.2, 3.0).to_numpy(dtype=np.float32)
    y_train = folds_df["model"].map(label_to_idx).to_numpy()
    pids = folds_df["prompt_id"].to_numpy()

    out_root.mkdir(parents=True, exist_ok=True)

    class TextDS(Dataset):
        def __init__(self, texts, y=None, w=None):
            self.texts = texts
            self.y = y
            self.w = w

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, i):
            d = {"text": self.texts[i]}
            if self.y is not None:
                d["y"] = int(self.y[i])
            if self.w is not None:
                d["w"] = float(self.w[i])
            return d

    def make_collate(tok):
        def collate(batch):
            enc = tok(
                [b["text"] for b in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            if "y" in batch[0]:
                enc["labels"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
            if "w" in batch[0]:
                enc["weights"] = torch.tensor([b["w"] for b in batch], dtype=torch.float32)
            return enc

        return collate

    @torch.no_grad()
    def predict_probs_and_feats(clf, tok, texts: list[str], dev: torch.device) -> tuple[np.ndarray, np.ndarray]:
        clf.eval()
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        loader = DataLoader(TextDS(sorted_texts), batch_size=batch_size * 2, shuffle=False, collate_fn=make_collate(tok))
        prob_chunks, feat_chunks = [], []
        for batch in loader:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feats = clf.extract_features(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))
                logits = clf.head(feats)
            prob_chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
            feat_chunks.append(feats.float().cpu().numpy().astype(np.float32))
        sorted_probs = np.concatenate(prob_chunks, axis=0)
        sorted_feats = np.concatenate(feat_chunks, axis=0)
        probs = np.empty_like(sorted_probs)
        feats_out = np.empty_like(sorted_feats)
        probs[order] = sorted_probs
        feats_out[order] = sorted_feats
        return probs, feats_out

    def run_stage(clf, tok, texts, y, w, epochs, lr, dev, val_texts=None, val_y=None, save_dir: Path | None = None, name="s1"):
        loader = DataLoader(
            TextDS(texts, y, w),
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=make_collate(tok),
        )
        trainable = [p for p in clf.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(loader) / grad_accum) * epochs)
        sched = get_cosine_schedule_with_warmup(
            opt, num_warmup_steps=max(1, int(0.06 * total_steps)), num_training_steps=total_steps
        )

        best_score = -1.0
        for ep in range(1, epochs + 1):
            clf.train()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            t0 = time.time()
            for step, batch in enumerate(loader, start=1):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = clf(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))
                    per_s = F.cross_entropy(logits.float(), batch["labels"].to(dev), reduction="none", label_smoothing=0.05)
                    loss = (per_s * batch["weights"].to(dev)).mean() / grad_accum
                loss.backward()
                loss_sum += float(loss.item() * grad_accum)

                if step % grad_accum == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

                if step % 200 == 0 or step == len(loader):
                    print(f"[{name}] ep={ep}/{epochs} step={step}/{len(loader)} loss={loss_sum/step:.4f} ({time.time()-t0:.1f}s)", flush=True)

            if val_texts is not None and val_y is not None:
                vp, _ = predict_probs_and_feats(clf, tok, val_texts, dev)
                sc = evaluate_oof_full(val_y, vp)
                print(f"[{name}] ep={ep} val_k18_BA={sc:.4f}", flush=True)
                if sc > best_score:
                    best_score = sc
                    if save_dir is not None:
                        save_multilayer_lora(clf, tok, save_dir)
            elif save_dir is not None and ep == epochs:
                save_multilayer_lora(clf, tok, save_dir)
        return best_score

    device = torch.device("cuda")
    stage1_dir = out_root / "stage1_pool"

    if not (stage1_dir / "readout_head.pt").exists():
        tok, clf = create_multilayer_lora_model(
            model_id, num_labels=len(labels), lora_r=lora_r, lora_alpha=lora_alpha,
            load_in_4bit=False, torch_dtype=torch.bfloat16,
        )
        clf.to(device)
        print(f"[Phase5B] Layer indices: {clf.layer_indices}", flush=True)
        run_stage(
            clf, tok, pool_df["text"].astype(str).tolist(), y_pool, w_pool,
            epochs=stage1_epochs, lr=stage1_lr, dev=device, save_dir=stage1_dir, name="p5b-s1",
        )
        s1_probs, _ = predict_probs_and_feats(clf, tok, folds_df["text"].astype(str).tolist(), device)
        print(f"[Phase5B] Stage 1 Zero-Shot train.csv k=18 BA: {evaluate_oof_full(y_train, s1_probs):.4f}", flush=True)
        if on_checkpoint is not None:
            on_checkpoint()
        del clf
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[Phase5B] Resuming from Stage 1 checkpoint at {stage1_dir}", flush=True)

    oof_linear = np.zeros((len(folds_df), len(labels)), dtype=np.float64)
    oof_wpca = np.zeros((len(folds_df), len(labels)), dtype=np.float64)

    for fold in range(folds_df["fold"].nunique()):
        tr_mask = (folds_df["fold"] != fold).to_numpy()
        va_mask = (folds_df["fold"] == fold).to_numpy()
        fold_dir = out_root / f"fold_{fold}"
        val_lin_file = fold_dir / "val_probs.npy"
        val_wpca_file = fold_dir / "val_wpca_probs.npy"

        if (fold_dir / "readout_head.pt").exists() and val_lin_file.exists() and val_wpca_file.exists():
            print(f"[Phase5B] Fold {fold} complete, loading cached OOFs", flush=True)
            oof_linear[va_mask] = np.load(val_lin_file)
            oof_wpca[va_mask] = np.load(val_wpca_file)
            continue

        tok, fold_clf = create_multilayer_lora_model(
            model_id, num_labels=len(labels), lora_r=lora_r, lora_alpha=lora_alpha,
            load_in_4bit=False, torch_dtype=torch.bfloat16,
        )
        s1_adapter = load_file(str(stage1_dir / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(fold_clf.backbone, s1_adapter)
        s1_head = torch.load(stage1_dir / "readout_head.pt", map_location="cpu", weights_only=True)
        fold_clf.layer_norms.load_state_dict(s1_head["layer_norms"])
        fold_clf.head.load_state_dict(s1_head["head"])
        fold_clf.to(device)

        tr_texts = folds_df.loc[tr_mask, "text"].astype(str).tolist()
        va_texts = folds_df.loc[va_mask, "text"].astype(str).tolist()
        w_tr = np.ones(tr_mask.sum(), dtype=np.float32)

        if not (fold_dir / "readout_head.pt").exists():
            run_stage(
                fold_clf, tok, tr_texts, y_train[tr_mask], w_tr,
                epochs=stage2_epochs, lr=stage2_lr, dev=device,
                val_texts=va_texts, val_y=y_train[va_mask], save_dir=fold_dir, name=f"p5b-f{fold}",
            )

        best_adapter = load_file(str(fold_dir / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(fold_clf.backbone, best_adapter)
        best_head = torch.load(fold_dir / "readout_head.pt", map_location="cpu", weights_only=True)
        fold_clf.layer_norms.load_state_dict(best_head["layer_norms"])
        fold_clf.head.load_state_dict(best_head["head"])
        fold_clf.to(device)

        _, tr_feats = predict_probs_and_feats(fold_clf, tok, tr_texts, device)
        val_p, va_feats = predict_probs_and_feats(fold_clf, tok, va_texts, device)

        wpca = WPCAGaussianHead(n_components=wpca_dim, temperature=1.0).fit(tr_feats, y_train[tr_mask])
        val_wp = wpca.predict_proba(va_feats)
        np.savez_compressed(fold_dir / "wpca_head.npz", **wpca.state_dict())

        oof_linear[va_mask] = val_p
        oof_wpca[va_mask] = val_wp
        np.save(val_lin_file, val_p)
        np.save(val_wpca_file, val_wp)

        print(
            f"[Phase5B] Fold {fold} Linear BA={evaluate_oof_full(y_train[va_mask], val_p):.4f} | "
            f"WPCA BA={evaluate_oof_full(y_train[va_mask], val_wp):.4f} (shrinkage={wpca.shrinkage_:.4f})",
            flush=True,
        )
        if on_checkpoint is not None:
            on_checkpoint()
        del fold_clf, tr_feats, va_feats
        gc.collect()
        torch.cuda.empty_cache()

    oof_blend = blend_log_probs([oof_linear, oof_wpca], np.array([0.5, 0.5]))
    np.save(out_root / "oof_qwen3_8b_2stage_linear.npy", oof_linear)
    np.save(out_root / "oof_qwen3_8b_2stage_wpca.npy", oof_wpca)
    np.save(out_root / "oof_qwen3_8b_2stage_blend.npy", oof_blend)

    results = {}
    for tag, arr in [("Linear", oof_linear), ("WPCA", oof_wpca), ("Blend50/50", oof_blend)]:
        k18 = evaluate_oof_full(y_train, arr)
        k2, k2s = evaluate_oof_simulated_test(y_train, pids, arr, k=2, n_seeds=100)
        print(f"[Phase5B {tag}] OOF k=18: {k18:.4f} | OOF k=2: {k2:.4f} +/- {k2s:.4f}", flush=True)
        results[tag] = {"k18": k18, "k2": k2, "k2_std": k2s}

    audit = generate_error_audit(y_train, oof_blend, labels, label_to_lab)
    print(f"[Phase5B Blend] Within-family error share: {audit['within_family_error_share']:.1%}", flush=True)
    print(f"[Phase5B Blend] Worst-3: {audit['worst_3_classes']}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--folds-path", type=Path, required=True)
    ap.add_argument("--pool-path", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--stage1-max-rows", type=int, default=72_000)
    ap.add_argument("--stage1-epochs", type=int, default=1)
    ap.add_argument("--stage2-epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--wpca-dim", type=int, default=256)
    args = ap.parse_args()

    train_phase5b_two_stage(
        model_id=args.model_id,
        folds_path=args.folds_path,
        pool_path=args.pool_path,
        out_root=args.out_root,
        stage1_max_rows=args.stage1_max_rows,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        wpca_dim=args.wpca_dim,
    )


if __name__ == "__main__":
    main()
