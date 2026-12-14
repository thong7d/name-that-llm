"""Phase 7.2 Unified A100 (bf16) Two-Stage Trainer: Full 348k Open Pool -> 5-Fold Train + WPCA Head.

Supports:
  - Causal LLMs with 8-depth Multi-Layer LoRA + Linear & WPCA-256 heads:
      * Qwen/Qwen3-14B-Base
      * Llama-3.1-8B-Base
      * Qwen/Qwen3-Embedding-8B (with optional --text-prefix)
  - Bidirectional Encoders (full fine-tune in bf16 + SDPA):
      * answerdotai/ModernBERT-large (v2 on 348k pool, max_len=512)

Features:
  - Automatic leak-free Open Pool cleaning/merging (348k route-checked pool + optional prvsiyan extended dataset)
  - Pure bf16 + TF32 + gradient checkpointing (fits Qwen3-14B-Base on single 40GB/80GB A100)
  - Resume-safe per-stage and per-fold checkpointing (skips completed Stage 1 / folds)
  - Exports lightweight Kaggle-ready adapters + verified wpca_head.npz + OOF arrays
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, get_label_to_lab, load_config
from src.data.clean_open_pool import clean_open_pool_dataframe
from src.eval.metrics import evaluate_oof_full, evaluate_oof_simulated_test, generate_error_audit
from src.models.llm_multilayer_lora import create_multilayer_lora_model, save_multilayer_lora
from src.models.wpca_gaussian import WPCAGaussianHead


def _apply_prefix(texts: list[str], prefix: str) -> list[str]:
    if not prefix:
        return texts
    return [prefix + t for t in texts]


def _load_and_merge_pools(
    pool_paths: list[str],
    train_df: pd.DataFrame,
    labels: list[str],
    max_rows: int,
) -> pd.DataFrame:
    frames = []
    for raw_p in pool_paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Pool file not found: {p}")
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        if "sample_weight" not in df.columns:
            cleaned, stats = clean_open_pool_dataframe(df, train_df, labels)
            print(f"[Pool:{p.name}] Cleaned {stats}", flush=True)
            frames.append(cleaned[["text", "model", "sample_weight"]])
        else:
            valid = df[df["model"].isin(labels)].copy()
            frames.append(valid[["text", "model", "sample_weight"]])

    merged = pd.concat(frames, axis=0, ignore_index=True)
    merged["text"] = merged["text"].fillna("").astype(str)
    merged = merged.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)

    # Strict leak guard against official train.csv exact texts
    train_set = set(train_df["text"].fillna("").astype(str).str.strip().tolist())
    merged = merged[~merged["text"].str.strip().isin(train_set)].reset_index(drop=True)

    if max_rows > 0 and len(merged) > max_rows:
        per_class = max(1, max_rows // len(labels))
        merged = (
            merged.sort_values("sample_weight", ascending=False)
            .groupby("model", group_keys=False)
            .head(per_class)
            .sample(frac=1.0, random_state=42)
            .reset_index(drop=True)
        )
    else:
        merged = merged.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return merged


def _verify_npz(path: Path) -> None:
    data = np.load(path, allow_pickle=False)
    if len(data.files) == 0:
        raise RuntimeError(f"Empty npz archive: {path}")
    _ = data["means"].shape


def run_llm_lora_a100(args, cfg: dict, folds_df: pd.DataFrame, pool_df: pd.DataFrame) -> None:
    import torch
    import torch.nn.functional as F
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader, Dataset
    from transformers import get_cosine_schedule_with_warmup

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = cfg["labels"]
    label_to_idx = {l: i for i, l in enumerate(labels)}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_pool = pool_df["model"].map(label_to_idx).to_numpy(dtype=np.int64)
    w_pool = pool_df["sample_weight"].clip(0.2, 3.0).to_numpy(dtype=np.float32)
    y_train = folds_df["model"].map(label_to_idx).to_numpy(dtype=np.int64)
    train_texts_all = _apply_prefix(folds_df["text"].fillna("").astype(str).tolist(), args.text_prefix)
    pool_texts_all = _apply_prefix(pool_df["text"].fillna("").astype(str).tolist(), args.text_prefix)

    class TextDS(Dataset):
        def __init__(self, texts: list[str], y=None, w=None):
            self.texts = texts
            self.y = y
            self.w = w

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, i: int):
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
                max_length=args.max_length,
                return_tensors="pt",
            )
            if "y" in batch[0]:
                enc["labels"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
            if "w" in batch[0]:
                enc["weights"] = torch.tensor([b["w"] for b in batch], dtype=torch.float32)
            return enc

        return collate

    @torch.no_grad()
    def extract_probs_and_feats(clf, tok, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        clf.eval()
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        loader = DataLoader(
            TextDS(sorted_texts),
            batch_size=max(1, args.eval_batch_size),
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=make_collate(tok),
        )
        p_chunks, f_chunks = [], []
        for batch in loader:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feats = clf.extract_features(
                    batch["input_ids"].to(device, non_blocking=True),
                    batch["attention_mask"].to(device, non_blocking=True),
                )
                logits = clf.head(feats)
            p_chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
            f_chunks.append(feats.float().cpu().numpy())
        sp = np.concatenate(p_chunks, axis=0)
        sf = np.concatenate(f_chunks, axis=0)
        rp = np.empty_like(sp)
        rf = np.empty_like(sf)
        rp[order] = sp
        rf[order] = sf
        return rp, rf

    def train_loop(clf, tok, texts, y, w, epochs, lr, val_texts=None, val_y=None, save_dir: Path | None = None, tag="s1"):
        ds = TextDS(texts, y, w)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=make_collate(tok),
        )
        trainable = [p for p in clf.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(loader) / args.grad_accum) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.06 * total_steps)), total_steps)

        best_ba = -1.0
        for ep in range(1, epochs + 1):
            clf.train()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            t0 = time.time()
            for step, batch in enumerate(loader, start=1):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = clf(
                        batch["input_ids"].to(device, non_blocking=True),
                        batch["attention_mask"].to(device, non_blocking=True),
                    )
                    per_s = F.cross_entropy(
                        logits.float(),
                        batch["labels"].to(device, non_blocking=True),
                        reduction="none",
                        label_smoothing=0.05,
                    )
                    loss = (per_s * batch["weights"].to(device, non_blocking=True)).mean() / args.grad_accum
                loss.backward()
                loss_sum += float(loss.item() * args.grad_accum)

                if step % args.grad_accum == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

                if step % 200 == 0 or step == len(loader):
                    print(f"[{tag}] ep={ep}/{epochs} step={step}/{len(loader)} loss={loss_sum/step:.4f} ({time.time()-t0:.1f}s)", flush=True)

            if val_texts is not None and val_y is not None:
                vp, _ = extract_probs_and_feats(clf, tok, val_texts)
                ba = evaluate_oof_full(val_y, vp)
                print(f"[{tag}] ep={ep} val_k18_BA={ba:.4f}", flush=True)
                if ba > best_ba:
                    best_ba = ba
                    if save_dir is not None:
                        save_multilayer_lora(clf, tok, save_dir)
            elif save_dir is not None and ep == epochs:
                save_multilayer_lora(clf, tok, save_dir)
        return best_ba

    # Stage 1: Open Pool Pre-training (resume-safe)
    stage1_dir = out_dir / "stage1_pool"
    stage1_done = (stage1_dir / "adapter_model.safetensors").exists() and (stage1_dir / "readout_head.pt").exists()
    if args.resume and stage1_done:
        print(f"[{args.run_name}] Skipping Stage 1 (found checkpoint at {stage1_dir})", flush=True)
    else:
        tok, clf = create_multilayer_lora_model(
            args.model_id,
            num_labels=len(labels),
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            load_in_4bit=args.load_in_4bit,
            torch_dtype=torch.bfloat16,
            device_map={"": 0} if args.load_in_4bit else None,
        )
        clf.to(device)
        print(f"[{args.run_name}] Stage 1 starting | rows={len(pool_texts_all)} | layers={clf.layer_indices}", flush=True)
        train_loop(
            clf, tok, pool_texts_all, y_pool, w_pool,
            epochs=args.stage1_epochs, lr=args.stage1_lr, save_dir=stage1_dir, tag=f"{args.run_name}-s1",
        )
        s1_p, _ = extract_probs_and_feats(clf, tok, train_texts_all)
        print(f"[{args.run_name}] Stage 1 Zero-Shot train.csv k=18 BA: {evaluate_oof_full(y_train, s1_p):.4f}", flush=True)
        del clf
        gc.collect()
        torch.cuda.empty_cache()

    # Stage 2: 5-Fold Fine-Tuning + WPCA-256 Head + OOF Embedding Export
    oof_lin = np.zeros((len(folds_df), len(labels)), dtype=np.float64)
    oof_wpca = np.zeros((len(folds_df), len(labels)), dtype=np.float64)
    oof_feats: np.ndarray | None = None

    for fold in range(folds_df["fold"].nunique()):
        tr_mask = (folds_df["fold"] != fold).to_numpy()
        va_mask = (folds_df["fold"] == fold).to_numpy()
        fold_dir = out_dir / f"fold_{fold}"
        f_lin_path = fold_dir / "oof_val_linear.npy"
        f_wpca_path = fold_dir / "oof_val_wpca.npy"
        f_emb_path = fold_dir / "oof_val_feats.npy"
        wpca_npz = fold_dir / "wpca_head.npz"

        if args.resume and f_lin_path.exists() and f_wpca_path.exists() and wpca_npz.exists():
            _verify_npz(wpca_npz)
            oof_lin[va_mask] = np.load(f_lin_path)
            oof_wpca[va_mask] = np.load(f_wpca_path)
            if f_emb_path.exists():
                va_f = np.load(f_emb_path)
                if oof_feats is None:
                    oof_feats = np.zeros((len(folds_df), va_f.shape[1]), dtype=np.float32)
                oof_feats[va_mask] = va_f
            print(f"[{args.run_name}] Skipping fold {fold} (verified checkpoint)", flush=True)
            continue

        tok, clf = create_multilayer_lora_model(
            args.model_id,
            num_labels=len(labels),
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            load_in_4bit=args.load_in_4bit,
            torch_dtype=torch.bfloat16,
            device_map={"": 0} if args.load_in_4bit else None,
        )
        s1_adapter = load_file(str(stage1_dir / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(clf.backbone, s1_adapter)
        s1_head = torch.load(stage1_dir / "readout_head.pt", map_location="cpu", weights_only=True)
        clf.layer_norms.load_state_dict(s1_head["layer_norms"])
        clf.head.load_state_dict(s1_head["head"])
        clf.to(device)

        tr_texts = [train_texts_all[i] for i in np.flatnonzero(tr_mask)]
        va_texts = [train_texts_all[i] for i in np.flatnonzero(va_mask)]
        train_loop(
            clf, tok, tr_texts, y_train[tr_mask], np.ones(tr_mask.sum(), dtype=np.float32),
            epochs=args.stage2_epochs, lr=args.stage2_lr,
            val_texts=va_texts, val_y=y_train[va_mask], save_dir=fold_dir, tag=f"{args.run_name}-f{fold}",
        )

        # Reload best checkpoint for this fold & fit WPCA-256 Gaussian Head
        best_adapter = load_file(str(fold_dir / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(clf.backbone, best_adapter)
        best_head = torch.load(fold_dir / "readout_head.pt", map_location="cpu", weights_only=True)
        clf.layer_norms.load_state_dict(best_head["layer_norms"])
        clf.head.load_state_dict(best_head["head"])
        clf.to(device)

        _, tr_feats = extract_probs_and_feats(clf, tok, tr_texts)
        va_lin, va_feats = extract_probs_and_feats(clf, tok, va_texts)
        wpca = WPCAGaussianHead(n_components=args.wpca_dim).fit(tr_feats, y_train[tr_mask])
        va_wpca = wpca.predict_proba(va_feats)

        np.savez(wpca_npz, **wpca.state_dict())
        _verify_npz(wpca_npz)
        np.save(f_lin_path, va_lin)
        np.save(f_wpca_path, va_wpca)
        np.save(f_emb_path, va_feats.astype(np.float32))

        oof_lin[va_mask] = va_lin
        oof_wpca[va_mask] = va_wpca
        if oof_feats is None:
            oof_feats = np.zeros((len(folds_df), va_feats.shape[1]), dtype=np.float32)
        oof_feats[va_mask] = va_feats.astype(np.float32)

        print(
            f"[{args.run_name}-f{fold}] Linear BA={evaluate_oof_full(y_train[va_mask], va_lin):.4f} "
            f"| WPCA BA={evaluate_oof_full(y_train[va_mask], va_wpca):.4f}",
            flush=True,
        )
        del clf
        gc.collect()
        torch.cuda.empty_cache()

    np.save(out_dir / f"oof_{args.run_name}_linear.npy", oof_lin)
    np.save(out_dir / f"oof_{args.run_name}_wpca.npy", oof_wpca)
    if oof_feats is not None:
        np.save(out_dir / f"oof_{args.run_name}_feats.npy", oof_feats)

    k18_l = evaluate_oof_full(y_train, oof_lin)
    k2_l, k2_ls = evaluate_oof_simulated_test(y_train, folds_df["prompt_id"].to_numpy(), oof_lin, k=2, n_seeds=100)
    k18_w = evaluate_oof_full(y_train, oof_wpca)
    k2_w, k2_ws = evaluate_oof_simulated_test(y_train, folds_df["prompt_id"].to_numpy(), oof_wpca, k=2, n_seeds=100)
    audit = generate_error_audit(y_train, oof_lin, labels, get_label_to_lab(cfg))
    summary = {
        "run_name": args.run_name,
        "model_id": args.model_id,
        "labels": labels,
        "text_prefix": args.text_prefix,
        "max_length": args.max_length,
        "lora_r": args.lora_r,
        "k18_linear": round(k18_l, 5),
        "k2_linear_mean": round(k2_l, 5),
        "k2_linear_std": round(k2_ls, 5),
        "k18_wpca": round(k18_w, 5),
        "k2_wpca_mean": round(k2_w, 5),
        "k2_wpca_std": round(k2_ws, 5),
        "within_family_error_rate": round(audit["within_family_error_rate"], 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.run_name}] DONE: {json.dumps(summary)}", flush=True)


def run_encoder_a100(args, cfg: dict, folds_df: pd.DataFrame, pool_df: pd.DataFrame) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = cfg["labels"]
    label_to_idx = {l: i for i, l in enumerate(labels)}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_pool = pool_df["model"].map(label_to_idx).to_numpy(dtype=np.int64)
    w_pool = pool_df["sample_weight"].clip(0.2, 3.0).to_numpy(dtype=np.float32)
    y_train = folds_df["model"].map(label_to_idx).to_numpy(dtype=np.int64)
    train_texts = folds_df["text"].fillna("").astype(str).tolist()
    pool_texts = pool_df["text"].fillna("").astype(str).tolist()
    tok = AutoTokenizer.from_pretrained(args.model_id)
    is_modern = "modernbert" in args.model_id.lower()

    class TextDS(Dataset):
        def __init__(self, texts, y=None, w=None):
            self.texts, self.y, self.w = texts, y, w

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, i):
            d = {"text": self.texts[i]}
            if self.y is not None:
                d["y"] = int(self.y[i])
            if self.w is not None:
                d["w"] = float(self.w[i])
            return d

    def collate(batch):
        enc = tok([b["text"] for b in batch], padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        if "y" in batch[0]:
            enc["labels"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
        if "w" in batch[0]:
            enc["weights"] = torch.tensor([b["w"] for b in batch], dtype=torch.float32)
        return enc

    @torch.no_grad()
    def predict_probs(model, texts):
        model.eval()
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        loader = DataLoader(TextDS(sorted_texts), batch_size=args.eval_batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate)
        chunks = []
        for batch in loader:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(batch["input_ids"].to(device, non_blocking=True), batch["attention_mask"].to(device, non_blocking=True)).logits
            chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        sp = np.concatenate(chunks, axis=0)
        rp = np.empty_like(sp)
        rp[order] = sp
        return rp

    def train_enc(model, texts, y, w, epochs, lr, val_texts=None, val_y=None, save_dir: Path | None = None, tag="enc"):
        loader = DataLoader(TextDS(texts, y, w), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(loader) / args.grad_accum) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.06 * total_steps)), total_steps)
        best_ba = -1.0
        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            t0 = time.time()
            for step, batch in enumerate(loader, start=1):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(batch["input_ids"].to(device, non_blocking=True), batch["attention_mask"].to(device, non_blocking=True)).logits
                    per_s = F.cross_entropy(logits.float(), batch["labels"].to(device, non_blocking=True), reduction="none", label_smoothing=0.05)
                    loss = (per_s * batch["weights"].to(device, non_blocking=True)).mean() / args.grad_accum
                loss.backward()
                loss_sum += float(loss.item() * args.grad_accum)
                if step % args.grad_accum == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                if step % 300 == 0 or step == len(loader):
                    print(f"[{tag}] ep={ep}/{epochs} step={step}/{len(loader)} loss={loss_sum/step:.4f} ({time.time()-t0:.1f}s)", flush=True)
            if val_texts is not None and val_y is not None:
                vp = predict_probs(model, val_texts)
                ba = evaluate_oof_full(val_y, vp)
                print(f"[{tag}] ep={ep} val_k18_BA={ba:.4f}", flush=True)
                if ba > best_ba:
                    best_ba = ba
                    if save_dir is not None:
                        save_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(save_dir)
                        tok.save_pretrained(save_dir)
            elif save_dir is not None and ep == epochs:
                save_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(save_dir)
                tok.save_pretrained(save_dir)
        return best_ba

    stage1_dir = out_dir / "stage1_pool"
    if not (args.resume and (stage1_dir / "config.json").exists()):
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_id,
            num_labels=len(labels),
            attn_implementation="sdpa" if is_modern else None,
            torch_dtype=torch.bfloat16,
            ignore_mismatched_sizes=True,
        ).to(device)
        train_enc(model, pool_texts, y_pool, w_pool, args.stage1_epochs, args.stage1_lr, save_dir=stage1_dir, tag=f"{args.run_name}-s1")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    oof = np.zeros((len(folds_df), len(labels)), dtype=np.float64)
    for fold in range(folds_df["fold"].nunique()):
        tr_mask = (folds_df["fold"] != fold).to_numpy()
        va_mask = (folds_df["fold"] == fold).to_numpy()
        fold_dir = out_dir / f"fold_{fold}"
        val_npy = fold_dir / "oof_val.npy"
        if args.resume and val_npy.exists() and (fold_dir / "config.json").exists():
            oof[va_mask] = np.load(val_npy)
            print(f"[{args.run_name}] Skipping fold {fold} (found checkpoint)", flush=True)
            continue
        model = AutoModelForSequenceClassification.from_pretrained(
            stage1_dir,
            attn_implementation="sdpa" if is_modern else None,
            torch_dtype=torch.bfloat16,
        ).to(device)
        tr_t = [train_texts[i] for i in np.flatnonzero(tr_mask)]
        va_t = [train_texts[i] for i in np.flatnonzero(va_mask)]
        train_enc(model, tr_t, y_train[tr_mask], np.ones(tr_mask.sum(), dtype=np.float32), args.stage2_epochs, args.stage2_lr, va_t, y_train[va_mask], fold_dir, f"{args.run_name}-f{fold}")
        best = AutoModelForSequenceClassification.from_pretrained(
            fold_dir, attn_implementation="sdpa" if is_modern else None, torch_dtype=torch.bfloat16
        ).to(device)
        vp = predict_probs(best, va_t)
        np.save(val_npy, vp)
        oof[va_mask] = vp
        del model, best
        gc.collect()
        torch.cuda.empty_cache()

    np.save(out_dir / f"oof_{args.run_name}.npy", oof)
    k18 = evaluate_oof_full(y_train, oof)
    k2_m, k2_s = evaluate_oof_simulated_test(y_train, folds_df["prompt_id"].to_numpy(), oof, k=2, n_seeds=100)
    print(f"[{args.run_name}] FINAL Encoder OOF k=18: {k18:.4f} | k=2: {k2_m:.4f} +/- {k2_s:.4f}", flush=True)


def main() -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["llm_lora", "encoder"], required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--folds-path", required=True)
    parser.add_argument("--pool-paths", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--config-path", default=str(PROJECT_ROOT / "configs" / "competition.yaml"))
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--wpca-dim", type=int, default=256)
    parser.add_argument("--stage1-max-rows", type=int, default=180_000)
    parser.add_argument("--stage1-epochs", type=int, default=1)
    parser.add_argument("--stage2-epochs", type=int, default=4)
    parser.add_argument("--stage1-lr", type=float, default=1.2e-4)
    parser.add_argument("--stage2-lr", type=float, default=8e-5)
    parser.add_argument("--text-prefix", default="")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config_path)
    folds_df = pd.read_parquet(args.folds_path)
    pool_df = _load_and_merge_pools(args.pool_paths, folds_df, cfg["labels"], args.stage1_max_rows)
    print(f"[{args.run_name}] Merged clean pool: {len(pool_df)} rows across {pool_df['model'].nunique()} classes", flush=True)

    if args.arch == "llm_lora":
        run_llm_lora_a100(args, cfg, folds_df, pool_df)
    else:
        run_encoder_a100(args, cfg, folds_df, pool_df)


if __name__ == "__main__":
    main()
