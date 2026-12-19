"""Two-Stage (Clean Open Pool -> 5-Fold Train) Bidirectional Encoder Trainer (DDP + FP16)."""

from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, get_label_to_lab, load_config
from src.eval.metrics import (
    evaluate_oof_full,
    evaluate_oof_simulated_test,
    generate_error_audit,
)


def remap_desklib_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Remap desklib/ai-text-detector-v1.01 keys (`model.*` -> `deberta.*`) and drop binary head."""
    remapped: dict[str, Any] = {}
    for k, v in state_dict.items():
        if k.startswith("classifier.") or k.startswith("head.") or k.startswith("pooler."):
            continue
        if k.startswith("model."):
            remapped["deberta." + k[len("model.") :]] = v
        elif k.startswith("deberta."):
            remapped[k] = v
    return remapped


def save_fp16_checkpoint(raw_model, tokenizer, save_dir: Path) -> None:
    """Save model weights in fp16 safetensors without altering live fp32 training weights."""
    save_dir.mkdir(parents=True, exist_ok=True)
    state_fp16 = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in raw_model.state_dict().items()
    }
    raw_model.save_pretrained(save_dir, state_dict=state_fp16, safe_serialization=True)
    tokenizer.save_pretrained(save_dir)


def enable_grad_ckpt(model) -> None:
    """Enable DDP-safe non-reentrant gradient checkpointing to fit T4 15GB VRAM."""
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()


def load_encoder_and_tokenizer(backbone: str, num_labels: int):
    """Load tokenizer and AutoModelForSequenceClassification with T4-safe settings."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    if backbone == "desklib-deberta-v3-large":
        base_id = "microsoft/deberta-v3-large"
        tok = AutoTokenizer.from_pretrained(base_id)
        cfg = AutoConfig.from_pretrained(base_id, num_labels=num_labels)
        model = AutoModelForSequenceClassification.from_config(cfg)
        try:
            from huggingface_hub import hf_hub_download

            try:
                sf_path = hf_hub_download("desklib/ai-text-detector-v1.01", "model.safetensors")
                from safetensors.torch import load_file

                raw_sd = load_file(sf_path, device="cpu")
            except Exception:
                bin_path = hf_hub_download("desklib/ai-text-detector-v1.01", "pytorch_model.bin")
                raw_sd = torch.load(bin_path, map_location="cpu", weights_only=True)
            remapped = remap_desklib_state_dict(raw_sd)
            missing, unexpected = model.load_state_dict(remapped, strict=False)
            print(
                f"[desklib] Loaded {len(remapped)} tensors into DeBERTa-v3-Large "
                f"(missing={len(missing)}, unexpected={len(unexpected)})",
                flush=True,
            )
        except Exception as exc:
            print(f"[desklib] Fallback to {base_id} due to: {exc}", flush=True)
            model = AutoModelForSequenceClassification.from_pretrained(base_id, config=cfg)
        return tok, model

    if backbone == "modernbert-large":
        model_id = "answerdotai/ModernBERT-large"
        tok = AutoTokenizer.from_pretrained(model_id)
        cfg = AutoConfig.from_pretrained(model_id, num_labels=num_labels)
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            config=cfg,
            attn_implementation="sdpa",
            torch_dtype=torch.float32,
        )
        return tok, model

    raise ValueError(f"Unsupported backbone: {backbone}")


def main() -> None:
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, Dataset, DistributedSampler
    from transformers import AutoModelForSequenceClassification, get_cosine_schedule_with_warmup

    class PassageDataset(Dataset):
        def __init__(self, texts: list[str], labels: np.ndarray | None = None, weights: np.ndarray | None = None):
            self.texts = texts
            self.labels = labels
            self.weights = weights

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int):
            item = {"text": self.texts[idx]}
            if self.labels is not None:
                item["label"] = int(self.labels[idx])
            if self.weights is not None:
                item["weight"] = float(self.weights[idx])
            return item

    def make_collate_fn(tokenizer, max_length: int):
        def collate(batch: list[dict]):
            enc = tokenizer(
                [b["text"] for b in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            if "label" in batch[0]:
                enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
            if "weight" in batch[0]:
                enc["weights"] = torch.tensor([b["weight"] for b in batch], dtype=torch.float32)
            return enc

        return collate

    @torch.no_grad()
    def predict_probs(model, texts: list[str], tokenizer, max_length: int, batch_size: int, device: torch.device) -> np.ndarray:
        model.eval()
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        ds = PassageDataset(sorted_texts)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate_fn(tokenizer, max_length))

        all_probs = []
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            all_probs.append(F.softmax(logits.float(), dim=-1).cpu().numpy())

        sorted_probs = np.concatenate(all_probs, axis=0)
        restored = np.empty_like(sorted_probs)
        restored[order] = sorted_probs
        return restored

    def train_one_stage(
        model,
        tokenizer,
        texts: list[str],
        labels: np.ndarray,
        weights: np.ndarray,
        epochs: int,
        lr: float,
        batch_size: int,
        grad_accum: int,
        max_length: int,
        label_smoothing: float,
        device: torch.device,
        rank: int,
        world_size: int,
        val_texts: list[str] | None = None,
        val_labels: np.ndarray | None = None,
        save_best_dir: Path | None = None,
        stage_name: str = "stage",
    ) -> float:
        ds = PassageDataset(texts, labels, weights)
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=42) if world_size > 1 else None
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=2,
            pin_memory=True,
            collate_fn=make_collate_fn(tokenizer, max_length),
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(loader) / grad_accum) * epochs)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(0.06 * total_steps)),
            num_training_steps=total_steps,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best_score = -1.0
        raw_model = model.module if isinstance(model, DDP) else model

        for epoch in range(1, epochs + 1):
            if sampler is not None:
                sampler.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            t0 = time.time()

            for step, batch in enumerate(loader, start=1):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                y = batch["labels"].to(device, non_blocking=True)
                w = batch["weights"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                    per_sample = F.cross_entropy(logits, y, reduction="none", label_smoothing=label_smoothing)
                    loss = (per_sample * w).mean() / grad_accum

                scaler.scale(loss).backward()
                running_loss += float(loss.item() * grad_accum)

                if step % grad_accum == 0 or step == len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                if rank == 0 and (step % 500 == 0 or step == len(loader)):
                    print(
                        f"[{stage_name}] ep={epoch}/{epochs} step={step}/{len(loader)} "
                        f"loss={running_loss / step:.4f} elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

            if world_size > 1:
                dist.barrier()

            if rank == 0 and val_texts is not None and val_labels is not None:
                val_probs = predict_probs(raw_model, val_texts, tokenizer, max_length, batch_size * 2, device)
                score = evaluate_oof_full(val_labels, val_probs)
                print(f"[{stage_name}] ep={epoch} val_k18_BA={score:.4f}", flush=True)
                if score > best_score:
                    best_score = score
                    if save_best_dir is not None:
                        save_fp16_checkpoint(raw_model, tokenizer, save_best_dir)
            elif rank == 0 and save_best_dir is not None and epoch == epochs:
                save_fp16_checkpoint(raw_model, tokenizer, save_best_dir)

            if world_size > 1:
                dist.barrier()

        return best_score

    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["desklib-deberta-v3-large", "modernbert-large"], required=True)
    parser.add_argument("--folds-path", required=True)
    parser.add_argument("--pool-path", required=True)
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--config-path", default=str(PROJECT_ROOT / "configs" / "competition.yaml"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--stage1-epochs", type=int, default=1)
    parser.add_argument("--stage1-max-rows", type=int, default=120_000)
    parser.add_argument("--stage2-epochs", type=int, default=5)
    parser.add_argument("--stage1-lr", type=float, default=2e-5)
    parser.add_argument("--stage2-lr", type=float, default=1.5e-5)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    cfg = load_config(args.config_path)
    labels = cfg["labels"]
    label_to_idx = {l: i for i, l in enumerate(labels)}
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(args.folds_path)
    test_df = pd.read_csv(args.test_path)
    pool_df = pd.read_parquet(args.pool_path)

    # Normalize v23 open-pool schema (w -> sample_weight) and enforce strict train leak guard
    pool_df = pool_df[pool_df["model"].isin(labels)].copy()
    if "sample_weight" not in pool_df.columns:
        if "w" in pool_df.columns:
            pool_df["sample_weight"] = pool_df["w"].fillna(1.0).astype(np.float32)
        else:
            pool_df["sample_weight"] = 1.0
    pool_df["text"] = pool_df["text"].fillna("").astype(str)
    train_texts_set = set(folds_df["text"].fillna("").astype(str).str.strip().tolist())
    pool_df = pool_df[~pool_df["text"].str.strip().isin(train_texts_set)]
    pool_df = pool_df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)

    if args.stage1_max_rows and len(pool_df) > args.stage1_max_rows:
        per_class = args.stage1_max_rows // len(labels)
        pool_df = (
            pool_df.sort_values("sample_weight", ascending=False)
            .groupby("model", group_keys=False)
            .head(per_class)
            .sample(frac=1.0, random_state=42)
            .reset_index(drop=True)
        )
        if rank == 0:
            print(f"Stage 1 stratified pool rows: {len(pool_df)} (from {args.pool_path})", flush=True)

    y_pool = pool_df["model"].map(label_to_idx).to_numpy()
    w_pool = pool_df["sample_weight"].clip(0.2, 3.0).to_numpy(dtype=np.float32)
    y_train = folds_df["model"].map(label_to_idx).to_numpy()

    stage1_dir = out_dir / "stage1_pool"
    tok, base_model = load_encoder_and_tokenizer(args.backbone, num_labels=len(labels))
    enable_grad_ckpt(base_model)
    base_model.to(device)
    ddp_model = DDP(base_model, device_ids=[local_rank]) if world_size > 1 else base_model

    if rank == 0:
        print(f"=== Stage 1: Pre-training {args.backbone} on {len(pool_df)} clean pool rows ===", flush=True)
    train_one_stage(
        model=ddp_model,
        tokenizer=tok,
        texts=pool_df["text"].astype(str).tolist(),
        labels=y_pool,
        weights=w_pool,
        epochs=args.stage1_epochs,
        lr=args.stage1_lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        label_smoothing=0.05,
        device=device,
        rank=rank,
        world_size=world_size,
        save_best_dir=stage1_dir,
        stage_name=f"{args.backbone}-s1",
    )

    if rank == 0:
        s1_probs = predict_probs(
            base_model, folds_df["text"].astype(str).tolist(), tok, args.max_length, args.batch_size * 2, device
        )
        s1_k18 = evaluate_oof_full(y_train, s1_probs)
        print(f"[{args.backbone}] Stage 1 Zero-Shot on train.csv k=18 BA: {s1_k18:.4f}", flush=True)

    del ddp_model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier()

    oof_probs = np.zeros((len(folds_df), len(labels)), dtype=np.float64)
    test_probs = np.zeros((len(test_df), len(labels)), dtype=np.float64)
    n_folds = folds_df["fold"].nunique()

    for fold in range(n_folds):
        tr_mask = (folds_df["fold"] != fold).to_numpy()
        va_mask = (folds_df["fold"] == fold).to_numpy()
        fold_dir = out_dir / f"fold_{fold}"

        fold_model = AutoModelForSequenceClassification.from_pretrained(
            stage1_dir,
            attn_implementation="sdpa" if args.backbone == "modernbert-large" else None,
            torch_dtype=torch.float32,
        )
        enable_grad_ckpt(fold_model)
        fold_model.to(device)
        ddp_fold = DDP(fold_model, device_ids=[local_rank]) if world_size > 1 else fold_model

        tr_texts = folds_df.loc[tr_mask, "text"].astype(str).tolist()
        va_texts = folds_df.loc[va_mask, "text"].astype(str).tolist()
        w_tr = np.ones(tr_mask.sum(), dtype=np.float32)

        train_one_stage(
            model=ddp_fold,
            tokenizer=tok,
            texts=tr_texts,
            labels=y_train[tr_mask],
            weights=w_tr,
            epochs=args.stage2_epochs,
            lr=args.stage2_lr,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            max_length=args.max_length,
            label_smoothing=0.05,
            device=device,
            rank=rank,
            world_size=world_size,
            val_texts=va_texts,
            val_labels=y_train[va_mask],
            save_best_dir=fold_dir,
            stage_name=f"{args.backbone}-f{fold}",
        )

        del ddp_fold, fold_model
        gc.collect()
        torch.cuda.empty_cache()
        if world_size > 1:
            dist.barrier()

        if rank == 0:
            best_m = AutoModelForSequenceClassification.from_pretrained(fold_dir).to(device)
            oof_probs[va_mask] = predict_probs(best_m, va_texts, tok, args.max_length, args.batch_size * 2, device)
            test_probs += predict_probs(
                best_m, test_df["text"].astype(str).tolist(), tok, args.max_length, args.batch_size * 2, device
            ) / n_folds
            del best_m
            gc.collect()
            torch.cuda.empty_cache()

        if world_size > 1:
            dist.barrier()

    if rank == 0:
        shutil.rmtree(stage1_dir, ignore_errors=True)
        np.save(out_dir / f"oof_{args.backbone}.npy", oof_probs)
        np.save(out_dir / f"test_{args.backbone}.npy", test_probs)

        k18 = evaluate_oof_full(y_train, oof_probs)
        k2_mean, k2_std = evaluate_oof_simulated_test(
            y_train, folds_df["prompt_id"].to_numpy(), oof_probs,
            k=cfg["validation"]["sim_test_k"], n_seeds=cfg["validation"]["sim_test_seeds"],
        )
        audit = generate_error_audit(y_train, oof_probs, labels, get_label_to_lab(cfg))
        print(f"[{args.backbone}] FINAL OOF k=18: {k18:.4f} | OOF k=2: {k2_mean:.4f} +/- {k2_std:.4f}", flush=True)
        print(f"Within-family error share: {audit['within_family_error_rate']:.1%}", flush=True)
        print(f"Worst-3 classes: {[(k, round(v, 3)) for k, v in audit['worst_3']]}", flush=True)
        print(f"Top-5 confusions: {audit['top_5_confusions']}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
