"""Two-Stage (Clean Open Pool -> 5-Fold Train) QLoRA Multi-Layer LLM Trainer for Kaggle 2xT4."""

from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, get_label_to_lab, load_config
from src.eval.metrics import (
    evaluate_oof_full,
    evaluate_oof_simulated_test,
    generate_error_audit,
)
from src.models.llm_multilayer_lora import create_multilayer_lora_model, save_multilayer_lora


def main() -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, Dataset, DistributedSampler
    from transformers import get_cosine_schedule_with_warmup

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--folds-path", required=True)
    parser.add_argument("--pool-path", required=True)
    parser.add_argument("--config-path", default=str(PROJECT_ROOT / "configs" / "competition.yaml"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--stage1-max-rows", type=int, default=18_000)
    parser.add_argument("--stage1-epochs", type=int, default=1)
    parser.add_argument("--stage2-epochs", type=int, default=4)
    parser.add_argument("--stage1-lr", type=float, default=1.5e-4)
    parser.add_argument("--stage2-lr", type=float, default=1e-4)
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
    pool_df = pd.read_parquet(args.pool_path)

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
        print(f"[{args.run_name}] Model={args.model_id} | Stage 1 rows={len(pool_df)} | Train={len(folds_df)}", flush=True)

    y_pool = pool_df["model"].map(label_to_idx).to_numpy()
    w_pool = pool_df["sample_weight"].clip(0.2, 3.0).to_numpy(dtype=np.float32)
    y_train = folds_df["model"].map(label_to_idx).to_numpy()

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
    def predict_probs(clf, tok, texts: list[str]) -> np.ndarray:
        clf.eval()
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        loader = DataLoader(TextDS(sorted_texts), batch_size=args.batch_size * 2, shuffle=False, collate_fn=make_collate(tok))
        chunks = []
        for batch in loader:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = clf(batch["input_ids"].to(device, non_blocking=True), batch["attention_mask"].to(device, non_blocking=True))
            chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        sorted_probs = np.concatenate(chunks, axis=0)
        restored = np.empty_like(sorted_probs)
        restored[order] = sorted_probs
        return restored

    def run_stage(model, tok, texts, y, w, epochs, lr, val_texts=None, val_y=None, save_dir: Path | None = None, name="s1"):
        ds = TextDS(texts, y, w)
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=42) if world_size > 1 else None
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=2,
            pin_memory=True,
            collate_fn=make_collate(tok),
        )
        raw_clf = model.module if isinstance(model, DDP) else model
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(loader) / args.grad_accum) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.06 * total_steps)), num_training_steps=total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        best_score = -1.0
        for ep in range(1, epochs + 1):
            if sampler is not None:
                sampler.set_epoch(ep)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            t0 = time.time()
            for step, batch in enumerate(loader, start=1):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    logits = model(batch["input_ids"].to(device, non_blocking=True), batch["attention_mask"].to(device, non_blocking=True))
                    per_s = F.cross_entropy(logits.float(), batch["labels"].to(device, non_blocking=True), reduction="none", label_smoothing=0.05)
                    loss = (per_s * batch["weights"].to(device, non_blocking=True)).mean() / args.grad_accum
                scaler.scale(loss).backward()
                loss_sum += float(loss.item() * args.grad_accum)

                if step % args.grad_accum == 0 or step == len(loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

                if rank == 0 and (step % 250 == 0 or step == len(loader)):
                    print(f"[{name}] ep={ep}/{epochs} step={step}/{len(loader)} loss={loss_sum/step:.4f} ({time.time()-t0:.1f}s)", flush=True)

            if world_size > 1:
                dist.barrier()

            if rank == 0 and val_texts is not None and val_y is not None:
                vp = predict_probs(raw_clf, tok, val_texts)
                sc = evaluate_oof_full(val_y, vp)
                print(f"[{name}] ep={ep} val_k18_BA={sc:.4f}", flush=True)
                if sc > best_score:
                    best_score = sc
                    if save_dir is not None:
                        save_multilayer_lora(raw_clf, tok, save_dir)
            elif rank == 0 and save_dir is not None and ep == epochs:
                save_multilayer_lora(raw_clf, tok, save_dir)

            if world_size > 1:
                dist.barrier()
        return best_score

    # Stage 1: Clean Open Pool Pre-training
    stage1_dir = out_dir / "stage1_pool"
    tok, clf = create_multilayer_lora_model(
        args.model_id,
        num_labels=len(labels),
        load_in_4bit=True,
        torch_dtype=torch.float16,
        device_map={"": local_rank},
    )
    clf.layer_norms.to(device)
    clf.head.to(device)
    ddp_clf = DDP(clf, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else clf

    if rank == 0:
        print(f"[{args.run_name}] Layer indices: {clf.layer_indices}", flush=True)

    run_stage(
        ddp_clf, tok, pool_df["text"].astype(str).tolist(), y_pool, w_pool,
        epochs=args.stage1_epochs, lr=args.stage1_lr, save_dir=stage1_dir, name=f"{args.run_name}-s1",
    )
    if rank == 0:
        s1_probs = predict_probs(clf, tok, folds_df["text"].astype(str).tolist())
        print(f"[{args.run_name}] Stage 1 Zero-Shot train.csv k=18 BA: {evaluate_oof_full(y_train, s1_probs):.4f}", flush=True)

    del ddp_clf, clf
    gc.collect()
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier()

    # Stage 2: 5-Fold Fine-Tuning
    oof_probs = np.zeros((len(folds_df), len(labels)), dtype=np.float64)
    for fold in range(folds_df["fold"].nunique()):
        tr_mask = (folds_df["fold"] != fold).to_numpy()
        va_mask = (folds_df["fold"] == fold).to_numpy()
        fold_dir = out_dir / f"fold_{fold}"

        tok, fold_clf = create_multilayer_lora_model(
            args.model_id,
            num_labels=len(labels),
            load_in_4bit=True,
            torch_dtype=torch.float16,
            device_map={"": local_rank},
        )
        s1_adapter = load_file(str(stage1_dir / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(fold_clf.backbone, s1_adapter)
        s1_head = torch.load(stage1_dir / "readout_head.pt", map_location="cpu", weights_only=True)
        fold_clf.layer_norms.load_state_dict(s1_head["layer_norms"])
        fold_clf.head.load_state_dict(s1_head["head"])
        fold_clf.layer_norms.to(device)
        fold_clf.head.to(device)
        ddp_fold = DDP(fold_clf, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else fold_clf

        tr_texts = folds_df.loc[tr_mask, "text"].astype(str).tolist()
        va_texts = folds_df.loc[va_mask, "text"].astype(str).tolist()
        w_tr = np.ones(tr_mask.sum(), dtype=np.float32)

        run_stage(
            ddp_fold, tok, tr_texts, y_train[tr_mask], w_tr,
            epochs=args.stage2_epochs, lr=args.stage2_lr,
            val_texts=va_texts, val_y=y_train[va_mask], save_dir=fold_dir, name=f"{args.run_name}-f{fold}",
        )

        if rank == 0:
            best_adapter = load_file(str(fold_dir / "adapter_model.safetensors"), device="cpu")
            set_peft_model_state_dict(fold_clf.backbone, best_adapter)
            best_head = torch.load(fold_dir / "readout_head.pt", map_location="cpu", weights_only=True)
            fold_clf.layer_norms.load_state_dict(best_head["layer_norms"])
            fold_clf.head.load_state_dict(best_head["head"])
            fold_clf.layer_norms.to(device)
            fold_clf.head.to(device)
            oof_probs[va_mask] = predict_probs(fold_clf, tok, va_texts)

        del ddp_fold, fold_clf
        gc.collect()
        torch.cuda.empty_cache()
        if world_size > 1:
            dist.barrier()

    if rank == 0:
        shutil.rmtree(stage1_dir, ignore_errors=True)
        np.save(out_dir / f"oof_{args.run_name}.npy", oof_probs)
        k18 = evaluate_oof_full(y_train, oof_probs)
        k2_m, k2_s = evaluate_oof_simulated_test(
            y_train, folds_df["prompt_id"].to_numpy(), oof_probs,
            k=cfg["validation"]["sim_test_k"], n_seeds=cfg["validation"]["sim_test_seeds"],
        )
        audit = generate_error_audit(y_train, oof_probs, labels, get_label_to_lab(cfg))
        print(f"[{args.run_name}] FINAL OOF k=18: {k18:.4f} | OOF k=2: {k2_m:.4f} +/- {k2_s:.4f}", flush=True)
        print(f"[{args.run_name}] within_fam={audit['within_family_error_rate']:.1%} | worst3={[(k, round(v,3)) for k,v in audit['worst_3']]}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
