"""Modal L40S 48GB (bf16) Two-Stage Multi-Layer LoRA Trainer with Stage/Fold Checkpointing."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import time
import modal

app = modal.App("ntl-phase3-multilayer-lora")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.49.0,<5.0.0",
        "peft>=0.14.0",
        "accelerate>=1.2.0",
        "bitsandbytes>=0.45.0",
        "datasets>=3.0.0",
        "sentencepiece>=0.2.0",
        "pandas>=2.2.0",
        "pyarrow>=15.0.0",
        "scikit-learn>=1.5.0",
        "scipy>=1.13.0",
        "pyyaml>=6.0",
        "numpy>=1.26.0,<2.3.0",
    )
    .add_local_dir("src", remote_path="/app/src")
    .add_local_dir("configs", remote_path="/app/configs")
)

data_vol = modal.Volume.from_name("ntl-data", create_if_missing=True)
out_vol = modal.Volume.from_name("ntl-artifacts", create_if_missing=True)


@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 60 * 3,  # 3 hours max guard
    volumes={"/data": data_vol, "/artifacts": out_vol},
)
def train_two_stage_llm(
    model_id: str,
    run_name: str,
    stage1_max_rows: int = 18_000,
    stage1_epochs: int = 1,
    stage2_epochs: int = 4,
    batch_size: int = 24,
    grad_accum: int = 2,
    max_length: int = 288,
    stage1_lr: float = 1.5e-4,
    stage2_lr: float = 1e-4,
) -> dict:
    import gc
    import os
    import sys

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader, Dataset
    from transformers import get_cosine_schedule_with_warmup

    sys.path.insert(0, "/app")
    from src.config import get_label_to_lab, load_config
    from src.eval.metrics import evaluate_oof_full, evaluate_oof_simulated_test, generate_error_audit
    from src.models.llm_multilayer_lora import create_multilayer_lora_model, save_multilayer_lora

    cfg = load_config("/app/configs/competition.yaml")
    labels = cfg["labels"]
    label_to_idx = {l: i for i, l in enumerate(labels)}

    folds_df = pd.read_parquet("/data/folds_5_sgkf.parquet")
    pool_df = pd.read_parquet("/data/clean_open_pool.parquet")

    if stage1_max_rows and len(pool_df) > stage1_max_rows:
        per_class = stage1_max_rows // len(labels)
        pool_df = (
            pool_df.sort_values("sample_weight", ascending=False)
            .groupby("model", group_keys=False)
            .head(per_class)
            .sample(frac=1.0, random_state=42)
            .reset_index(drop=True)
        )
    print(f"[{run_name}] Model={model_id} | Stage 1 rows={len(pool_df)} | Train rows={len(folds_df)}", flush=True)

    y_pool = pool_df["model"].map(label_to_idx).to_numpy()
    w_pool = pool_df["sample_weight"].clip(0.2, 3.0).to_numpy(dtype=np.float32)
    y_train = folds_df["model"].map(label_to_idx).to_numpy()

    out_root = Path("/artifacts") / run_name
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
    def predict_probs(clf, tok, texts: list[str], dev: torch.device) -> np.ndarray:
        clf.eval()
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        loader = DataLoader(TextDS(sorted_texts), batch_size=batch_size * 2, shuffle=False, collate_fn=make_collate(tok))
        chunks = []
        for batch in loader:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = clf(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))
            chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        sorted_probs = np.concatenate(chunks, axis=0)
        restored = np.empty_like(sorted_probs)
        restored[order] = sorted_probs
        return restored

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
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.06 * total_steps)), num_training_steps=total_steps)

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

                if step % 250 == 0 or step == len(loader):
                    print(f"[{name}] ep={ep}/{epochs} step={step}/{len(loader)} loss={loss_sum/step:.4f} ({time.time()-t0:.1f}s)", flush=True)

            if val_texts is not None and val_y is not None:
                vp = predict_probs(clf, tok, val_texts, dev)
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

    # Stage 1: Clean Open Pool Pre-training (resumable)
    if not (stage1_dir / "readout_head.pt").exists():
        tok, clf = create_multilayer_lora_model(model_id, num_labels=len(labels), load_in_4bit=False, torch_dtype=torch.bfloat16)
        clf.to(device)
        print(f"[{run_name}] Layer indices: {clf.layer_indices}", flush=True)
        run_stage(
            clf, tok, pool_df["text"].astype(str).tolist(), y_pool, w_pool,
            epochs=stage1_epochs, lr=stage1_lr, dev=device, save_dir=stage1_dir, name=f"{run_name}-s1",
        )
        s1_probs = predict_probs(clf, tok, folds_df["text"].astype(str).tolist(), device)
        s1_k18 = evaluate_oof_full(y_train, s1_probs)
        print(f"[{run_name}] Stage 1 Zero-Shot train.csv k=18 BA: {s1_k18:.4f}", flush=True)
        out_vol.commit()
        del clf
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[{run_name}] Resuming from existing Stage 1 checkpoint at {stage1_dir}", flush=True)

    # Stage 2: 5-Fold Fine-Tuning (resumable per fold)
    oof_probs = np.zeros((len(folds_df), len(labels)), dtype=np.float64)
    for fold in range(folds_df["fold"].nunique()):
        tr_mask = (folds_df["fold"] != fold).to_numpy()
        va_mask = (folds_df["fold"] == fold).to_numpy()
        fold_dir = out_root / f"fold_{fold}"
        val_oof_file = fold_dir / "val_probs.npy"

        if (fold_dir / "readout_head.pt").exists() and val_oof_file.exists():
            print(f"[{run_name}] Fold {fold} already complete, loading val_probs.npy", flush=True)
            oof_probs[va_mask] = np.load(val_oof_file)
            continue

        tok, fold_clf = create_multilayer_lora_model(model_id, num_labels=len(labels), load_in_4bit=False, torch_dtype=torch.bfloat16)
        s1_adapter = load_file(str(stage1_dir / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(fold_clf.backbone, s1_adapter)
        s1_head = torch.load(stage1_dir / "readout_head.pt", map_location="cpu", weights_only=True)
        fold_clf.layer_norms.load_state_dict(s1_head["layer_norms"])
        fold_clf.head.load_state_dict(s1_head["head"])
        fold_clf.to(device)

        tr_texts = folds_df.loc[tr_mask, "text"].astype(str).tolist()
        va_texts = folds_df.loc[va_mask, "text"].astype(str).tolist()
        w_tr = np.ones(tr_mask.sum(), dtype=np.float32)

        run_stage(
            fold_clf, tok, tr_texts, y_train[tr_mask], w_tr,
            epochs=stage2_epochs, lr=stage2_lr, dev=device,
            val_texts=va_texts, val_y=y_train[va_mask], save_dir=fold_dir, name=f"{run_name}-f{fold}",
        )

        best_adapter = load_file(str(fold_dir / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(fold_clf.backbone, best_adapter)
        best_head = torch.load(fold_dir / "readout_head.pt", map_location="cpu", weights_only=True)
        fold_clf.layer_norms.load_state_dict(best_head["layer_norms"])
        fold_clf.head.load_state_dict(best_head["head"])
        fold_clf.to(device)
        val_p = predict_probs(fold_clf, tok, va_texts, device)
        oof_probs[va_mask] = val_p
        np.save(val_oof_file, val_p)
        out_vol.commit()

        del fold_clf
        gc.collect()
        torch.cuda.empty_cache()

    shutil.rmtree(stage1_dir, ignore_errors=True)
    np.save(out_root / f"oof_{run_name}.npy", oof_probs)
    out_vol.commit()

    k18 = evaluate_oof_full(y_train, oof_probs)
    k2_m, k2_s = evaluate_oof_simulated_test(y_train, folds_df["prompt_id"].to_numpy(), oof_probs, k=2, n_seeds=100)
    audit = generate_error_audit(y_train, oof_probs, labels, get_label_to_lab(cfg))
    print(f"[{run_name}] FINAL OOF k=18: {k18:.4f} | OOF k=2: {k2_m:.4f} +/- {k2_s:.4f}", flush=True)
    print(f"[{run_name}] within_fam={audit['within_family_error_rate']:.1%} | worst3={[(k, round(v,3)) for k,v in audit['worst_3']]}", flush=True)
    return {"run_name": run_name, "k18": k18, "k2_mean": k2_m, "k2_std": k2_s}


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3-8B-Base",
    run_name: str = "qwen3_8b_lora",
    stage1_max_rows: int = 18_000,
    stage2_epochs: int = 4,
):
    res = train_two_stage_llm.remote(
        model_id=model_id,
        run_name=run_name,
        stage1_max_rows=stage1_max_rows,
        stage2_epochs=stage2_epochs,
    )
    print("Modal run result:", res)
