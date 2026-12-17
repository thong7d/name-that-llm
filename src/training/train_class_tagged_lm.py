"""Phase 7.3B: Class-Tagged Causal LM (Qwen3-4B-Base) for Fine-Grained Sibling Disambiguation.

Trains a LoRA Causal LM on `"Model: <label>\\n<text>"` (cross-entropy only on `<text>` tokens)
for a targeted sibling group (e.g., GPT-5.5 / Luna / Sol / Terra, or Gemini-3.6/3.7/3.8-Flash),
then scores OOF passages under each candidate tag to produce within-group probabilities.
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
from scipy.special import softmax

from src.config import PROJECT_ROOT, load_config
from src.eval.metrics import evaluate_oof_full


def format_class_tagged_prompt(label: str) -> str:
    return f"Model: {label}\n"


def score_class_tagged_candidates(
    model,
    tokenizer,
    texts: list[str],
    candidate_labels: list[str],
    max_length: int = 320,
    batch_size: int = 8,
    device=None,
) -> np.ndarray:
    """Compute per-candidate mean token log-probability and normalized probabilities [N, K]."""
    import torch
    import torch.nn.functional as F

    if device is None:
        device = next(model.parameters()).device
    model.eval()
    n = len(texts)
    k = len(candidate_labels)
    raw_scores = np.zeros((n, k), dtype=np.float64)

    for c_idx, lbl in enumerate(candidate_labels):
        prefix = format_class_tagged_prompt(lbl)
        prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        n_pre = len(prefix_ids)

        seqs = []
        for t in texts:
            text_ids = tokenizer(str(t), add_special_tokens=False, truncation=True, max_length=max_length - n_pre - 1)["input_ids"]
            ids = ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []) + prefix_ids + text_ids
            seqs.append((ids, n_pre + (1 if tokenizer.bos_token_id is not None else 0)))

        order = np.argsort([len(s[0]) for s in seqs])
        for start in range(0, n, batch_size):
            b_idx = order[start : start + batch_size]
            max_l = max(len(seqs[i][0]) for i in b_idx)
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            input_ids = torch.full((len(b_idx), max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(b_idx), max_l), dtype=torch.long, device=device)
            for row_j, orig_i in enumerate(b_idx):
                ids, _ = seqs[orig_i]
                input_ids[row_j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[row_j, : len(ids)] = 1

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits.float()
                log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
                target_ids = input_ids[:, 1:]
                tok_lp = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

            for row_j, orig_i in enumerate(b_idx):
                ids, start_pos = seqs[orig_i]
                end_pos = len(ids) - 1
                if end_pos >= start_pos:
                    raw_scores[orig_i, c_idx] = float(tok_lp[row_j, start_pos - 1 : end_pos].mean().item())

    return softmax(raw_scores, axis=1), raw_scores


def train_class_tagged_lm(
    model_id: str,
    run_name: str,
    folds_path: Path | str,
    out_dir: Path | str,
    target_labels: list[str],
    pool_path: Path | str | None = None,
    pool_per_class: int = 0,
    max_length: int = 384,
    batch_size: int = 4,
    grad_accum: int = 4,
    stage1_epochs: int = 1,
    epochs: int = 3,
    stage1_lr: float = 1e-4,
    lr: float = 1.5e-4,
    lora_r: int = 16,
    seed: int = 42,
    on_checkpoint=None,
) -> dict:
    """Two-Stage (optional Open Pool warm-start -> 5-fold Train) Class-Tagged Causal LM."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(folds_path)
    sub_df = folds_df[folds_df["model"].isin(target_labels)].reset_index(drop=True)
    l2i = {l: i for i, l in enumerate(target_labels)}
    y_sub = sub_df["model"].map(l2i).to_numpy(dtype=np.int64)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    class TaggedDS(Dataset):
        def __init__(self, texts: list[str], lbls: list[str]):
            self.items = []
            for t, l in zip(texts, lbls):
                pre = tok(format_class_tagged_prompt(l), add_special_tokens=False)["input_ids"]
                txt = tok(str(t), add_special_tokens=False, truncation=True, max_length=max_length - len(pre) - 1)["input_ids"]
                bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
                ids = bos + pre + txt
                labels = [-100] * (len(bos) + len(pre)) + txt
                self.items.append((ids, labels))

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        labels_t = torch.full((len(batch), max_l), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), max_l), dtype=torch.long)
        for i, (ids, lbls) in enumerate(batch):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            labels_t[i, : len(lbls)] = torch.tensor(lbls, dtype=torch.long)
            attn[i, : len(ids)] = 1
        return {"input_ids": input_ids, "labels": labels_t, "attention_mask": attn}

    def _train_epochs(model, loader, n_epochs: int, learning_rate: float) -> None:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(loader) / grad_accum) * n_epochs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.06 * total_steps)), total_steps)
        for _ in range(n_epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            for step, batch in enumerate(loader, start=1):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        labels=batch["labels"].to(device),
                    )
                    loss = out.loss / grad_accum
                loss.backward()
                if step % grad_accum == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

    # Optional Stage 1: Open Pool Warm-Start on target sibling classes
    stage1_dir = out_dir / "stage1_pool"
    use_stage1 = False
    if pool_path is not None and pool_per_class > 0 and Path(pool_path).exists():
        if (stage1_dir / "adapter_model.safetensors").exists():
            print(f"[{run_name}] Reusing existing Stage 1 pool adapter at {stage1_dir}", flush=True)
            use_stage1 = True
        else:
            pool_df = pd.read_parquet(pool_path)
            pool_sub = pool_df[pool_df["model"].isin(target_labels)]
            if len(pool_sub) > 0:
                sampled = pd.concat(
                    [g.sample(n=min(len(g), pool_per_class), random_state=seed) for _, g in pool_sub.groupby("model")],
                    axis=0,
                    ignore_index=True,
                )
                t0 = time.time()
                print(f"[{run_name}] Stage 1 Open Pool warm-start: {len(sampled)} rows ({sampled['model'].value_counts().to_dict()})", flush=True)
                base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)
                lora_cfg = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=lora_r,
                    lora_alpha=lora_r * 2,
                    lora_dropout=0.05,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                )
                model = get_peft_model(base, lora_cfg).to(device)
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
                model.gradient_checkpointing_enable()
                ds_pool = TaggedDS(sampled["text"].tolist(), sampled["model"].tolist())
                loader_pool = DataLoader(ds_pool, batch_size=batch_size, shuffle=True, collate_fn=collate)
                _train_epochs(model, loader_pool, stage1_epochs, stage1_lr)
                stage1_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(stage1_dir)
                tok.save_pretrained(stage1_dir)
                print(f"[{run_name}] Stage 1 complete in {time.time() - t0:.1f}s", flush=True)
                del model, base
                gc.collect()
                torch.cuda.empty_cache()
                if on_checkpoint is not None:
                    on_checkpoint()
                use_stage1 = True

    oof_probs = np.zeros((len(sub_df), len(target_labels)), dtype=np.float64)
    oof_raw = np.zeros((len(sub_df), len(target_labels)), dtype=np.float64)

    for fold in range(sub_df["fold"].nunique()):
        tr_mask = (sub_df["fold"] != fold).to_numpy()
        va_mask = (sub_df["fold"] == fold).to_numpy()
        fold_dir = out_dir / f"fold_{fold}"
        va_oof_p = fold_dir / "oof_val_probs.npy"
        va_oof_r = fold_dir / "oof_val_raw.npy"

        if (fold_dir / "adapter_model.safetensors").exists() and va_oof_p.exists() and va_oof_r.exists():
            oof_probs[va_mask] = np.load(va_oof_p)
            oof_raw[va_mask] = np.load(va_oof_r)
            print(f"[{run_name}-f{fold}] Resumed cached val_BA={evaluate_oof_full(y_sub[va_mask], oof_probs[va_mask]):.4f}", flush=True)
            continue

        t0 = time.time()
        base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)
        if use_stage1:
            model = PeftModel.from_pretrained(base, stage1_dir, is_trainable=True).to(device)
        else:
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=lora_r * 2,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model = get_peft_model(base, lora_cfg).to(device)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

        ds = TaggedDS(sub_df.loc[tr_mask, "text"].tolist(), sub_df.loc[tr_mask, "model"].tolist())
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
        _train_epochs(model, loader, epochs, lr)

        va_texts = sub_df.loc[va_mask, "text"].tolist()
        p_va, r_va = score_class_tagged_candidates(model, tok, va_texts, target_labels, max_length=max_length, device=device)
        oof_probs[va_mask] = p_va
        oof_raw[va_mask] = r_va
        ba_raw = evaluate_oof_full(y_sub[va_mask], softmax(r_va * 10.0, axis=1))
        print(f"[{run_name}-f{fold}] val_BA(t=1)={evaluate_oof_full(y_sub[va_mask], p_va):.4f} | val_BA(t=10)={ba_raw:.4f} | {time.time() - t0:.1f}s", flush=True)
        fold_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(fold_dir)
        tok.save_pretrained(fold_dir)
        np.save(va_oof_p, p_va)
        np.save(va_oof_r, r_va)
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
        if on_checkpoint is not None:
            on_checkpoint()

    ba = evaluate_oof_full(y_sub, oof_probs)
    ba_t10 = evaluate_oof_full(y_sub, softmax(oof_raw * 10.0, axis=1))
    np.save(out_dir / f"oof_{run_name}.npy", oof_probs)
    np.save(out_dir / f"oof_{run_name}_raw.npy", oof_raw)
    meta = {
        "model_id": model_id,
        "labels": target_labels,
        "oof_ba": round(ba, 5),
        "oof_ba_t10": round(ba_t10, 5),
        "n_rows": int(len(sub_df)),
        "pool_per_class": int(pool_per_class),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{run_name}] FINAL {len(target_labels)}-class OOF BA(t=1)={ba:.4f} | BA(t=10)={ba_t10:.4f}", flush=True)
    if on_checkpoint is not None:
        on_checkpoint()
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--run-name", default="class_lm_gpt4")
    parser.add_argument("--folds-path", required=True)
    parser.add_argument("--pool-path", default=None)
    parser.add_argument("--pool-per-class", type=int, default=0)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-labels", nargs="+", default=["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"])
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--stage1-epochs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    train_class_tagged_lm(
        model_id=args.model_id,
        run_name=args.run_name,
        folds_path=args.folds_path,
        out_dir=args.out_dir,
        target_labels=args.target_labels,
        pool_path=args.pool_path,
        pool_per_class=args.pool_per_class,
        max_length=args.max_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        stage1_epochs=args.stage1_epochs,
        epochs=args.epochs,
        lr=args.lr,
        lora_r=args.lora_r,
    )


if __name__ == "__main__":
    main()
