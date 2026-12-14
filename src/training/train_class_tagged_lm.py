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


def main() -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--run-name", default="class_lm_gpt4")
    parser.add_argument("--folds-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-labels", nargs="+", default=["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"])
    parser.add_argument("--max-length", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(args.folds_path)
    sub_df = folds_df[folds_df["model"].isin(args.target_labels)].reset_index(drop=True)
    l2i = {l: i for i, l in enumerate(args.target_labels)}
    y_sub = sub_df["model"].map(l2i).to_numpy(dtype=np.int64)

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    class TaggedDS(Dataset):
        def __init__(self, texts: list[str], lbls: list[str]):
            self.items = []
            for t, l in zip(texts, lbls):
                pre = tok(format_class_tagged_prompt(l), add_special_tokens=False)["input_ids"]
                txt = tok(str(t), add_special_tokens=False, truncation=True, max_length=args.max_length - len(pre) - 1)["input_ids"]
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

    oof_probs = np.zeros((len(sub_df), len(args.target_labels)), dtype=np.float64)
    oof_raw = np.zeros((len(sub_df), len(args.target_labels)), dtype=np.float64)

    for fold in range(sub_df["fold"].nunique()):
        tr_mask = (sub_df["fold"] != fold).to_numpy()
        va_mask = (sub_df["fold"] == fold).to_numpy()
        fold_dir = out_dir / f"fold_{fold}"

        base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lora_cfg).to(device)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

        ds = TaggedDS(sub_df.loc[tr_mask, "text"].tolist(), sub_df.loc[tr_mask, "model"].tolist())
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(loader) / args.grad_accum) * args.epochs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.06 * total_steps)), total_steps)

        for ep in range(1, args.epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            for step, batch in enumerate(loader, start=1):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        labels=batch["labels"].to(device),
                    )
                    loss = out.loss / args.grad_accum
                loss.backward()
                if step % args.grad_accum == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

        va_texts = sub_df.loc[va_mask, "text"].tolist()
        p_va, r_va = score_class_tagged_candidates(model, tok, va_texts, args.target_labels, max_length=args.max_length, device=device)
        oof_probs[va_mask] = p_va
        oof_raw[va_mask] = r_va
        print(f"[{args.run_name}-f{fold}] val_BA={evaluate_oof_full(y_sub[va_mask], p_va):.4f}", flush=True)
        fold_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(fold_dir)
        tok.save_pretrained(fold_dir)
        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    ba = evaluate_oof_full(y_sub, oof_probs)
    np.save(out_dir / f"oof_{args.run_name}.npy", oof_probs)
    np.save(out_dir / f"oof_{args.run_name}_raw.npy", oof_raw)
    (out_dir / "meta.json").write_text(json.dumps({"labels": args.target_labels, "oof_ba": round(ba, 5)}, indent=2))
    print(f"[{args.run_name}] FINAL {len(args.target_labels)}-class OOF BA={ba:.4f}", flush=True)


if __name__ == "__main__":
    main()
