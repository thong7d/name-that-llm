"""Phase 6 Colab L4 (bf16): Two-Stage ModernBERT-Large Within-Family Specialists (Google Flash & GPT-5.6)."""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.config import load_config
from src.eval.metrics import evaluate_oof_full
from src.models.within_family_specialist import SPECIALIST_FAMILIES


def train_one_family_specialist(
    family_name: str,
    family_labels: list[str],
    folds_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    out_root: Path,
    base_model_id: str = "answerdotai/ModernBERT-large",
    stage1_max_per_class: int = 6000,
    stage1_epochs: int = 2,
    stage2_epochs: int = 5,
    batch_size: int = 24,
    grad_accum: int = 2,
    max_length: int = 512,
    stage1_lr: float = 3e-5,
    stage2_lr: float = 2e-5,
) -> dict:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    f2i = {l: i for i, l in enumerate(family_labels)}
    fam_dir = out_root / family_name
    fam_dir.mkdir(parents=True, exist_ok=True)

    sub_pool = pool_df[pool_df["model"].isin(family_labels)].copy()
    sub_pool = (
        sub_pool.sort_values("sample_weight", ascending=False)
        .groupby("model", group_keys=False)
        .head(stage1_max_per_class)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    sub_train_mask = folds_df["model"].isin(family_labels).to_numpy()
    sub_train = folds_df.loc[sub_train_mask].reset_index(drop=True)
    y_pool = sub_pool["model"].map(f2i).to_numpy()
    w_pool = sub_pool["sample_weight"].clip(0.2, 3.0).to_numpy(dtype=np.float32)
    y_sub = sub_train["model"].map(f2i).to_numpy()

    print(
        f"[Spec:{family_name}] classes={family_labels} | pool={len(sub_pool)} | official_train={len(sub_train)}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(base_model_id)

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
        enc = tok([b["text"] for b in batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        if "y" in batch[0]:
            enc["labels"] = torch.tensor([b["y"] for b in batch], dtype=torch.long)
        if "w" in batch[0]:
            enc["weights"] = torch.tensor([b["w"] for b in batch], dtype=torch.float32)
        return enc

    @torch.no_grad()
    def predict_probs(model, texts: list[str], dev: torch.device) -> np.ndarray:
        model.eval()
        order = np.argsort([len(t) for t in texts])
        sorted_t = [texts[i] for i in order]
        loader = DataLoader(TextDS(sorted_t), batch_size=batch_size * 2, shuffle=False, collate_fn=collate)
        chunks = []
        for b in loader:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev)).logits
            chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        sp = np.concatenate(chunks, axis=0)
        out = np.empty_like(sp)
        out[order] = sp
        return out

    def fit_stage(model, texts, y, w, epochs, lr, dev, val_texts=None, val_y=None, save_dir: Path | None = None, tag="s1"):
        loader = DataLoader(TextDS(texts, y, w), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(loader) / grad_accum) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.08 * total_steps)), total_steps)
        best_ba = -1.0
        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            t0 = time.time()
            for step, b in enumerate(loader, start=1):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev)).logits
                    per_s = F.cross_entropy(logits.float(), b["labels"].to(dev), reduction="none", label_smoothing=0.05)
                    loss = (per_s * b["weights"].to(dev)).mean() / grad_accum
                loss.backward()
                loss_sum += float(loss.item() * grad_accum)
                if step % grad_accum == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
            msg = f"[{tag}] ep={ep}/{epochs} loss={loss_sum/len(loader):.4f} ({time.time()-t0:.1f}s)"
            if val_texts is not None and val_y is not None:
                vp = predict_probs(model, val_texts, dev)
                ba = evaluate_oof_full(val_y, vp)
                msg += f" val_BA={ba:.4f}"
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
            print(msg, flush=True)
        return best_ba

    dev = torch.device("cuda")
    s1_dir = fam_dir / "stage1_pool"
    if not (s1_dir / "config.json").exists():
        m1 = AutoModelForSequenceClassification.from_pretrained(
            base_model_id, num_labels=len(family_labels), torch_dtype=torch.bfloat16
        ).to(dev)
        fit_stage(m1, sub_pool["text"].astype(str).tolist(), y_pool, w_pool, stage1_epochs, stage1_lr, dev, save_dir=s1_dir, tag=f"{family_name}-s1")
        zs = predict_probs(m1, sub_train["text"].astype(str).tolist(), dev)
        print(f"[Spec:{family_name}] Stage1 Zero-Shot 3-class BA={evaluate_oof_full(y_sub, zs):.4f}", flush=True)
        del m1
        gc.collect()
        torch.cuda.empty_cache()

    # Predict 3-class probabilities on ALL 2,699 official train rows OOF (using fold matching folds_df["fold"])
    oof_full = np.zeros((len(folds_df), len(family_labels)), dtype=np.float64)
    all_texts = folds_df["text"].astype(str).tolist()

    for fold in sorted(folds_df["fold"].unique()):
        fdir = fam_dir / f"fold_{fold}"
        val_mask_all = (folds_df["fold"] == fold).to_numpy()
        tr_sub_mask = (sub_train["fold"] != fold).to_numpy()
        va_sub_mask = (sub_train["fold"] == fold).to_numpy()

        if not (fdir / "config.json").exists():
            mf = AutoModelForSequenceClassification.from_pretrained(s1_dir, torch_dtype=torch.bfloat16).to(dev)
            fit_stage(
                mf,
                sub_train.loc[tr_sub_mask, "text"].astype(str).tolist(),
                y_sub[tr_sub_mask],
                np.ones(tr_sub_mask.sum(), dtype=np.float32),
                stage2_epochs,
                stage2_lr,
                dev,
                val_texts=sub_train.loc[va_sub_mask, "text"].astype(str).tolist(),
                val_y=y_sub[va_sub_mask],
                save_dir=fdir,
                tag=f"{family_name}-f{fold}",
            )
            del mf
            gc.collect()
            torch.cuda.empty_cache()

        best_m = AutoModelForSequenceClassification.from_pretrained(fdir, torch_dtype=torch.bfloat16).to(dev)
        val_texts_all = [all_texts[i] for i in np.where(val_mask_all)[0]]
        oof_full[val_mask_all] = predict_probs(best_m, val_texts_all, dev)
        del best_m
        gc.collect()
        torch.cuda.empty_cache()

    sub_ba = evaluate_oof_full(y_sub, oof_full[sub_train_mask])
    np.save(fam_dir / f"oof_spec_{family_name}.npy", oof_full)
    print(f"[Spec:{family_name}] Final 5-fold 3-class OOF BA={sub_ba:.4f} -> saved {fam_dir}", flush=True)
    return {"family": family_name, "oof_3class_ba": sub_ba}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds-path", type=Path, required=True)
    ap.add_argument("--pool-path", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--base-model-id", default="answerdotai/ModernBERT-large")
    ap.add_argument("--stage1-max-per-class", type=int, default=6000)
    args = ap.parse_args()

    _ = load_config()
    folds_df = pd.read_parquet(args.folds_path)
    pool_df = pd.read_parquet(args.pool_path)

    for fam_name, fam_labels in SPECIALIST_FAMILIES.items():
        train_one_family_specialist(
            family_name=fam_name,
            family_labels=fam_labels,
            folds_df=folds_df,
            pool_df=pool_df,
            out_root=args.out_root,
            base_model_id=args.base_model_id,
            stage1_max_per_class=args.stage1_max_per_class,
        )


if __name__ == "__main__":
    main()
