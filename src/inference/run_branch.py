"""Isolated subprocess worker for single-branch offline test inference (GPU Memory Isolation)."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def predict_encoder_5fold(model_root: Path, texts: list[str], is_modern: bool, batch_size: int = 32, max_length: int = 384) -> np.ndarray:
    import gc
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    class DS(Dataset):
        def __init__(self, items: list[str]):
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, i: int) -> str:
            return self.items[i]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]
    fold_dirs = sorted([d for d in model_root.iterdir() if d.is_dir() and d.name.startswith("fold_")])
    assert len(fold_dirs) == 5, f"Expected 5 folds in {model_root}, found {fold_dirs}"

    tok = AutoTokenizer.from_pretrained(fold_dirs[0])
    loader = DataLoader(
        DS(sorted_texts),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: tok(b, padding=True, truncation=True, max_length=max_length, return_tensors="pt"),
    )

    avg_sorted = None
    for fdir in fold_dirs:
        model = AutoModelForSequenceClassification.from_pretrained(
            fdir,
            attn_implementation="sdpa" if is_modern else None,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        ).to(device)
        model.eval()
        chunks = []
        with torch.no_grad():
            for enc in loader:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device)).logits
                chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        fp = np.concatenate(chunks, axis=0)
        avg_sorted = fp / 5.0 if avg_sorted is None else (avg_sorted + fp / 5.0)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    restored = np.empty_like(avg_sorted)
    restored[order] = avg_sorted
    return restored


def predict_llm_lora_5fold(base_model_path: Path, adapter_root: Path, texts: list[str], batch_size: int = 16, max_length: int = 384) -> np.ndarray:
    import gc
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from src.models.llm_multilayer_lora import load_multilayer_lora_for_inference

    class DS(Dataset):
        def __init__(self, items: list[str]):
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, i: int) -> str:
            return self.items[i]

    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]
    fold_dirs = sorted([d for d in adapter_root.iterdir() if d.is_dir() and d.name.startswith("fold_")])
    assert len(fold_dirs) == 5, f"Expected 5 folds in {adapter_root}, found {fold_dirs}"

    avg_sorted = None
    for fdir in fold_dirs:
        tok, model = load_multilayer_lora_for_inference(
            base_model_path=str(base_model_path),
            adapter_dir=fdir,
            num_labels=18,
            load_in_4bit=False,
            device_map="balanced",
        )
        loader = DataLoader(
            DS(sorted_texts),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda b: tok(b, padding=True, truncation=True, max_length=max_length, return_tensors="pt"),
        )
        in_dev = next(model.backbone.parameters()).device
        chunks = []
        with torch.no_grad():
            for enc in loader:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(enc["input_ids"].to(in_dev), enc["attention_mask"].to(in_dev))
                chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        fp = np.concatenate(chunks, axis=0)
        avg_sorted = fp / 5.0 if avg_sorted is None else (avg_sorted + fp / 5.0)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    restored = np.empty_like(avg_sorted)
    restored[order] = avg_sorted
    return restored


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=["deberta", "modernbert", "qwen3_8b_lora", "olmo2_7b_lora"], required=True)
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--base-model-path", default="")
    parser.add_argument("--out-npy", required=True)
    args = parser.parse_args()

    test_df = pd.read_csv(args.test_path)
    texts = test_df["text"].astype(str).tolist()
    if args.branch in ("deberta", "modernbert"):
        probs = predict_encoder_5fold(Path(args.model_root), texts, is_modern=(args.branch == "modernbert"))
    else:
        probs = predict_llm_lora_5fold(Path(args.base_model_path), Path(args.model_root), texts)

    Path(args.out_npy).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_npy, probs)
    print(f"[run_branch:{args.branch}] Saved {probs.shape} -> {args.out_npy}", flush=True)


if __name__ == "__main__":
    main()
