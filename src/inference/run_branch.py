"""Isolated subprocess worker for single-branch offline test inference (GPU Memory Isolation)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import load_config
from src.inference.label_alignment import align_probs_to_labels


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


def predict_llm_lora_5fold(
    base_model_path: Path,
    adapter_root: Path,
    texts: list[str],
    batch_size: int = 16,
    max_length: int = 384,
    load_in_4bit: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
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
    fold_dirs = sorted(
        [
            d for d in adapter_root.iterdir()
            if d.is_dir()
            and d.name.startswith("fold_")
            and (d / "adapter_model.safetensors").exists()
            and (d / "readout_head.pt").exists()
        ]
    )
    assert len(fold_dirs) >= 1, f"Expected >= 1 valid fold in {adapter_root}, found {fold_dirs}"
    print(f"[run_branch] Loading {len(fold_dirs)} fold(s) from {adapter_root} (4bit={load_in_4bit}, bs={batch_size}, len={max_length})", flush=True)

    avg_sorted = None
    avg_wpca_sum = None
    wpca_count = 0
    for fdir in fold_dirs:
        use_4bit = load_in_4bit
        if use_4bit:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                print("[run_branch] bitsandbytes not installed; falling back to fp16 balanced", flush=True)
                use_4bit = False
        tok, model = load_multilayer_lora_for_inference(
            base_model_path=str(base_model_path),
            adapter_dir=fdir,
            num_labels=18,
            load_in_4bit=use_4bit,
            device_map="balanced",
        )
        wpca_file = fdir / "wpca_head.npz"
        wpca_head = None
        if wpca_file.exists():
            try:
                from src.models.wpca_gaussian import WPCAGaussianHead
                wpca_head = WPCAGaussianHead.from_state_dict(dict(np.load(wpca_file, allow_pickle=False)))
            except Exception as exc:
                print(f"[run_branch] Skipping unreadable {wpca_file}: {exc}", flush=True)
                wpca_head = None

        loader = DataLoader(
            DS(sorted_texts),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda b: tok(b, padding=True, truncation=True, max_length=max_length, return_tensors="pt"),
        )
        in_dev = next(model.backbone.parameters()).device
        chunks = []
        feat_chunks = []
        with torch.no_grad():
            for enc in loader:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = model.extract_features(enc["input_ids"].to(in_dev), enc["attention_mask"].to(in_dev))
                    logits = model.head(feats)
                chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
                if wpca_head is not None:
                    feat_chunks.append(feats.float().cpu().numpy())
        fp = np.concatenate(chunks, axis=0)
        avg_sorted = fp / len(fold_dirs) if avg_sorted is None else (avg_sorted + fp / len(fold_dirs))
        if wpca_head is not None:
            wp = wpca_head.predict_proba(np.concatenate(feat_chunks, axis=0))
            avg_wpca_sum = wp if avg_wpca_sum is None else (avg_wpca_sum + wp)
            wpca_count += 1
        del model
        gc.collect()
        torch.cuda.empty_cache()

    restored = np.empty_like(avg_sorted)
    restored[order] = avg_sorted
    if avg_wpca_sum is not None and wpca_count > 0:
        restored_wpca = np.empty_like(avg_wpca_sum)
        restored_wpca[order] = avg_wpca_sum / wpca_count
        return restored, restored_wpca
    return restored, None


def predict_seqcls_single(
    model_dir: Path,
    texts: list[str],
    target_labels: list[str] | None = None,
    max_length: int = 512,
    batch_size: int = 32,
) -> np.ndarray:
    """Predict 18-class probabilities from a single AutoModelForSequenceClassification directory."""
    import gc
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    class DS(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, torch_dtype=torch.float16, trust_remote_code=True
    ).cuda().eval()
    id2label = getattr(model.config, "id2label", None)
    loader = DataLoader(
        DS(sorted_texts),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: tok(b, padding=True, truncation=True, max_length=max_length, return_tensors="pt"),
    )
    chunks = []
    with torch.no_grad():
        for enc in loader:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(
                    input_ids=enc["input_ids"].cuda(),
                    attention_mask=enc["attention_mask"].cuda(),
                ).logits
            chunks.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
    sorted_probs = np.concatenate(chunks, axis=0)
    restored = np.empty_like(sorted_probs)
    restored[order] = sorted_probs
    if target_labels is not None and isinstance(id2label, dict) and len(id2label) == len(target_labels):
        src_labels = [id2label[i] if i in id2label else id2label[str(i)] for i in range(len(target_labels))]
        if set(src_labels) == set(target_labels):
            restored = align_probs_to_labels(restored, src_labels, target_labels)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return restored


def predict_nlm_enc_single(
    bundle_dir: Path,
    texts: list[str],
    target_labels: list[str],
    max_length: int = 384,
    batch_size: int = 32,
) -> np.ndarray:
    """Predict 18-class probabilities from nlm-enc-v5 (ModernBertModel + mean_last + head.safetensors) aligned to target_labels."""
    import gc
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer

    meta_path = bundle_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing required {meta_path} for nlm_enc label alignment")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    src_labels = meta.get("labels")
    if not isinstance(src_labels, list):
        raise ValueError(f"Missing 'labels' list in {meta_path}")

    class DS(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]
    enc_dir = bundle_dir / "encoder"
    tok = AutoTokenizer.from_pretrained(enc_dir, trust_remote_code=True)
    enc_model = AutoModel.from_pretrained(enc_dir, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()
    head_sd = load_file(str(bundle_dir / "head.safetensors"), device="cuda")
    w_head = head_sd["weight"].float()
    b_head = head_sd["bias"].float()

    loader = DataLoader(
        DS(sorted_texts),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: tok(b, padding=True, truncation=True, max_length=max_length, return_tensors="pt"),
    )
    chunks = []
    with torch.no_grad():
        for enc in loader:
            ids = enc["input_ids"].cuda()
            mask = enc["attention_mask"].cuda()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                h = enc_model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            m = mask.unsqueeze(-1).float()
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            logits = pooled @ w_head.T + b_head
            chunks.append(F.softmax(logits, dim=-1).cpu().numpy())
    sorted_probs = np.concatenate(chunks, axis=0)
    restored = np.empty_like(sorted_probs)
    restored[order] = sorted_probs
    aligned = align_probs_to_labels(restored, src_labels, target_labels)
    del enc_model, w_head, b_head
    gc.collect()
    torch.cuda.empty_cache()
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--branch",
        choices=["deberta", "modernbert", "qwen3_8b_lora", "qwen3_14b_lora", "llama31_8b_lora", "olmo2_7b_lora", "seqcls", "nlm_enc"],
        required=True,
    )
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--base-model-path", default="")
    parser.add_argument("--out-npy", required=True)
    parser.add_argument("--out-wpca-npy", default="")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--config-path", default="")
    args = parser.parse_args()

    cfg_path = Path(args.config_path) if args.config_path else (Path(__file__).resolve().parents[2] / "configs" / "competition.yaml")
    target_labels = load_config(cfg_path)["labels"]

    test_df = pd.read_csv(args.test_path)
    texts = test_df["text"].astype(str).tolist()
    wpca_probs = None
    if args.branch in ("deberta", "modernbert"):
        probs = predict_encoder_5fold(Path(args.model_root), texts, is_modern=(args.branch == "modernbert"))
    elif args.branch == "seqcls":
        probs = predict_seqcls_single(Path(args.model_root), texts, target_labels=target_labels, max_length=args.max_length)
    elif args.branch == "nlm_enc":
        probs = predict_nlm_enc_single(Path(args.model_root), texts, target_labels=target_labels, max_length=args.max_length)
    else:
        probs, wpca_probs = predict_llm_lora_5fold(
            Path(args.base_model_path),
            Path(args.model_root),
            texts,
            batch_size=args.batch_size,
            max_length=args.max_length,
            load_in_4bit=args.load_in_4bit,
        )

    Path(args.out_npy).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_npy, probs)
    print(f"[run_branch:{args.branch}] Saved {probs.shape} -> {args.out_npy}", flush=True)
    if args.out_wpca_npy and wpca_probs is not None:
        Path(args.out_wpca_npy).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_wpca_npy, wpca_probs)
        print(f"[run_branch:{args.branch}:wpca] Saved {wpca_probs.shape} -> {args.out_wpca_npy}", flush=True)


if __name__ == "__main__":
    main()
