"""Modal L40S 48GB (bf16) Phase 8.3: Complete final 2 pieces within ~$2.45 remaining budget.

1. Task A (~2 min): Generate missing fold_4 OOF (oof_val_linear.npy, oof_val_wpca.npy) and
   wpca_head.npz from already-trained Llama-3.1-8B-Base fold_4 adapter + readout_head.pt.
2. Task B (~10 min): Two-Stage Class-Tagged Qwen3-4B-Base (Open Pool -> 5-fold Train) for
   OpenAI 4-sibling cluster (gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra).
3. Task C (~8 min): Two-Stage Class-Tagged Qwen3-4B-Base (Open Pool -> 5-fold Train) for
   Google Flash 3-sibling cluster (gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash).
"""

from __future__ import annotations

from pathlib import Path
import modal

app = modal.App("ntl-phase8-3-final-pieces")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.51.0,<5.0.0",
        "peft>=0.14.0",
        "accelerate>=1.2.0",
        "safetensors>=0.4.5",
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


def _complete_llama_fold4(
    folds_path: Path,
    adapter_dir: Path,
    out_dir: Path,
    base_model_id: str = "unsloth/Meta-Llama-3.1-8B",
    max_length: int = 512,
    batch_size: int = 16,
    wpca_dim: int = 256,
) -> dict:
    import gc
    import json
    import time
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from src.config import load_config
    from src.eval.metrics import evaluate_oof_full
    from src.models.llm_multilayer_lora import load_multilayer_lora_for_inference
    from src.models.wpca_gaussian import WPCAGaussianHead

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "oof_val_linear.npy").exists() and (out_dir / "wpca_head.npz").exists():
        print("[Phase 8.3 Task A] Llama fold_4 outputs already cached, skipping.", flush=True)
        return json.loads((out_dir / "meta.json").read_text()) if (out_dir / "meta.json").exists() else {"cached": True}

    cfg = load_config("/app/configs/competition.yaml")
    labels = cfg["labels"]
    l2i = {l: i for i, l in enumerate(labels)}
    folds_df = pd.read_parquet(folds_path)
    y_all = folds_df["model"].map(l2i).to_numpy(dtype=np.int64)
    tr_mask = (folds_df["fold"] != 4).to_numpy()
    va_mask = (folds_df["fold"] == 4).to_numpy()

    print(f"[Phase 8.3 Task A] Loading {base_model_id} + {adapter_dir} (tr={int(tr_mask.sum())}, va={int(va_mask.sum())})", flush=True)
    tok, clf = load_multilayer_lora_for_inference(
        base_model_path=base_model_id,
        adapter_dir=adapter_dir,
        num_labels=len(labels),
        load_in_4bit=False,
        device_map=None,
    )
    device = torch.device("cuda")
    clf = clf.to(device).eval()

    class TextDS(Dataset):
        def __init__(self, texts: list[str]):
            self.texts = texts

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, i):
            return self.texts[i]

    def extract_all(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        loader = DataLoader(
            TextDS(sorted_texts),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda b: tok(b, padding=True, truncation=True, max_length=max_length, return_tensors="pt"),
        )
        feats_list, probs_list = [], []
        with torch.no_grad():
            for enc in loader:
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    feat = clf.extract_features(input_ids, attn)
                    logits = clf.head(feat)
                feats_list.append(feat.float().cpu().numpy())
                probs_list.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        feats_sorted = np.concatenate(feats_list, axis=0)
        probs_sorted = np.concatenate(probs_list, axis=0)
        feats_out = np.empty_like(feats_sorted)
        probs_out = np.empty_like(probs_sorted)
        feats_out[order] = feats_sorted
        probs_out[order] = probs_sorted
        return feats_out, probs_out

    tr_feats, _ = extract_all(folds_df.loc[tr_mask, "text"].fillna("").astype(str).tolist())
    va_feats, va_probs_lin = extract_all(folds_df.loc[va_mask, "text"].fillna("").astype(str).tolist())

    wpca = WPCAGaussianHead(n_components=wpca_dim)
    wpca.fit(tr_feats, y_all[tr_mask])
    va_probs_wpca = wpca.predict_proba(va_feats)

    ba_lin = evaluate_oof_full(y_all[va_mask], va_probs_lin)
    ba_wpca = evaluate_oof_full(y_all[va_mask], va_probs_wpca)

    np.save(out_dir / "oof_val_linear.npy", va_probs_lin.astype(np.float32))
    np.save(out_dir / "oof_val_wpca.npy", va_probs_wpca.astype(np.float32))
    np.savez(out_dir / "wpca_head.npz", **wpca.state_dict())
    meta = {
        "fold": 4,
        "n_val": int(va_mask.sum()),
        "ba_linear": round(ba_lin, 5),
        "ba_wpca": round(ba_wpca, 5),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[Phase 8.3 Task A] Llama-3.1-8B fold_4 DONE: linear_BA={ba_lin:.4f} | wpca_BA={ba_wpca:.4f} | {meta['elapsed_s']}s", flush=True)

    del clf, tok
    gc.collect()
    torch.cuda.empty_cache()
    return meta


@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 55,  # 55 min hard cap (<= $1.79 max, safely within ~$2.45 remaining budget)
    volumes={"/data": data_vol, "/artifacts": out_vol},
)
def run_phase8_3(
    pool_per_class: int = 2000,
    max_length: int = 384,
    lora_r: int = 16,
) -> dict:
    import sys

    sys.path.insert(0, "/app")
    from src.training.train_class_tagged_lm import train_class_tagged_lm

    folds_path = Path("/data/folds_5_sgkf_colab.parquet")
    pool_path = Path("/data/clean_open_pool.parquet")
    out_root = Path("/artifacts/phase8_3")
    out_root.mkdir(parents=True, exist_ok=True)

    results = {}

    # Task A: Complete Llama-3.1-8B fold_4 OOF + WPCA
    results["llama31_8b_fold4"] = _complete_llama_fold4(
        folds_path=folds_path,
        adapter_dir=Path("/data/llama31_8b_fold4"),
        out_dir=out_root / "llama31_8b_fold4",
    )
    out_vol.commit()

    # Task B: Two-Stage Class-Tagged Qwen3-4B-Base for OpenAI 4-sibling cluster
    results["class_lm_openai4"] = train_class_tagged_lm(
        model_id="Qwen/Qwen3-4B-Base",
        run_name="class_lm_openai4",
        folds_path=folds_path,
        pool_path=pool_path,
        pool_per_class=pool_per_class,
        out_dir=out_root / "class_lm_openai4",
        target_labels=["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
        max_length=max_length,
        batch_size=8,
        grad_accum=2,
        stage1_epochs=1,
        epochs=3,
        lora_r=lora_r,
        on_checkpoint=out_vol.commit,
    )

    # Task C: Two-Stage Class-Tagged Qwen3-4B-Base for Google Flash 3-sibling cluster
    results["class_lm_google3"] = train_class_tagged_lm(
        model_id="Qwen/Qwen3-4B-Base",
        run_name="class_lm_google3",
        folds_path=folds_path,
        pool_path=pool_path,
        pool_per_class=pool_per_class,
        out_dir=out_root / "class_lm_google3",
        target_labels=["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
        max_length=max_length,
        batch_size=8,
        grad_accum=2,
        stage1_epochs=1,
        epochs=3,
        lora_r=lora_r,
        on_checkpoint=out_vol.commit,
    )

    out_vol.commit()
    return results


@app.local_entrypoint()
def main(pool_per_class: int = 2000) -> None:
    res = run_phase8_3.remote(pool_per_class=pool_per_class)
    print("Phase 8.3 Modal COMPLETE:", res)
