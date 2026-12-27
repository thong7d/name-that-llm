"""Isolated subprocess worker for Qwen3.8-27B NF4 (4-shard TextOnly + e162 SEQ_CLS LoRA).

Installs the offline qwen38 wheel bundle into an isolated target directory and re-execs
itself with PYTHONPATH prepended so the parent Kaggle process keeps its original
transformers/bitsandbytes environment untouched.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import softmax

from src.config import load_config
from src.inference.label_alignment import align_probs_to_labels

R27_LABELS_DEFAULT = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k3",
]


def _log(*args) -> None:
    print(f"[qwen27b_nf4 {time.strftime('%H:%M:%S')}]", *args, flush=True)


def align_r27_logits_to_probs(
    logits: np.ndarray,
    src_labels: list[str],
    dst_labels: list[str],
    temp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Align raw 18-class logits from R27 order to canonical competition label order."""
    logits_f64 = np.asarray(logits, dtype=np.float64)
    if logits_f64.ndim != 2 or logits_f64.shape[1] != len(src_labels):
        raise ValueError(f"Expected logits shape (N, {len(src_labels)}), got {logits_f64.shape}")
    if set(src_labels) != set(dst_labels) or len(src_labels) != len(dst_labels):
        raise ValueError(f"Label set mismatch: src={src_labels} vs dst={dst_labels}")
    inv_temp = 1.0 / max(float(temp), 1e-6)
    probs_src = softmax(logits_f64 * inv_temp, axis=1)
    probs_dst = align_probs_to_labels(probs_src, src_labels, dst_labels)
    perm = [src_labels.index(lbl) for lbl in dst_labels]
    logits_dst = logits_f64[:, perm].astype(np.float32)
    return logits_dst, probs_dst.astype(np.float64)


def install_qwen38_wheels(assets_dir: Path, target_dir: Path) -> Path:
    """Install offline qwen38 Linux wheels into an isolated target directory."""
    wheels_dir = assets_dir / "name-that-llm-artifacts" / "qwen38-offline-linux"
    if not wheels_dir.is_dir():
        matches = list(assets_dir.rglob("qwen38-offline-linux"))
        if matches:
            wheels_dir = matches[0]
    wheels = sorted(wheels_dir.glob("*.whl"))
    if len(wheels) < 6:
        raise FileNotFoundError(f"Expected >= 6 qwen38 offline wheels under {wheels_dir}, found {wheels}")
    if not (target_dir / "transformers").is_dir():
        target_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--disable-pip-version-check",
                "--quiet",
                "--target",
                str(target_dir),
                *[str(w) for w in wheels],
            ],
            check=True,
        )
    return target_dir


def triangular_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size: int = 64,
    initial_state=None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
):
    """Exact pure-PyTorch fallback for Qwen3.5/3.8 linear attention without fla/triton kernels."""
    import torch
    from torch.nn import functional as F
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1.0 / (query.shape[-1] ** 0.5)
    query = query * scale
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    with torch.autocast(device_type=query.device.type, enabled=False):
        identity = torch.eye(chunk_size, dtype=torch.float32, device=attn.device)
        coefficient = identity - attn.float()
        identity = identity.expand_as(coefficient)
        attn = torch.linalg.solve_triangular(coefficient, identity, upper=False, unitriangular=True)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )
    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def compute_dynamic_pack_size(length: int, capacity: int) -> int:
    padded = ((int(length) + 63) // 64) * 64
    return min(max(1, int(capacity)), max(1, 1536 // max(64, padded)))


def stage_shards_parallel(paths: list[Path], target: Path) -> list[Path]:
    from concurrent.futures import ThreadPoolExecutor

    target.mkdir(parents=True, exist_ok=True)
    needed = sum(p.stat().st_size for p in paths) + (4 << 30)
    if shutil.disk_usage(target).free < needed:
        _log("Insufficient local scratch for staging NF4 shards; reading directly from mount.")
        return paths

    def _stage_one(src: Path) -> Path:
        dst = target / src.name
        if not dst.is_file() or src.stat().st_size != dst.stat().st_size:
            part = dst.with_suffix(".part")
            shutil.copyfile(src, part)
            if part.stat().st_size != src.stat().st_size:
                raise IOError(f"Incomplete local NF4 shard copy: {src}")
            part.replace(dst)
        return dst

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(_stage_one, paths))


def build_nf4_base_folder(folder: Path, shards: list[Path], reference: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for path in shards:
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hdr_len))
        keys = set(header) - {"__metadata__"}
        overlap = keys & weight_map.keys()
        if overlap:
            raise ValueError(f"Duplicate keys across NF4 shards: {list(overlap)[:5]}")
        weight_map.update(dict.fromkeys(keys, path.name))
        link_path = folder / path.name
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        link_path.symlink_to(path)
    if not any("embed_tokens.weight" in k for k in weight_map) or any("visual." in k for k in weight_map):
        raise ValueError("Unexpected NF4 shard key layout (must contain text embed_tokens and no visual weights)")
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    (folder / "config.json").write_bytes((reference / "config.json").read_bytes())
    return folder


def load_qwen27b_backbone(folder: Path):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    parent = AutoModelForSequenceClassification._model_mapping[type(cfg)]

    class TextOnly(parent):
        def __init__(self, config):
            super().__init__(config)
            del self.model.visual

    n_gpus = torch.cuda.device_count()
    if n_gpus >= 2:
        device_map = {
            "model.language_model.embed_tokens": 0,
            "model.language_model.rotary_emb": 0,
            "model.language_model.norm": 1,
            "score": 1,
        }
        device_map.update({f"model.language_model.layers.{i}": int(i >= 30) for i in range(64)})
    else:
        device_map = "auto"

    qwen.FusedRMSNormGated = None
    model, info = TextOnly.from_pretrained(
        folder,
        config=cfg,
        local_files_only=True,
        device_map=device_map,
        dtype=torch.float16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Qwen3.8-27B base did not load in 4-bit NF4")
    bad = {k: info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(k)}
    if bad:
        raise RuntimeError(f"Unexpected loading issues for Qwen3.8-27B NF4: {str(bad)[:800]}")
    model.eval().requires_grad_(False)
    for layer in model.model.language_model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.causal_conv1d_fn = None
            layer.linear_attn.chunk_gated_delta_rule = triangular_chunk_gated_delta_rule
    return model


def attach_seqcls_adapter(model, adapter_dir: Path) -> tuple[object, list[str], int]:
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("task_type") != "SEQ_CLS":
        raise ValueError(f"Expected SEQ_CLS adapter, got {cfg.get('task_type')}")
    src_labels = list(cfg.get("labels", R27_LABELS_DEFAULT))
    r = int(cfg["r"])
    scale = float(cfg["lora_alpha"]) / float(r)
    st = load_file(str(adapter_dir / "adapter_model.safetensors"))
    n_hooks = 0
    for key in sorted(k for k in st if k.endswith(".lora_A.weight")):
        name = (
            key.removesuffix(".lora_A.weight")
            .replace("base_model.model.model.layers.", "model.language_model.layers.", 1)
            .replace("base_model.model.model.", "model.", 1)
        )
        mod = model.get_submodule(name)
        a = st[key].to(mod.weight.device, torch.float32)
        b = st[key.replace(".lora_A.", ".lora_B.")].to(mod.weight.device, torch.float32)
        if a.shape != (r, mod.in_features) or b.shape != (mod.out_features, r):
            raise ValueError(f"LoRA shape mismatch on {name}: A={a.shape}, B={b.shape}")
        mod.register_forward_hook(
            lambda m, args, out, a=a, b=b: (out.float() + scale * F.linear(F.linear(args[0].float(), a), b)).to(out.dtype)
        )
        n_hooks += 1
    head = st["base_model.model.score.weight"].to(model.score.weight.device, torch.float32)
    if head.shape[0] != len(src_labels) or not torch.isfinite(head).all():
        raise ValueError(f"Invalid classifier head: shape={head.shape}")
    return head, src_labels, n_hooks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Qwen3.8-27B NF4 e162 isolated inference")
    ap.add_argument("--query-csv", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--shard", action="append", required=True)
    ap.add_argument("--wheels-assets", default="")
    ap.add_argument("--config-path", default="configs/competition.yaml")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--work", default="/kaggle/temp/r27")
    ap.add_argument("--keep-work", action="store_true", help="Do not delete staged NF4 shards after scoring")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t_start = time.time()

    if args.wheels_assets:
        target = install_qwen38_wheels(Path(args.wheels_assets), Path("/kaggle/temp/py38"))
        if not os.environ.get("_NTL_R27_REEXEC"):
            prev_pp = os.environ.get("PYTHONPATH", "")
            repo_root = str(Path(__file__).resolve().parents[2])
            parts = [str(target), repo_root] + ([prev_pp] if prev_pp else [])
            env = dict(
                os.environ,
                PYTHONPATH=":".join(parts),
                _NTL_R27_REEXEC="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
            )
            os.execve(sys.executable, [sys.executable, "-u", os.path.abspath(__file__), *(argv if argv is not None else sys.argv[1:])], env)

    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    cfg = load_config(args.config_path)
    dst_labels = list(cfg["labels"])

    query_path = Path(args.query_csv)
    q = pd.read_csv(query_path, dtype={"id": str}) if query_path.suffix == ".csv" else pd.read_parquet(query_path)
    q["text"] = q["text"].fillna("").astype(str)

    adapter_dir = Path(args.adapter_dir)
    if (adapter_dir / "adapter" / "adapter_config.json").is_file():
        adapter_dir = adapter_dir / "adapter"
    reference = Path(args.reference)
    if (reference / "base" / "config.json").is_file():
        reference = reference / "base"
    shards = [Path(s) for s in args.shard]

    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    staged_dir = work_dir / "staged"
    shards = stage_shards_parallel(shards, staged_dir)
    base_dir = build_nf4_base_folder(work_dir / "qwen38-27b-nf4-text", shards, reference)

    _log(f"Loading Qwen3.8-27B NF4 for {len(q)} rows, adapter={adapter_dir}")
    model = load_qwen27b_backbone(base_dir)
    head, src_labels, n_hooks = attach_seqcls_adapter(model, adapter_dir)
    tok = AutoTokenizer.from_pretrained(reference, local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    gpu_gb = [round(torch.cuda.memory_allocated(d) / (1 << 30), 1) for d in range(torch.cuda.device_count())]
    _log(f"Ready: {n_hooks} LoRA hooks, GPU mem GB={gpu_gb}, src_labels[0..2]={src_labels[:3]}")

    texts = q["text"].tolist()
    ids = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
    ids = [x if x else [tok.eos_token_id] for x in ids]
    order = np.argsort([-len(x) for x in ids], kind="stable")
    logits = np.zeros((len(ids), len(src_labels)), dtype=np.float32)
    scored = np.zeros(len(ids), dtype=bool)

    capacity = max(1, int(args.batch_size))
    i = 0
    t_loop = time.time()
    last_log = time.time()
    while i < len(order):
        bs = compute_dynamic_pack_size(len(ids[order[i]]), capacity)
        idx = order[i : i + bs]
        try:
            with torch.inference_mode():
                batch = tok.pad({"input_ids": [ids[j] for j in idx]}, padding=True, return_tensors="pt")
                inp_ids = batch.input_ids.to("cuda:0")
                mask = batch.attention_mask.to("cuda:0")
                hidden = model.model.language_model(
                    input_ids=inp_ids, attention_mask=mask, use_cache=False
                ).last_hidden_state
                last_pos = (mask.sum(1) - 1).to(hidden.device)
                last_h = hidden[torch.arange(len(hidden), device=hidden.device), last_pos]
                out = F.linear(last_h.to(head.device, torch.float32), head).cpu().numpy()
            logits[idx] = out
            del inp_ids, mask, hidden, last_h, batch
        except Exception as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) or bs == 1:
                raise
            torch.cuda.empty_cache()
            capacity = max(1, bs // 2)
            _log(f"OOM at bs={bs}, reducing capacity to {capacity}")
            continue
        scored[idx] = True
        i += len(idx)
        if time.time() - last_log > 120.0 or i == len(order):
            rate = (time.time() - t_loop) / max(1, i)
            _log(f"{i}/{len(order)} scored | {rate:.2f}s/row | {(len(order) - i) * rate / 60:.1f} min left")
            last_log = time.time()

    ok = scored & np.isfinite(logits).all(axis=1)
    if not ok.all():
        raise RuntimeError(f"Non-finite or missing Qwen3.8-27B NF4 scores ({int((~ok).sum())} bad rows)")

    aligned_logits, aligned_probs = align_r27_logits_to_probs(logits, src_labels, dst_labels, temp=args.temp)
    elapsed = float(time.time() - t_start)

    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        ids=q["id"].astype(str).to_numpy().astype("U"),
        labels=np.array(dst_labels),
        logits=aligned_logits,
        probs=aligned_probs.astype(np.float32),
        scored=ok,
        seconds=np.array([elapsed], dtype=np.float64),
    )
    _log(f"Saved {out_path} rows={len(q)} elapsed={elapsed:.1f}s")

    del model, head
    gc.collect()
    torch.cuda.empty_cache()
    if not args.keep_work and work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
        _log(f"Cleaned temporary work dir {work_dir}")


if __name__ == "__main__":
    main()
