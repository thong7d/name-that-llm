"""Isolated subprocess worker for Kimi-K3 INT3 Layer-69 Probe (andy2709/kimi-k3-int3-t4 + kprobe_d9_69_c01.npz).

Streams layers 0..69 of Kimi-K3 INT3 across both T4 GPUs in parallel (probe-only mode: skips layers 70..92
and 163k lm_head softmax for 25-30% speedup and zero GLM quantization/prefix mismatch), verifies all 8 part
manifests and artifact SHA256 hashes, and outputs label-aligned 18-class probe logits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

KIMI_PART_HASHES = [
    "6ce61fcdf88187fb8a280309a77e09363cc9a1de88b16d13ba8e6e3ef53707ea",
    "c440cb60f82fd86edc6cbc0d57ddea58ccad497eec9b702f9b61242b58f83629",
    "d4eb9e3b3cd996fbe87a74de147d9237f78a9b670dd5e310bd483ab51356b9b1",
    "ee950e2ac0d1317d6aab6e39ad90d762056af9b58f9e47a94ab913e06cd1c254",
    "e4b38e489f0f6a1e3be36dd6d626b70f347f2dca60ac7611bcf7b49be0251479",
    "56a2830fb6ad97eadc573ee4aca35e897a55a81979ce312502fc5d565e4b024b",
    "deb07444588388c887716df5d9b3e8d81e67ef67e86293b06fa8f6ba5ec925bb",
    "903694bcfee29a8f0d48ddabd690e2283ab601fb78dc8539f8a78511fb117155",
]
KIMI_ARTIFACTS = {
    "kimi_prefix.txt": "5f7d2da75aa736421e82f0194ed57dad4915b5c15cc3f0fc4f0faf15b2564b7a",
    "kint3_fusion_d9i_top3_kp69.json": "d5d149fe04aac933245379828a41503efc38e37b83b9c06f7c6df9d93601162d",
    "kprobe_d9_69_c01.npz": "f132c238e109e4d783b7ac23c53a00521cc06a25597b38548c815536de410165",
}
KIMI_PROBE_LAYER = 69
KIMI_POSITIONS = 104_000
KIMI_PROBE_FILE = "kprobe_d9_69_c01.npz"
KIMI_SPEC_FILE = "kint3_fusion_d9i_top3_kp69.json"
KIMI_PREFIX_FILE = "kimi_prefix.txt"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def balanced_splits(lengths: list[int] | np.ndarray, devices: list[str]) -> list[tuple[str, list[int]]]:
    """Greedy longest-first load balancer keeping whole passages on one GPU."""
    jobs: list[list[int]] = [[] for _ in devices]
    load = np.zeros(len(devices), dtype=np.int64)
    for j in np.argsort(-np.asarray(lengths), kind="stable"):
        d = int(load.argmin())
        load[d] += int(lengths[j])
        jobs[d].append(int(j))
    return [(dev, rows) for dev, rows in zip(devices, jobs) if rows]


def can_write_kimi_label(label: str, text: str) -> bool:
    if " — " in text and label not in {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}:
        return False
    if "—" in text and label.startswith("gemini-"):
        return False
    if label.startswith(("glm-", "claude-")) and any(ch in text for ch in "’‘“”"):
        return False
    return True


def select_kimi_probe_candidates(
    log_probs: np.ndarray,
    labels: list[str],
    locked_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Order Kimi-near decisions first (rank<=3, margin<2.0), then remaining close non-GLM non-GPT5-sibling margins."""
    z = np.asarray(log_probs, dtype=np.float64)
    n, n_c = z.shape
    if n_c != len(labels):
        raise ValueError(f"Expected {len(labels)} classes, got {n_c}")
    order = np.argsort(-z, axis=1, kind="stable")
    a, b = order[:, 0], order[:, 1]
    idx_all = np.arange(n)
    gap = z[idx_all, a] - z[idx_all, b]

    k = labels.index("kimi-k3")
    against = np.delete(z, k, axis=1).max(axis=1)
    rank = 1 + np.sum(z > z[:, k, None], axis=1)
    margin = np.abs(z[:, k] - against)

    family = np.array([c.split("-")[0] for c in labels])
    gpt5_siblings = np.array([x.startswith("gpt-5.") for x in labels])
    locked = np.zeros(n, dtype=bool) if locked_mask is None else np.asarray(locked_mask, dtype=bool)
    allowed = (~locked) & (family[a] != "glm") & (family[b] != "glm")

    near = (rank <= 3) & (margin < 2.0) & allowed
    extra = (gap < 1.0) & ~(gpt5_siblings[a] & gpt5_siblings[b]) & allowed & (~near)

    def _ordered(mask: np.ndarray, key: np.ndarray) -> np.ndarray:
        rows = np.flatnonzero(mask)
        return rows[np.argsort(key[rows], kind="stable")]

    return np.concatenate((_ordered(near, margin), _ordered(extra, gap))).astype(np.int64)


def compute_kimi_probe_logits(states: np.ndarray, probe_npz_path: Path) -> np.ndarray:
    """Apply standardized PCA + linear probe weights from kprobe_d9_69_c01.npz."""
    z = np.asarray(states, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 7168 or not np.isfinite(z).all():
        raise ValueError(f"Unexpected Kimi layer-69 pooled states shape={z.shape}")
    with np.load(probe_npz_path, allow_pickle=False) as p:
        standard = (z - p["mu"]) / p["sd"]
        low = (standard - p["pmean"]) @ p["comps"].T
        logits = low @ p["coef"].T + p["icpt"]
    if logits.shape != (len(z), 18) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid Kimi probe output shape={logits.shape}")
    return logits - logits.mean(axis=1, keepdims=True)


def apply_kimi_probe_update(
    probs: np.ndarray,
    labels: list[str],
    texts: list[str],
    selected_rows: np.ndarray,
    probe_logits_aligned: np.ndarray,
    locked_mask: np.ndarray | None = None,
    probe_weight: float = 0.08,
    max_read_change_frac: float = 0.25,
    max_global_change_frac: float = 0.08,
) -> tuple[np.ndarray, int]:
    """Mass-preserving pairwise top-2 update using Kimi layer-69 probe logits with strict safety guards."""
    p = np.asarray(probs, dtype=np.float64)
    rows = np.asarray(selected_rows, dtype=np.int64)
    pl = np.asarray(probe_logits_aligned, dtype=np.float64)
    n, n_c = p.shape
    if len(rows) == 0:
        return p.copy(), 0
    if pl.shape != (len(rows), n_c) or not np.isfinite(pl).all():
        raise ValueError(f"Invalid probe_logits shape={pl.shape}")
    if len(texts) != n:
        raise ValueError(f"texts length {len(texts)} != {n}")

    locked = np.zeros(n, dtype=bool) if locked_mask is None else np.asarray(locked_mask, dtype=bool)
    log_p = np.log(np.clip(p, 1e-15, 1.0))
    order = np.argsort(-log_p, axis=1, kind="stable")
    out_lp = log_p.copy()

    for pos, row_i in enumerate(rows):
        i = int(row_i)
        a, b = int(order[i, 0]), int(order[i, 1])
        if locked[i] or labels[a].startswith("glm-") or labels[b].startswith("glm-"):
            continue
        if not can_write_kimi_label(labels[b], texts[i]):
            continue
        pair = np.array([a, b], dtype=np.int64)
        pair_mass = float(logsumexp(log_p[i, pair]))
        pair_new = log_p[i, pair] + float(probe_weight) * pl[pos, pair]
        out_lp[i, pair] = pair_new - float(logsumexp(pair_new)) + pair_mass

    q = softmax(out_lp, axis=1)
    n_changed = int((q.argmax(axis=1) != p.argmax(axis=1)).sum())
    if len(rows) >= 12 and (n_changed > float(max_read_change_frac) * len(rows) or n_changed > float(max_global_change_frac) * n):
        raise RuntimeError(
            f"Kimi probe changed {n_changed}/{len(rows)} ({n_changed/max(1,len(rows)):.1%}) / {n} rows, exceeding guard"
        )
    return q, n_changed


def verify_kimi_inputs(root: Path = Path("/kaggle/input")) -> tuple[list[Path], Path, Path]:
    """Verify all 8 Kimi-K3 INT3 model part manifests, 94 shard byte sizes, and 3 artifact SHA256 hashes."""
    def _find(relative: str, name: str, leaf: str) -> Path:
        for base in (root / relative / name, root / name):
            if (base / leaf).is_file():
                return base
        matches = sorted(root.rglob(Path(leaf).name))
        for m in matches:
            norm = str(m).replace("\\", "/").lower()
            if name.lower() in norm:
                cur = m.parent
                for _ in range(len(Path(leaf).parts) - 1):
                    cur = cur.parent
                if (cur / leaf).is_file():
                    return cur
        raise FileNotFoundError(f"Could not locate {name} ({leaf}) under {root}")

    model_root = _find("models/andy2709", "kimi-k3-int3-t4", "pytorch/int3-t4-p0/1/manifest.json")
    roots: list[Path] = []
    shards: set[str] = set()
    for i, expected in enumerate(KIMI_PART_HASHES):
        ver = "2" if i == 7 else "1"
        part = model_root / "pytorch" / f"int3-t4-p{i}" / ver
        manifest = part / "manifest.json"
        if not manifest.is_file() or _sha256_file(manifest) != expected:
            raise ValueError(f"Manifest mismatch for Kimi-K3 part {i} at {manifest}")
        spec = json.loads(manifest.read_bytes())
        for sp in part.glob("*.safetensors"):
            if sp.name in shards or sp.stat().st_size != spec[sp.name]["bytes"]:
                raise ValueError(f"Invalid Kimi-K3 shard {sp.name}")
            shards.add(sp.name)
        if i == 0:
            for fname in ("config.json", "tiktoken.model"):
                if _sha256_file(part / fname) != spec[fname]["sha256"]:
                    raise ValueError(f"Unexpected Kimi-K3 {fname}")
        roots.append(part)
    if shards != {f"model-{i:05}-of-00094.safetensors" for i in range(1, 95)}:
        raise ValueError(f"Expected 94 unique Kimi-K3 shards, found {len(shards)}")

    code_dir = _find("datasets/siddhantrajhans", "name-that-llm-pipeline-code", KIMI_PREFIX_FILE)
    weights_dir = _find("datasets/siddhantrajhans", "name-that-llm-pipeline-weights", KIMI_PROBE_FILE)
    for fname, expected in KIMI_ARTIFACTS.items():
        base = weights_dir if fname == KIMI_PROBE_FILE else code_dir
        if _sha256_file(base / fname) != expected:
            raise ValueError(f"SHA256 mismatch for Kimi artifact {fname}")
    return roots, code_dir, weights_dir


def _exact_dequantizer(reader):
    import torch

    if not hasattr(torch, "compile"):
        return None
    try:
        compiled = torch.compile(reader.dequant, dynamic=False)
    except Exception:
        return None
    checked: set = set()

    def _unpack(q, s, z, k, n, dtype):
        nonlocal compiled
        if compiled is None:
            return reader.dequant(q, s, z, k, n, dtype)
        key = (q.shape, k, n, dtype, q.device)
        try:
            w = compiled(q, s, z, k, n, dtype)
            if key not in checked:
                ref = reader.dequant(q, s, z, k, n, dtype)
                if not torch.equal(w, ref):
                    raise ValueError("Fused INT3 unpacking diverged from reference")
                checked.add(key)
            return w
        except Exception:
            compiled = None
            return reader.dequant(q, s, z, k, n, dtype)

    return _unpack


def read_kimi_probe_states(
    roots: list[Path],
    code_dir: Path,
    weights_dir: Path,
    texts: list[str],
    queue: np.ndarray,
    dst_labels: list[str],
    token_limit: int = KIMI_POSITIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream Kimi-K3 INT3 layers 0..69 across available GPUs and return (selected_rows, aligned_probe_logits)."""
    import torch
    from src.models import kimi_reader as reader

    n_gpus = torch.cuda.device_count()
    if n_gpus < 1:
        raise RuntimeError("Kimi-K3 INT3 requires GPU")
    devices = [f"cuda:{i}" for i in range(min(2, n_gpus))]

    spec = json.loads((code_dir / KIMI_SPEC_FILE).read_text(encoding="utf-8"))
    src_labels = list(spec["labels"])
    if set(src_labels) != set(dst_labels) or len(dst_labels) != 18:
        raise ValueError("Kimi-K3 probe label set mismatch")

    cfg = reader.Cfg(json.loads((roots[0] / "config.json").read_text(encoding="utf-8"))["text_config"])
    if (cfg.L, cfg.H, cfg.E) != (93, 7168, 896):
        raise ValueError(f"Unexpected Kimi-K3 architecture: {(cfg.L, cfg.H, cfg.E)}")

    tokenizer = reader.Tok(roots[0] / "tiktoken.model")
    prefix = tokenizer.prefix(code_dir / KIMI_PREFIX_FILE)
    if len(prefix) != 37 or prefix[-1] != 163589:
        raise ValueError("Unexpected Kimi-K3 prefix tokenization")

    rows: list[int] = []
    seqs: list[list[int]] = []
    remaining = int(token_limit) - 513 * max(0, len(devices) - 1)
    for row_i in queue:
        i = int(row_i)
        ids = tokenizer.encode(texts[i])[:512]
        if len(ids) <= 16:
            continue
        if len(ids) + 1 > remaining:
            break
        rows.append(i)
        seqs.append([prefix[-1]] + ids)
        remaining -= len(ids) + 1
    if not rows:
        raise ValueError("No complete passages fit in Kimi-K3 pass")

    sizes = np.array([len(s) for s in seqs], dtype=np.int64)
    splits = balanced_splits(sizes, devices)
    print(
        f"[kimi_probe] Streaming layers 0..{KIMI_PROBE_LAYER} on {len(rows)} rows, "
        f"{int(sizes.sum())} tokens across {devices}",
        flush=True,
    )

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    store = reader.Store(roots, threads=32, piece_mb=8, many=True)
    try:
        groups = [(dev, [seqs[j] for j in block]) for dev, block in splits]
        unpack = _exact_dequantizer(reader)
        with torch.inference_mode():
            values = reader.run_groups(
                store,
                cfg,
                prefix[:-1],
                groups,
                chunk=16,
                sub=4,
                log=lambda s: print(s, flush=True),
                stats_every=10,
                bank_host=True,
                gpu_banks=3,
                dq_fn=unpack,
                pool_layers=(KIMI_PROBE_LAYER,),
                layers=KIMI_PROBE_LAYER + 1,
                final=False,
            )
    finally:
        store.close()

    n_sel = len(rows)
    states = np.zeros((n_sel, cfg.H), dtype=np.float16)
    seen = np.zeros(n_sel, dtype=bool)
    for group, (_, block) in zip(values, splits, strict=True):
        layer_states = group["pooled"][KIMI_PROBE_LAYER]
        if len(layer_states) != len(block):
            raise ValueError("Missing Kimi-K3 GPU rows")
        for j, idx_pos in enumerate(block):
            if seen[idx_pos] or tuple(layer_states[j].shape) != (cfg.H,):
                raise ValueError("Duplicate or invalid Kimi-K3 pooled state")
            seen[idx_pos] = True
            states[idx_pos] = layer_states[j].numpy()
    if not seen.all() or not np.isfinite(states).all():
        raise ValueError("Incomplete or non-finite Kimi-K3 pooled states")

    raw_probe = compute_kimi_probe_logits(states, weights_dir / KIMI_PROBE_FILE)
    perm = [src_labels.index(lbl) for lbl in dst_labels]
    return np.asarray(rows, dtype=np.int64), raw_probe[:, perm].astype(np.float32)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Kimi-K3 INT3 Layer-69 probe worker")
    ap.add_argument("--query-csv", required=True)
    ap.add_argument("--queue-npy", required=True, help="1D int64 indices into query-csv in priority order")
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--config-path", default="configs/competition.yaml")
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--token-limit", type=int, default=KIMI_POSITIONS)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    t0 = time.time()
    args = parse_args(argv)
    from src.config import load_config

    labels = list(load_config(args.config_path)["labels"])
    roots, code_dir, weights_dir = verify_kimi_inputs(Path(args.input_root))
    df = pd.read_csv(args.query_csv, dtype={"id": str})
    texts = df["text"].fillna("").astype(str).tolist()
    queue = np.load(args.queue_npy).astype(np.int64)

    selected_rows, probe_logits = read_kimi_probe_states(
        roots=roots,
        code_dir=code_dir,
        weights_dir=weights_dir,
        texts=texts,
        queue=queue,
        dst_labels=labels,
        token_limit=args.token_limit,
    )
    elapsed = float(time.time() - t0)
    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        rows=selected_rows,
        ids=df["id"].astype(str).to_numpy(dtype="U")[selected_rows],
        labels=np.array(labels, dtype="U"),
        probe_logits=probe_logits,
        seconds=np.array([elapsed], dtype=np.float64),
    )
    print(f"[kimi_probe] Saved {probe_logits.shape} -> {out_path} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
