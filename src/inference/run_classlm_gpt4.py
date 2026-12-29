"""Isolated subprocess worker for Class-Tagged LM GPT-4 Reader (sanpier/ntl-classlm-gpt4 + Qwen3-4B-Base).

Reads each routed passage under the 4 trained class tags ("Model: <class>\n") for
['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra'], extracts 54 tag-difference
features from exact per-token log-probabilities, verifies against ntl_classlm_reference.json,
and outputs calibrated 4-class probabilities.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

CLM_GPT4_LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]
MAX_REF_TOKENS = 288
VOCAB_CHUNK = 512
MIN_TEXT_TOKENS = 16


def _log(*args) -> None:
    print(f"[clm_gpt4 {time.strftime('%H:%M:%S')}]", *args, flush=True)


def extract_clm_tag_features(lp: np.ndarray) -> np.ndarray:
    """Convert per-token log-probs (4, T) into 54 tag-difference features."""
    lp_arr = np.asarray(lp, dtype=np.float64)
    if lp_arr.ndim != 2 or lp_arr.shape[0] != 4 or lp_arr.shape[1] < 1:
        raise ValueError(f"Expected lp shape (4, T>=1), got {lp_arr.shape}")
    centered = lp_arr - lp_arr.mean(axis=0, keepdims=True)
    n_tok = centered.shape[1]
    best = centered.argmax(axis=0)
    feats: list[float] = []
    for c in range(4):
        d = centered[c]
        q = np.percentile(d, [10, 25, 50, 75, 90])
        feats.extend([
            float(d.mean()),
            float(d.std()),
            float(q[0]),
            float(q[1]),
            float(q[2]),
            float(q[3]),
            float(q[4]),
            float(d[:16].mean()),
            float(d[:32].mean()),
            float(d[:64].mean()),
            float(d[n_tok // 2 :].mean()),
            float((best == c).mean()),
        ])
    for a_idx, b_idx in itertools.combinations(range(4), 2):
        diff = lp_arr[a_idx] - lp_arr[b_idx]
        feats.append(float(diff.mean() / (diff.std() / np.sqrt(n_tok) + 1e-6)))
    return np.asarray(feats, dtype=np.float64)


def clm_head_proba(x_feats: np.ndarray, head_spec: dict) -> np.ndarray:
    """Apply standardized multinomial logistic head from ntl_classlm_head.json."""
    x = np.asarray(x_feats, dtype=np.float64)
    mean = np.asarray(head_spec["mean"], dtype=np.float64)
    scale = np.asarray(head_spec["scale"], dtype=np.float64)
    coef = np.asarray(head_spec["coef"], dtype=np.float64)
    intercept = np.asarray(head_spec["intercept"], dtype=np.float64)
    z = ((x - mean) / scale) @ coef.T + intercept
    return softmax(z, axis=1)


def apply_clm_gpt4_update(
    probs: np.ndarray,
    labels: list[str],
    row_indices: np.ndarray,
    clm_probs: np.ndarray,
    clm_weight: float = 0.60,
    max_changed_share: float = 0.25,
) -> tuple[np.ndarray, int, float]:
    """Mass-preserving within-GPT4 log-prob fusion guarded by max_changed_share."""
    p = np.asarray(probs, dtype=np.float64)
    rows = np.asarray(row_indices, dtype=np.int64)
    cp = np.asarray(clm_probs, dtype=np.float64)
    if len(rows) == 0:
        return p.copy(), 0, 0.0
    if cp.shape != (len(rows), 4) or not np.isfinite(cp).all():
        raise ValueError(f"Invalid clm_probs shape/values: {cp.shape}")

    l2i = {lbl: i for i, lbl in enumerate(labels)}
    gpt_idx = np.array([l2i[lbl] for lbl in CLM_GPT4_LABELS], dtype=np.int64)

    log_p = np.log(np.clip(p, 1e-15, 1.0))
    fam_lp = log_p[np.ix_(rows, gpt_idx)]
    fam_mass = logsumexp(fam_lp, axis=1, keepdims=True)
    within_old = fam_lp - fam_mass
    within_new = within_old + float(clm_weight) * np.log(np.clip(cp, 1e-9, 1.0))
    within_new = within_new - logsumexp(within_new, axis=1, keepdims=True)

    out_lp = log_p.copy()
    out_lp[np.ix_(rows, gpt_idx)] = fam_mass + within_new
    q = softmax(out_lp, axis=1)

    changed = int((q[rows].argmax(axis=1) != p[rows].argmax(axis=1)).sum())
    changed_share = float(changed / max(1, len(rows)))
    if len(rows) >= 8 and changed_share > float(max_changed_share):
        raise RuntimeError(
            f"Class-LM GPT4 changed {changed}/{len(rows)} ({changed_share:.1%}) > max {max_changed_share:.1%}"
        )
    return q, changed, changed_share


def _load_clm_model(base_dir: str, dtype, device: str):
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(base_dir, local_files_only=True)
    n_layers = int(getattr(cfg, "num_hidden_layers", 0))
    if n_layers != 36:
        raise ValueError(f"Expected Qwen3-4B-Base (36 layers) at {base_dir}, got {n_layers} layers")
    ver = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
    dtype_kw = "dtype" if ver >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        base_dir,
        **{dtype_kw: dtype},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
        device_map={"": device},
    )
    model.eval()
    model.config.use_cache = False
    return model


def _merge_clm_lora(model, adapter_path: str, scale: float) -> int:
    import torch
    from safetensors.torch import load_file

    sd = load_file(adapter_path)
    mods = dict(model.named_modules())
    names = sorted({k.rsplit(".", 1)[0] for k in sd})
    with torch.no_grad():
        for name in names:
            lin = mods[name]
            dev = lin.weight.device
            a_mat = sd[name + ".lora_A"].to(dev, torch.float32)
            b_mat = sd[name + ".lora_B"].to(dev, torch.float32)
            if a_mat.shape != (a_mat.shape[0], lin.in_features) or b_mat.shape != (lin.out_features, a_mat.shape[0]):
                raise ValueError(f"CLM LoRA shape mismatch at {name}")
            w = lin.weight.data.float()
            w.add_(b_mat @ a_mat, alpha=scale)
            lin.weight.data.copy_(w.to(lin.weight.dtype))
            del w
    return len(names)


def _token_lp_batch(model, items: list[tuple[list[int], int]], pad_id: int, device: str) -> list[np.ndarray]:
    import torch

    max_len = max(len(ids) for ids, _ in items)
    n = len(items)
    x = torch.full((n, max_len), pad_id, dtype=torch.long)
    att = torch.zeros((n, max_len), dtype=torch.long)
    lab = torch.full((n, max_len), -100, dtype=torch.long)
    for r, (ids, h) in enumerate(items):
        x[r, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        att[r, : len(ids)] = 1
        lab[r, h : len(ids)] = torch.tensor(ids[h:], dtype=torch.long)
    x, att, lab = x.to(device), att.to(device), lab.to(device)
    with torch.no_grad():
        hidden = model.model(input_ids=x, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
        tgt = lab[:, 1:]
        mask = tgt != -100
        rows = mask.nonzero(as_tuple=False)[:, 0]
        hs, tg = hidden[mask], tgt[mask]
        wt = model.lm_head.weight
        parts = []
        for a in range(0, len(tg), VOCAB_CHUNK):
            lp_chunk = torch.log_softmax((hs[a : a + VOCAB_CHUNK] @ wt.t()).float(), dim=-1)
            parts.append(lp_chunk.gather(-1, tg[a : a + VOCAB_CHUNK, None])[:, 0])
        vals = torch.cat(parts).cpu().numpy()
        rows_np = rows.cpu().numpy()
    return [vals[rows_np == r] for r in range(n)]


def _token_lp_oom_safe(model, items: list[tuple[list[int], int]], pad_id: int, device: str) -> list[np.ndarray]:
    import torch

    try:
        return _token_lp_batch(model, items, pad_id, device)
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1:
            raise
        torch.cuda.empty_cache()
        half = len(items) // 2
        return _token_lp_oom_safe(model, items[:half], pad_id, device) + _token_lp_oom_safe(
            model, items[half:], pad_id, device
        )


def _read_all_4tags(model, tok_ids: list[list[int]], enc_fn, pad_id: int, device: str, batch_size: int) -> list[np.ndarray | None]:
    n = len(tok_ids)
    out: list[list[np.ndarray | None]] = [[None] * 4 for _ in range(n)]
    jobs = sorted(
        [(i, c) for i in range(n) for c in range(4) if len(tok_ids[i]) >= MIN_TEXT_TOKENS],
        key=lambda j: (-len(tok_ids[j[0]]), j[0], j[1]),
    )
    done = 0
    next_mark = 0.25
    for start in range(0, len(jobs), batch_size):
        batch_jobs = jobs[start : start + batch_size]
        vals = _token_lp_oom_safe(model, [enc_fn(tok_ids[i], c) for i, c in batch_jobs], pad_id, device)
        for (i, c), v in zip(batch_jobs, vals):
            if len(v) != len(tok_ids[i]):
                raise RuntimeError(f"CLM token length mismatch: got {len(v)} vs {len(tok_ids[i])}")
            out[i][c] = v
        done += len(batch_jobs)
        if jobs and (done / len(jobs)) >= next_mark:
            _log(f"{done}/{len(jobs)} tag-sequences scored")
            next_mark += 0.25
    res: list[np.ndarray | None] = []
    for i in range(n):
        if any(v is None for v in out[i]):
            res.append(None)
            continue
        lp = np.stack(out[i]).astype(np.float64)
        res.append(lp if np.isfinite(lp).all() else None)
    return res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Class-Tagged LM GPT-4 reader on routed texts")
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--assets-dir", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--query-csv", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-ref", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    args = parse_args(argv)
    t_start = time.time()

    import torch
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    assets = Path(args.assets_dir)
    head_spec = json.loads((assets / "ntl_classlm_head.json").read_text(encoding="utf-8"))
    if (
        head_spec.get("format") != "ntl-classlm-head-1"
        or head_spec.get("classes") != CLM_GPT4_LABELS
        or head_spec.get("prefix") != "Model: {c}\n"
        or int(head_spec.get("max_text_tokens", 0)) != MAX_REF_TOKENS
    ):
        raise ValueError("Unexpected ntl_classlm_head.json format or classes")

    tok = AutoTokenizer.from_pretrained(args.base_dir, local_files_only=True)
    pad_id = tok.pad_token_id or 0
    prefix_map = {c: tok(head_spec["prefix"].format(c=c), add_special_tokens=False).input_ids for c in CLM_GPT4_LABELS}
    if [prefix_map[c] for c in CLM_GPT4_LABELS] != head_spec["prefix_ids"]:
        raise RuntimeError("Class-LM prefix token IDs differ from ntl_classlm_head.json")

    def enc_fn(ids: list[int], c_idx: int) -> tuple[list[int], int]:
        pref = prefix_map[CLM_GPT4_LABELS[c_idx]]
        return pref + ids, len(pref)

    def tokenize_texts(texts: list[str]) -> list[list[int]]:
        return [tok(str(t), add_special_tokens=False).input_ids for t in texts]

    ref_spec = json.loads((assets / "ntl_classlm_reference.json").read_text(encoding="utf-8"))
    tr_df = pd.read_csv(args.train_csv, dtype={"id": str}).set_index("id")
    ref_ids = [ids[:MAX_REF_TOKENS] for ids in tokenize_texts(tr_df.loc[ref_spec["ids"], "text"].tolist())]
    if ref_ids != ref_spec["tok_ids"]:
        raise RuntimeError("Class-LM reference token IDs differ from stored values")

    t0 = time.time()
    model = _load_clm_model(args.base_dir, torch.float16, args.device)
    n_lora = _merge_clm_lora(model, str(assets / "ntl_classlm_adapter.safetensors"), float(head_spec["lora_scale"]))
    if n_lora != int(head_spec["lora_modules"]):
        raise RuntimeError(f"Expected {head_spec['lora_modules']} LoRA modules, merged {n_lora}")
    _log(f"Loaded Qwen3-4B fp16 on {args.device} + merged {n_lora} LoRA modules in {time.time() - t0:.1f}s")

    if not args.no_ref:
        ref_lps = _read_all_4tags(model, ref_ids, enc_fn, pad_id, args.device, args.batch_size)
        if any(v is None for v in ref_lps):
            raise RuntimeError("Non-finite Class-LM reference readings")
        x_ref = np.array([extract_clm_tag_features(v) for v in ref_lps])
        p_ref = clm_head_proba(x_ref, head_spec)
        max_dp = float(np.abs(p_ref - np.asarray(ref_spec["p"])).max())
        eq_arg = int((p_ref.argmax(axis=1) == np.asarray(ref_spec["p"]).argmax(axis=1)).sum())
        _log(f"Reference verified: rows={len(ref_lps)} max_dp={max_dp:.5f} (tol={ref_spec['tol_p']}) argmax_eq={eq_arg}/{len(ref_lps)}")
        if max_dp > float(ref_spec["tol_p"]) or eq_arg < len(ref_lps):
            raise RuntimeError(f"Class-LM reference drift: max_dp={max_dp:.5f}, eq={eq_arg}/{len(ref_lps)}")

    q_df = pd.read_csv(args.query_csv, dtype={"id": str})
    q_df["text"] = q_df["text"].fillna("").astype(str)
    q_tok_ids = tokenize_texts(q_df["text"].tolist())
    n_tok = np.array([len(x) for x in q_tok_ids], dtype=np.int32)

    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    t1 = time.time()
    lps = _read_all_4tags(model, q_tok_ids, enc_fn, pad_id, args.device, args.batch_size)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.time() - t1

    ok = np.array([v is not None for v in lps], dtype=bool)
    p_full = np.full((len(q_df), 4), np.nan, dtype=np.float64)
    if ok.any():
        x_full = np.array([extract_clm_tag_features(v) for v in lps if v is not None])
        p_full[ok] = clm_head_proba(x_full, head_spec)
    p_prefix = p_full.copy()
    long_rows = np.flatnonzero(ok & (n_tok > MAX_REF_TOKENS))
    if len(long_rows):
        x_pref = np.array([extract_clm_tag_features(lps[i][:, :MAX_REF_TOKENS]) for i in long_rows])
        p_prefix[long_rows] = clm_head_proba(x_pref, head_spec)

    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        ids=q_df["id"].astype(str).to_numpy(dtype="U"),
        ok=ok,
        ntok=n_tok,
        p=p_prefix.astype(np.float32),
        p_full=p_full.astype(np.float32),
        seconds=np.array([float(time.time() - t_start)], dtype=np.float64),
    )
    _log(f"Saved {out_path} ok={int(ok.sum())}/{len(q_df)} read_s={elapsed:.1f}s total_s={time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
