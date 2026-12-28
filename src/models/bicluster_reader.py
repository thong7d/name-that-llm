"""Bi-Cluster Bidirectional Joint Reader for prompt-grouped passages (CC0 weights in stupidxie/ntl-v24-assets).

Reads up to 4 passages answering the same inferred prompt in a single sequence with bidirectional (non-causal)
attention, per-layer LayerNorm over <eos> and passage-mean representations, and dual heads (plain + cluster-centered).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Callable

import numpy as np

_ORIG_SDPA = None
_TLS = threading.local()


def _sdpa_bidirectional(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    mask = getattr(_TLS, "mask", None)
    if mask is not None:
        _TLS.calls = getattr(_TLS, "calls", 0) + 1
        return _ORIG_SDPA(query, key, value, attn_mask=mask.to(query.device), dropout_p=0.0, is_causal=False, **kw)
    return _ORIG_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)


def install_bidirectional_sdpa() -> None:
    global _ORIG_SDPA
    import torch
    import torch.nn.functional as F

    if _ORIG_SDPA is None:
        _ORIG_SDPA = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _sdpa_bidirectional
    torch.nn.functional.scaled_dot_product_attention = _sdpa_bidirectional


def uninstall_bidirectional_sdpa() -> None:
    import torch
    import torch.nn.functional as F

    if _ORIG_SDPA is not None:
        F.scaled_dot_product_attention = _ORIG_SDPA
        torch.nn.functional.scaled_dot_product_attention = _ORIG_SDPA


def log_softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def make_clusters(
    groups: np.ndarray,
    n_tok: list[int],
    max_k: int = 4,
    max_tokens: int = 1900,
    overhead: int = 12,
) -> list[list[int]]:
    """Split each prompt group into clusters of <= max_k passages and <= max_tokens tokens."""
    out: list[list[int]] = []
    order = np.argsort(groups, kind="stable")
    g_sorted = np.asarray(groups)[order]
    start = 0
    for end in list(np.flatnonzero(np.diff(g_sorted)) + 1) + [len(order)]:
        idx = order[start:end].tolist()
        start = end
        n_parts = max(1, -(-len(idx) // max_k))
        parts = [idx[i::n_parts] for i in range(n_parts)] if n_parts > 1 else [idx]
        for part in parts:
            cur: list[int] = []
            cur_tok = 0
            for i in sorted(part):
                t = n_tok[i] + overhead
                if cur and cur_tok + t > max_tokens:
                    out.append(cur)
                    cur, cur_tok = [], 0
                cur.append(i)
                cur_tok += t
            if cur:
                out.append(cur)
    return out


def build_cluster(cfg: dict, tok_ids: list[list[int]]) -> tuple[list[int], list[tuple[int, int, int]]]:
    """Assemble token ids for one cluster and per-passage (start, end, eos_idx) spans."""
    ids = list(cfg["header_ids"])
    spans: list[tuple[int, int, int]] = []
    for j, p in enumerate(tok_ids):
        ids += cfg["open_ids_list"][j]
        s = len(ids)
        ids += p
        e = len(ids)
        ids += cfg["close_ids"]
        spans.append((s, e, len(ids) - 1))
    return ids, spans


def make_packs(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Greedy bin-packing of cluster indices (longest first) up to max_tokens."""
    order = np.argsort(-np.asarray(lengths), kind="stable")
    packs: list[list[int]] = []
    cur: list[int] = []
    cur_tok = 0
    for c in order:
        ci = int(c)
        if cur and cur_tok + lengths[ci] > max_tokens:
            packs.append(cur)
            cur, cur_tok = [], 0
        cur.append(ci)
        cur_tok += lengths[ci]
    if cur:
        packs.append(cur)
    return packs


def split_long_answers(seqs: list[list[int]], capacity: int) -> tuple[list[list[int]], dict[int, list[int]]]:
    """Preserve full long passages by chunking tails into contiguous windows."""
    if capacity <= 0:
        raise ValueError(f"capacity must be > 0, got {capacity}")
    enc = [tokens[:capacity] for tokens in seqs]
    tails: dict[int, list[int]] = {}
    for i, tokens in enumerate(seqs):
        if len(tokens) <= capacity:
            continue
        tails[i] = [i]
        for j in range(capacity, len(tokens), capacity):
            tails[i].append(len(enc))
            enc.append(tokens[j : j + capacity])
    return enc, tails


def _layers_of(model):
    return model.layers if hasattr(model, "layers") else model.model.layers


def fast_copy_dir(src: str, dst: str, log: Callable = print, threads: int = 8, chunk: int = 256 << 20) -> str:
    """Parallel multi-reader copy from throttled Kaggle FUSE mount to local /tmp NVMe."""
    os.makedirs(dst, exist_ok=True)
    files = [f for f in sorted(os.listdir(src)) if os.path.isfile(os.path.join(src, f))]
    total = sum(os.path.getsize(os.path.join(src, f)) for f in files)
    t0 = time.time()

    if hasattr(os, "pread") and hasattr(os, "pwrite"):
        jobs = []
        for f in files:
            a, b = os.path.join(src, f), os.path.join(dst, f)
            n = os.path.getsize(a)
            with open(b, "wb") as fh:
                fh.truncate(n)
            jobs += [(a, b, off, min(chunk, n - off)) for off in range(0, n, chunk)]

        def _work(job):
            a, b, off, n = job
            fi, fo = os.open(a, os.O_RDONLY), os.open(b, os.O_WRONLY)
            try:
                pos = off
                while pos < off + n:
                    buf = os.pread(fi, min(16 << 20, off + n - pos), pos)
                    if not buf:
                        raise OSError(f"Short read of {a} at {pos}")
                    view = memoryview(buf)
                    while len(view):
                        n_written = os.pwrite(fo, view, pos)
                        if n_written <= 0:
                            raise OSError(f"Short write while staging {b}")
                        pos += n_written
                        view = view[n_written:]
            finally:
                os.close(fi)
                os.close(fo)

        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(_work, jobs))
    else:
        with ThreadPoolExecutor(max_workers=min(threads, max(1, len(files)))) as pool:
            list(pool.map(lambda f: shutil.copyfile(os.path.join(src, f), os.path.join(dst, f)), files))

    for f in files:
        if os.path.getsize(os.path.join(dst, f)) != os.path.getsize(os.path.join(src, f)):
            raise OSError(f"Size mismatch after fast_copy_dir for {f}")
    dt = max(time.time() - t0, 1e-6)
    log(f"  bicl fast_copy: {total / 2**30:.1f} GiB in {dt:.0f}s ({total / 2**20 / dt:.0f} MB/s, {threads} threads)")
    return dst


def load_base_fp16_two_gpu(path: str, log: Callable = print):
    """Load fp16 base LLM split across 2 GPUs with embed_tokens moved to CPU to save VRAM."""
    import torch
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module, remove_hook_from_module
    from transformers import AutoConfig, AutoModel

    nl = AutoConfig.from_pretrained(path, local_files_only=True).num_hidden_layers
    n_gpu = torch.cuda.device_count()
    if n_gpu >= 2:
        def _load(n0: int):
            dmap = {"embed_tokens": 0, "rotary_emb": 0, "embed_dropout": 0, "norm": 1}
            dmap.update({f"layers.{i}": (0 if i < n0 else 1) for i in range(nl)})
            return AutoModel.from_pretrained(
                path, dtype=torch.float16, device_map=dmap, low_cpu_mem_usage=True, local_files_only=True
            )

        try:
            model, moved = _load(nl // 2), None
        except RuntimeError as exc:
            log("  bicl base: half split OOM while loading, retrying with one layer fewer on GPU 0:", repr(exc)[:120])
            gc.collect()
            torch.cuda.empty_cache()
            model, moved = _load(nl // 2 - 1), nl // 2 - 1
        remove_hook_from_module(model.embed_tokens)
        model.embed_tokens.to("cpu")
        torch.cuda.empty_cache()
        if moved is not None:
            layer = _layers_of(model)[moved]
            remove_hook_from_module(layer, recurse=True)
            layer.to("cuda:0")
            add_hook_to_module(layer, AlignDevicesHook(execution_device=torch.device("cuda:0"), place_submodules=True))
            torch.cuda.empty_cache()
    else:
        model = AutoModel.from_pretrained(
            path, dtype=torch.float16, device_map={"": 0 if n_gpu else "cpu"}, local_files_only=True
        )
        if n_gpu:
            model.embed_tokens.to("cpu")
    model.eval()
    log(
        "  bicl base fp16",
        type(model).__name__,
        "layers",
        nl,
        "gpu GiB",
        [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(n_gpu)],
    )
    return model


def load_base_4bit_two_gpu(path: str, log: Callable = print, gpu0_layers: int | None = None):
    """Load NF4 base LLM (pre-quantized or on-the-fly, flat or nested language_model like Gemma-4) across 2 GPUs."""
    import torch
    from transformers import AutoConfig, AutoModel, BitsAndBytesConfig

    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else (cfg.text_config if hasattr(cfg, "text_config") else cfg)
    nl = tc.num_hidden_layers
    nested = tc is not cfg
    q = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )
    n_gpu = torch.cuda.device_count()
    last = 1 if n_gpu >= 2 else (0 if n_gpu else "cpu")
    first = 0 if n_gpu else "cpu"
    n0 = int(gpu0_layers) if (gpu0_layers is not None and int(gpu0_layers) > 0) else (nl // 2)

    with torch.device("meta"):
        skeleton = AutoModel.from_config(cfg)
    text = skeleton.language_model if nested else skeleton
    pre = "language_model." if nested else ""
    dmap = {name: last for name, _ in skeleton.named_children() if name != "language_model"} if nested else {}
    for name, _ in text.named_children():
        if name != "layers":
            dmap[pre + name] = last if name == "norm" else first
    dmap.update({f"{pre}layers.{i}": (first if i < n0 else last) for i in range(nl)})
    del skeleton, text

    saved = getattr(cfg, "quantization_config", None)
    if saved:
        saved_dict = dict(saved if isinstance(saved, dict) else saved.to_dict())
        saved_dict["bnb_4bit_compute_dtype"] = "float16"
        cfg.quantization_config = saved_dict

    load_kwargs = {} if saved else {"quantization_config": q}
    model, info = AutoModel.from_pretrained(
        path,
        config=cfg,
        device_map=dmap,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        output_loading_info=True,
        **load_kwargs,
    )
    missing = [k for k in info.get("missing_keys", []) if not nested or "language_model" in k]
    if missing:
        raise RuntimeError(f"{len(missing)} weights missing from {path}: {missing[:3]}")
    if nested:
        for name, _ in list(model.named_children()):
            if name != "language_model":
                setattr(model, name, None)
        model = model.language_model
        gc.collect()
        torch.cuda.empty_cache()

    model.eval()
    log(
        "  bicl base NF4",
        type(model).__name__,
        "layers",
        nl,
        f"prequant={bool(saved)}",
        "gpu GiB",
        [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(n_gpu)],
    )
    return model


def merge_lora_fp16(model, adapter_file: str, scale: float) -> int:
    import torch
    from safetensors.torch import load_file

    sd = load_file(adapter_file)
    mods = dict(model.named_modules())
    n = 0
    for k in sorted(sd):
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
        if name not in mods and ("model." + name) in mods:
            name = "model." + name
        w = mods[name].weight
        a_mat, b_mat = sd[k], sd[k.replace(".lora_A.", ".lora_B.")]
        try:
            d = (b_mat.to(w.device, torch.float32) @ a_mat.to(w.device, torch.float32)) * scale
            w.data.add_(d.to(w.dtype))
        except RuntimeError:
            torch.cuda.empty_cache()
            d = ((b_mat.float() @ a_mat.float()) * scale).to(w.dtype)
            w.data.add_(d.to(w.device))
        del d
        n += 1
    torch.cuda.empty_cache()
    return n


def attach_lora_runtime(model, adapter_file: str, scale: float) -> int:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    sd = load_file(adapter_file)
    mods = dict(model.named_modules())
    lora_dtype = torch.float32 if "gemma" in type(model).__name__.lower() else torch.float16
    n = 0
    for k in sorted(sd):
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
        if name not in mods and ("model." + name) in mods:
            name = "model." + name
        mod = mods[name]
        dev = next(mod.parameters()).device
        a_mat = sd[k].to(dev, lora_dtype)
        b_mat = sd[k.replace(".lora_A.", ".lora_B.")].to(dev, lora_dtype)

        def hook(_m, args, out, a_m=a_mat, b_m=b_mat):
            x = args[0]
            return out + (F.linear(F.linear(x.to(a_m.dtype), a_m), b_m).to(out.dtype) * scale)

        mod.register_forward_hook(hook)
        n += 1
    return n


class BiClusterReader:
    def __init__(self, model, cfg: dict, heads: dict):
        import torch

        self.model = model
        self.cfg = cfg
        # Gemma hidden states overflow float16; carry activations in float32 while weights multiply in float16.
        self.stream = torch.float32 if "gemma" in type(model).__name__.lower() else model.dtype
        self.layers = list(cfg["layers"])
        layers = _layers_of(model)
        self.n_layers = len(layers)
        self.dev = next(layers[0].parameters()).device
        self.hooks = [layers[li - 1].register_forward_hook(self._hook(li)) for li in self.layers[:-1]]

        devs = [next(l.parameters()).device for l in layers]
        split = next((i for i, d in enumerate(devs) if d != devs[0]), None)
        self.gates = (threading.Semaphore(1), threading.Semaphore(1)) if split is not None else None
        if self.gates:
            self.hooks.append(layers[0].register_forward_pre_hook(self._gate(0)))
            self.hooks.append(layers[split].register_forward_pre_hook(self._gate(1)))

        last = model.norm if self.layers[-1] == len(layers) else layers[self.layers[-1] - 1]
        self.hooks.append(last.register_forward_hook(self._hook(self.layers[-1])))
        nl = len(self.layers)
        self.eos_norm = [(heads[f"eos_norms.{i}.weight"].float(), heads[f"eos_norms.{i}.bias"].float()) for i in range(nl)]
        self.mean_norm = [(heads[f"mean_norms.{i}.weight"].float(), heads[f"mean_norms.{i}.bias"].float()) for i in range(nl)]

    def close(self) -> None:
        for h in self.hooks:
            h.remove()

    def _gate(self, k: int):
        def fn(_mod, _args):
            self.gates[k].acquire()
            if k == 1:
                self.gates[0].release()
            _TLS.held = k

        return fn

    def _hook(self, key: int):
        import torch

        def fn(_mod, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            h = h[0].float()
            eos = torch.stack([h[e] for (_, _, e) in _TLS.spans])
            mean = torch.stack([h[s:t].mean(0) for (s, t, _) in _TLS.spans])
            _TLS.cap[key] = (eos.cpu(), mean.cpu())

        return fn

    def read_pack(self, clusters_tok: list[list[list[int]]]) -> tuple[np.ndarray, int]:
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            ids: list[int] = []
            pos: list[int] = []
            spans: list[tuple[int, int, int]] = []
            bounds: list[tuple[int, int]] = []
            for tok_ids in clusters_tok:
                c_ids, c_spans = build_cluster(self.cfg, tok_ids)
                off = len(ids)
                bounds.append((off, off + len(c_ids)))
                spans += [(s + off, e + off, x + off) for (s, e, x) in c_spans]
                ids += c_ids
                pos += list(range(len(c_ids)))
            seq_len = len(ids)
            mask = torch.zeros(seq_len, seq_len, dtype=torch.bool)
            for a, b in bounds:
                mask[a:b, a:b] = True
            _TLS.spans, _TLS.cap, _TLS.held = spans, {}, None
            cap = _TLS.cap
            emb = self.model.embed_tokens(torch.tensor([ids], device=self.model.embed_tokens.weight.device))
            _TLS.calls = 0
            _TLS.mask = mask[None, None]
            try:
                self.model(
                    inputs_embeds=emb.to(self.dev, self.stream),
                    position_ids=torch.tensor([pos], device=self.dev),
                    use_cache=False,
                )
            finally:
                _TLS.mask = None
                if self.gates and _TLS.held is not None:
                    self.gates[_TLS.held].release()
                    _TLS.held = None
            if _TLS.calls < self.n_layers:
                raise RuntimeError(f"Bidirectional SDPA mask used {_TLS.calls} times for {self.n_layers} layers")
            scale = float(self.cfg.get("block_scale", 1.0))
            eos = [F.layer_norm(cap[k][0], cap[k][0].shape[-1:], *self.eos_norm[i]) for i, k in enumerate(self.layers)]
            mean = [F.layer_norm(cap[k][1], cap[k][1].shape[-1:], *self.mean_norm[i]) for i, k in enumerate(self.layers)]
            return (torch.cat(eos + mean, dim=-1) * scale).numpy(), seq_len


def predict_bicluster(
    name: str,
    model_path: str,
    ckpt_dir: str,
    target_labels: list[str],
    texts: list[str],
    groups: np.ndarray,
    temp: float = 1.0,
    quant_4bit: bool = False,
    max_k: int = 4,
    max_cluster_tokens: int = 1280,
    pack_tokens: int | None = None,
    gpu0_layers: int | None = None,
    precopy: bool = False,
    log: Callable = print,
) -> dict[str, np.ndarray | float]:
    """Run one Bi-Cluster reader and return target-label-aligned log-probabilities (plain, cent, multi)."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    t0 = time.time()
    ck = Path(ckpt_dir)
    meta = json.loads((ck / "meta.json").read_text(encoding="utf-8"))
    cfg = meta["cfg"]
    src_labels = meta["labels"]
    if set(src_labels) != set(target_labels):
        raise ValueError(f"BiCluster {name} labels mismatch: src={src_labels} vs target={target_labels}")
    perm = [src_labels.index(lbl) for lbl in target_labels]

    heads = load_file(str(ck / "heads.safetensors"))
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    eff_pack = pack_tokens if pack_tokens is not None else (2048 if quant_4bit else 1280)
    eff_max_k = min(int(max_k), len(cfg["open_ids_list"]))
    budget = min(max_cluster_tokens, eff_pack)
    overhead = max(len(x) for x in cfg["open_ids_list"][:eff_max_k]) + len(cfg["close_ids"])
    available = budget - len(cfg["header_ids"])
    enc, tails = split_long_answers(
        [tok(t, add_special_tokens=False, truncation=False).input_ids for t in texts],
        available - overhead,
    )
    n_tok = [len(e) for e in enc]
    clusters = make_clusters(groups, n_tok, max_k=eff_max_k, max_tokens=available, overhead=overhead)
    main_count = len(clusters)
    clusters += [[j] for j in range(len(texts), len(enc))]
    lengths = [len(cfg["header_ids"]) + sum(n_tok[i] + overhead for i in cl) for cl in clusters]
    packs = make_packs(lengths, eff_pack)

    local_stage: str | None = None
    if precopy:
        stage_root = "/tmp" if os.path.isdir("/tmp") else str(Path(ckpt_dir).parent)
        candidate = os.path.join(stage_root, f"bicl-base-{name}")
        try:
            need = sum(e.stat().st_size for e in os.scandir(model_path) if e.is_file())
            if shutil.disk_usage(stage_root).free < need + (2 << 30):
                raise OSError(f"Insufficient scratch on {stage_root} for {need / 2**30:.1f} GiB + 2 GiB")
            fast_copy_dir(model_path, candidate, log=log)
            local_stage = candidate
        except Exception as exc:
            log(f"  bicl {name}: precopy skipped ({repr(exc)[:140]}), loading directly from mount")
            shutil.rmtree(candidate, ignore_errors=True)
            local_stage = None

    install_bidirectional_sdpa()
    adapter_file = str(ck / "adapter" / "adapter_model.safetensors")
    load_from = local_stage or model_path
    try:
        if quant_4bit:
            model = load_base_4bit_two_gpu(load_from, log=log, gpu0_layers=gpu0_layers)
            n_merged = attach_lora_runtime(model, adapter_file, cfg["alpha"] / cfg["r"])
        else:
            model = load_base_fp16_two_gpu(load_from, log=log)
            n_merged = merge_lora_fp16(model, adapter_file, cfg["alpha"] / cfg["r"])
    finally:
        if local_stage:
            shutil.rmtree(local_stage, ignore_errors=True)

    log(
        f"  bicl {name}: {n_merged} LoRA pairs applied, {len(clusters)} clusters in {len(packs)} packs, "
        f"{sum(lengths)} tokens, load {time.time() - t0:.0f}s"
    )
    reader = BiClusterReader(model, cfg, heads)
    z_mat = np.full((len(enc), heads["plain.weight"].shape[1]), np.nan, np.float32)
    t1 = time.time()
    stat = {"tok": 0, "halved": 0, "packs": 0}
    workers = 2 if reader.gates else 1

    def _read(pack: list[int]):
        try:
            return [(pack,) + reader.read_pack([[enc[i] for i in clusters[c]] for c in pack])]
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or len(pack) == 1:
                raise
            gc.collect()
            torch.cuda.empty_cache()
            mid = len(pack) // 2
            return _read(pack[:mid]) + _read(pack[mid:])

    def _work(pack: list[int]) -> None:
        parts = _read(pack)
        for sub, z_out, seq_l in parts:
            z_mat[[i for c in sub for i in clusters[c]]] = z_out
            stat["tok"] += seq_l
        stat["halved"] += int(len(parts) > 1)
        stat["packs"] += 1
        if stat["packs"] % 100 == 1:
            tps = stat["tok"] / max(time.time() - t1, 1e-6)
            log(f"  bicl {name}: pack {stat['packs']}/{len(packs)}, {tps:.0f} tok/s, halved={stat['halved']}")

    try:
        if workers > 1:
            with ThreadPoolExecutor(workers) as pool:
                for fut in [pool.submit(_work, pack) for pack in packs]:
                    fut.result()
        else:
            for pack in packs:
                _work(pack)
    finally:
        reader.close()
        uninstall_bidirectional_sdpa()
        del reader, model
        gc.collect()
        torch.cuda.empty_cache()

    if not np.isfinite(z_mat).all():
        raise RuntimeError(f"Non-finite BiCluster features for {name}")
    for i, indices in tails.items():
        z_mat[i] = np.average(z_mat[indices], axis=0, weights=[n_tok[j] for j in indices])
    z_mat = z_mat[: len(texts)]
    clusters = clusters[:main_count]

    wp = heads["plain.weight"].float().numpy()[perm]
    bp = heads["plain.bias"].float().numpy()[perm]
    wc = heads["centered.weight"].float().numpy()[perm]
    bc = heads["centered.bias"].float().numpy()[perm]

    plain = log_softmax_np((z_mat @ wp.T + bp) / float(temp))
    zc = np.zeros_like(z_mat)
    multi = np.zeros(len(texts), dtype=bool)
    for cl in clusters:
        if len(cl) >= 2:
            d = z_mat[cl] - z_mat[cl].mean(axis=0, keepdims=True)
            if cfg.get("bessel_center"):
                d *= (len(cl) / (len(cl) - 1)) ** 0.5
            zc[cl] = d
            multi[cl] = True
    cent = log_softmax_np((zc @ wc.T + bc) / float(temp))
    elapsed = time.time() - t0
    log(f"  bicl {name}: {len(texts)} texts ({int(multi.sum())} in clusters>=2) done in {elapsed:.1f}s")
    return {
        "plain": plain.astype(np.float32),
        "cent": cent.astype(np.float32),
        "multi": multi,
        "labels": list(target_labels),
        "seconds": float(elapsed),
    }


def apply_bicluster_family_specialist(
    probs: np.ndarray,
    labels: list[str],
    family_labels: list[str],
    plain_lp: np.ndarray,
    cent_lp: np.ndarray,
    multi: np.ndarray,
    row_indices: np.ndarray,
    lam: float = 0.25,
    twin: float = 0.15,
) -> tuple[np.ndarray, int]:
    """Refine within-family distribution on routed rows using a Bi-Cluster specialist while preserving exact family mass."""
    from scipy.special import logsumexp, softmax

    p = np.asarray(probs, dtype=np.float64)
    rows = np.asarray(row_indices, dtype=np.int64)
    if len(rows) == 0 or lam <= 0.0:
        return p.copy(), 0

    l2i = {l: i for i, l in enumerate(labels)}
    fam_idx = np.array([l2i[l] for l in family_labels], dtype=np.int64)
    z = np.asarray(plain_lp, dtype=np.float64) + float(twin) * np.where(
        np.asarray(multi, dtype=bool)[:, None], np.asarray(cent_lp, dtype=np.float64), 0.0
    )
    z = log_softmax_np(z)

    log_p = np.log(np.clip(p, 1e-15, 1.0))
    fam_lp = log_p[np.ix_(rows, fam_idx)]
    fam_mass = logsumexp(fam_lp, axis=1, keepdims=True)
    within_old = fam_lp - fam_mass
    within_new = (1.0 - float(lam)) * within_old + float(lam) * z
    within_new = log_softmax_np(within_new)

    out_lp = log_p.copy()
    out_lp[np.ix_(rows, fam_idx)] = fam_mass + within_new
    if not np.isfinite(out_lp).all():
        raise RuntimeError("Non-finite values in apply_bicluster_family_specialist")
    q = softmax(out_lp, axis=1)
    changed = int((q.argmax(axis=1) != p.argmax(axis=1)).sum())
    return q, changed
