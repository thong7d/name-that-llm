"""Strict, collision-safe Kaggle input path resolvers for multi-model inference pipelines."""

from __future__ import annotations

from pathlib import Path


def _norm_path(p: Path) -> str:
    return str(p).replace("\\", "/").lower()


def locate_base_model_dir(
    input_root: Path,
    *keywords: str,
    exclude_keywords: tuple[str, ...] = (),
) -> Path:
    """Locate a base model directory containing config.json with POSIX-normalized substring checks."""
    for p in sorted(input_root.rglob("config.json")):
        s = _norm_path(p)
        if "fold_" in s or (p.parent / "adapter_config.json").exists():
            continue
        if all(kw.lower() in s for kw in keywords) and not any(ex.lower() in s for ex in exclude_keywords):
            return p.parent
    raise FileNotFoundError(
        f"Could not locate base model config.json matching {keywords} (exclude={exclude_keywords}) under {input_root}"
    )


def locate_qwen27b_assets(input_root: Path) -> tuple[Path, Path, list[Path], Path] | None:
    """Locate (adapter_dir, reference_dir, shard_paths[4], wheels_root) strictly for Qwen3.8-27B NF4."""
    adapter_matches = [
        p.parent
        for p in sorted(input_root.rglob("adapter_config.json"))
        if "e162_adapter" in _norm_path(p) and (p.parent / "adapter_model.safetensors").exists()
    ]
    ref_matches = [
        p.parent
        for p in sorted(input_root.rglob("config.json"))
        if "qwen38-27b-nf4" in _norm_path(p) and "adapter" not in _norm_path(p)
    ]
    shard_paths: list[Path] = []
    for idx in range(1, 5):
        sm = sorted(input_root.rglob(f"model-{idx:05d}-of-00004.safetensors"))
        # Strictly match 27b-nf4-shard* so coexisting mistral-small-24b-base-2501-nf4 shards are NEVER picked
        sm = [p for p in sm if "27b-nf4-shard" in _norm_path(p) and "mistral" not in _norm_path(p)]
        if sm:
            shard_paths.append(sm[0])
    wheel_dirs = sorted(input_root.rglob("qwen38-offline-linux"))
    if not adapter_matches or not ref_matches or len(shard_paths) != 4 or not wheel_dirs:
        return None
    return adapter_matches[0], ref_matches[0], shard_paths, wheel_dirs[0].parent.parent
