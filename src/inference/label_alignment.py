"""Label-order alignment and runtime canary verification for external models."""

from __future__ import annotations

import numpy as np


def align_probs_to_labels(
    probs: np.ndarray,
    src_labels: list[str],
    dst_labels: list[str],
) -> np.ndarray:
    """Reorder columns of a (N, C) probability/logit matrix from src_labels to dst_labels."""
    arr = np.asarray(probs)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability matrix, got shape {arr.shape}")
    if arr.shape[1] != len(src_labels):
        raise ValueError(f"Column count {arr.shape[1]} != len(src_labels) {len(src_labels)}")
    if len(set(src_labels)) != len(src_labels):
        raise ValueError(f"Duplicate labels in src_labels: {src_labels}")
    if len(set(dst_labels)) != len(dst_labels):
        raise ValueError(f"Duplicate labels in dst_labels: {dst_labels}")
    if set(src_labels) != set(dst_labels):
        missing = sorted(set(dst_labels) - set(src_labels))
        extra = sorted(set(src_labels) - set(dst_labels))
        raise ValueError(f"Label set mismatch: missing={missing}, extra={extra}")

    src_to_idx = {lbl: i for i, lbl in enumerate(src_labels)}
    perm = [src_to_idx[lbl] for lbl in dst_labels]
    return np.ascontiguousarray(arr[:, perm])


def verify_canary_alignment(
    probs: np.ndarray,
    true_labels: list[str],
    target_labels: list[str],
    min_acc: float = 0.30,
    name: str = "external",
) -> float:
    """Verify aligned predictions achieve sane accuracy on labeled canary rows before blending."""
    arr = np.asarray(probs)
    if arr.ndim != 2 or arr.shape[1] != len(target_labels):
        raise ValueError(f"[{name}] Invalid canary probs shape {arr.shape} for {len(target_labels)} classes")
    if len(true_labels) != arr.shape[0] or len(true_labels) == 0:
        raise ValueError(f"[{name}] Canary row count mismatch: {arr.shape[0]} vs {len(true_labels)}")

    pred_labels = [target_labels[int(i)] for i in np.argmax(arr, axis=1)]
    acc = float(np.mean([p == t for p, t in zip(pred_labels, true_labels)]))
    if acc < min_acc:
        raise ValueError(
            f"[{name}] Canary alignment check FAILED: acc={acc:.4f} < {min_acc:.4f} "
            f"(first 3 pred={pred_labels[:3]} vs true={list(true_labels[:3])})"
        )
    return acc
