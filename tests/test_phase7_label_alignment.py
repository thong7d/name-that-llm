"""Tests for Phase 7.0 external model label alignment and canary checks."""

import numpy as np
import pytest

from src.config import load_config
from src.inference.label_alignment import align_probs_to_labels, verify_canary_alignment


def test_align_alphabetical_to_competition_yaml_order() -> None:
    dst_labels = load_config()["labels"]
    src_labels = sorted(dst_labels)
    assert src_labels != dst_labels
    # Verify the exact Phase 6 bug: 0/18 indices matched before alignment
    assert sum(a == b for a, b in zip(src_labels, dst_labels)) == 0

    # Construct one-hot predictions in alphabetical order for every class
    n = len(src_labels)
    eye_src = np.eye(n, dtype=np.float32)
    aligned = align_probs_to_labels(eye_src, src_labels, dst_labels)

    for i, lbl in enumerate(src_labels):
        pred_lbl = dst_labels[int(np.argmax(aligned[i]))]
        assert pred_lbl == lbl


def test_canary_catches_unaligned_and_accepts_aligned() -> None:
    dst_labels = load_config()["labels"]
    src_labels = sorted(dst_labels)
    # Perfect predictions in alphabetical order
    probs_alpha = np.eye(len(src_labels), dtype=np.float32)
    true_labels = list(src_labels)

    # Unaligned against dst_labels -> 0% accuracy -> must fail
    with pytest.raises(ValueError, match="Canary alignment check FAILED"):
        verify_canary_alignment(probs_alpha, true_labels, dst_labels, min_acc=0.30, name="unaligned_test")

    # Aligned -> 100% accuracy -> must pass
    probs_aligned = align_probs_to_labels(probs_alpha, src_labels, dst_labels)
    acc = verify_canary_alignment(probs_aligned, true_labels, dst_labels, min_acc=0.30, name="aligned_test")
    assert acc == 1.0


def test_align_rejects_mismatched_label_sets() -> None:
    dst_labels = load_config()["labels"]
    bad_src = list(dst_labels[:-1]) + ["unknown-model"]
    with pytest.raises(ValueError, match="Label set mismatch"):
        align_probs_to_labels(np.ones((2, len(dst_labels))), bad_src, dst_labels)
