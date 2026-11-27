"""Dual-CV evaluation metrics (k=18 full and k=2 simulated test) + Error Audit."""

from typing import Any
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


def evaluate_oof_full(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute Balanced Accuracy across all OOF rows (k=18 passages/prompt)."""
    preds = np.argmax(probs, axis=1)
    return float(balanced_accuracy_score(y_true, preds))


def evaluate_oof_simulated_test(
    y_true: np.ndarray,
    prompt_ids: np.ndarray,
    probs: np.ndarray,
    k: int = 2,
    n_seeds: int = 100,
    base_seed: int = 42,
) -> tuple[float, float]:
    """Simulate hidden test prompt density (k~2 passages/prompt) across n_seeds."""
    preds = np.argmax(probs, axis=1)
    unique_prompts, inverse = np.unique(prompt_ids, return_inverse=True)
    prompt_indices = [np.where(inverse == i)[0] for i in range(len(unique_prompts))]

    scores = []
    for seed_offset in range(n_seeds):
        rng = np.random.default_rng(base_seed + seed_offset)
        sampled_idx = []
        for idx_group in prompt_indices:
            take = min(k, len(idx_group))
            chosen = rng.choice(idx_group, size=take, replace=False)
            sampled_idx.append(chosen)
        flat_idx = np.concatenate(sampled_idx)
        scores.append(balanced_accuracy_score(y_true[flat_idx], preds[flat_idx]))

    return float(np.mean(scores)), float(np.std(scores))


def generate_error_audit(
    y_true: np.ndarray,
    probs: np.ndarray,
    labels: list[str],
    label_to_lab: dict[str, str],
) -> dict[str, Any]:
    """Compute per-class recall, worst-3 classes, within-family error share, and top confusions."""
    preds = np.argmax(probs, axis=1)
    cm = confusion_matrix(y_true, preds, labels=list(range(len(labels))))
    row_sums = cm.sum(axis=1)
    recalls = np.divide(np.diag(cm), row_sums, out=np.zeros(len(labels)), where=row_sums > 0)

    class_recall = {labels[i]: float(recalls[i]) for i in range(len(labels))}
    worst_3 = sorted(class_recall.items(), key=lambda x: x[1])[:3]

    total_errors = int((y_true != preds).sum())
    within_family_errors = 0
    for yt, yp in zip(y_true, preds):
        if yt != yp and label_to_lab[labels[yt]] == label_to_lab[labels[yp]]:
            within_family_errors += 1

    off_diag = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and cm[i, j] > 0:
                off_diag.append((int(cm[i, j]), labels[i], labels[j]))
    off_diag.sort(reverse=True)

    return {
        "class_recall": class_recall,
        "worst_3": worst_3,
        "total_errors": total_errors,
        "within_family_error_rate": (within_family_errors / total_errors) if total_errors else 0.0,
        "top_5_confusions": off_diag[:5],
    }
