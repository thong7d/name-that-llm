"""Phase 0 Baseline (TF-IDF + LogReg) and Phase 1 (4-View TF-IDF + Stylometry LinearSVC)."""

import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import PROJECT_ROOT, get_label_to_lab, load_config
from src.eval.metrics import (
    evaluate_oof_full,
    evaluate_oof_simulated_test,
    generate_error_audit,
)
from src.features.stylometry import extract_stylometry_matrix
from src.inference.validate_submission import validate_submission


def build_4view_features(
    train_texts: pd.Series,
    val_texts: pd.Series,
    test_texts: pd.Series,
):
    """Build 4-View TF-IDF (lowercase=False) + 25 forensic stylometry features."""
    vec_word = TfidfVectorizer(
        ngram_range=(1, 2), lowercase=False, min_df=2, max_features=80_000, sublinear_tf=True
    )
    vec_char = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 6), lowercase=False, min_df=3, max_features=120_000, sublinear_tf=True
    )
    vec_char_wb = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 6), lowercase=False, min_df=3, max_features=100_000, sublinear_tf=True
    )
    vec_punct = TfidfVectorizer(
        token_pattern=r"[^\w\s]+|\b[A-Z]{2,}\b", lowercase=False, ngram_range=(1, 3), min_df=2, max_features=20_000
    )

    tr_blocks, va_blocks, te_blocks = [], [], []
    for vec in (vec_word, vec_char, vec_char_wb, vec_punct):
        tr_blocks.append(vec.fit_transform(train_texts))
        va_blocks.append(vec.transform(val_texts))
        te_blocks.append(vec.transform(test_texts))

    scaler = StandardScaler()
    tr_style = csr_matrix(scaler.fit_transform(extract_stylometry_matrix(train_texts)))
    va_style = csr_matrix(scaler.transform(extract_stylometry_matrix(val_texts)))
    te_style = csr_matrix(scaler.transform(extract_stylometry_matrix(test_texts)))

    return (
        hstack(tr_blocks + [tr_style]).tocsr(),
        hstack(va_blocks + [va_style]).tocsr(),
        hstack(te_blocks + [te_style]).tocsr(),
    )


def run_cv(
    folds_df: pd.DataFrame,
    test_df: pd.DataFrame,
    labels: list[str],
    label_to_lab: dict[str, str],
    mode: str = "baseline",
    pool_df: pd.DataFrame | None = None,
    sim_k: int = 2,
    sim_seeds: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 5-fold StratifiedGroupKFold training and return (oof_probs, test_probs)."""
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    y_all = folds_df["model"].map(label_to_idx).to_numpy()
    oof_probs = np.zeros((len(folds_df), len(labels)), dtype=np.float64)
    test_probs = np.zeros((len(test_df), len(labels)), dtype=np.float64)

    for fold in sorted(folds_df["fold"].unique()):
        t0 = time.time()
        tr_mask = folds_df["fold"] != fold
        va_mask = folds_df["fold"] == fold

        tr_texts = folds_df.loc[tr_mask, "text"].astype(str)
        y_tr = y_all[tr_mask]
        sw_tr = np.ones(len(y_tr), dtype=np.float64)

        if pool_df is not None and not pool_df.empty:
            tr_texts = pd.concat([tr_texts, pool_df["text"].astype(str)], ignore_index=True)
            y_pool = pool_df["model"].map(label_to_idx).to_numpy()
            y_tr = np.concatenate([y_tr, y_pool])
            sw_pool = pool_df["sample_weight"].to_numpy(dtype=np.float64)
            sw_tr = np.concatenate([sw_tr, sw_pool])

        va_texts = folds_df.loc[va_mask, "text"].astype(str)
        te_texts = test_df["text"].astype(str)

        if mode == "baseline":
            vec = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), lowercase=False, min_df=2, max_features=60_000, sublinear_tf=True
            )
            X_tr = vec.fit_transform(tr_texts)
            X_va = vec.transform(va_texts)
            X_te = vec.transform(te_texts)
            clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr, y_tr, sample_weight=sw_tr)
            oof_probs[va_mask] = clf.predict_proba(X_va)
            test_probs += clf.predict_proba(X_te) / folds_df["fold"].nunique()
        elif mode == "4view-svc":
            X_tr, X_va, X_te = build_4view_features(tr_texts, va_texts, te_texts)
            clf = LinearSVC(C=0.5, class_weight="balanced", random_state=42)
            clf.fit(X_tr, y_tr, sample_weight=sw_tr)
            oof_probs[va_mask] = softmax(clf.decision_function(X_va), axis=1)
            test_probs += softmax(clf.decision_function(X_te), axis=1) / folds_df["fold"].nunique()
        else:
            raise ValueError(f"Unknown mode: {mode}")
        print(f"[{mode}] Fold {fold} finished in {time.time() - t0:.1f}s (train_rows={len(y_tr)})", flush=True)

    k18 = evaluate_oof_full(y_all, oof_probs)
    k2_mean, k2_std = evaluate_oof_simulated_test(
        y_all, folds_df["prompt_id"].to_numpy(), oof_probs, k=sim_k, n_seeds=sim_seeds
    )
    audit = generate_error_audit(y_all, oof_probs, labels, label_to_lab)

    print(f"[{mode}] OOF Full (k=18): {k18:.4f} | OOF Sim-Test (k={sim_k}): {k2_mean:.4f} +/- {k2_std:.4f}")
    print(f"Within-family error share: {audit['within_family_error_rate']:.1%}")
    print(f"Worst-3 classes: {[(k, round(v, 3)) for k, v in audit['worst_3']]}")
    print(f"Top-5 confusions: {audit['top_5_confusions']}")
    return oof_probs, test_probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "4view-svc"], default="baseline")
    parser.add_argument("--pool-path", default=None, help="Optional clean_open_pool.parquet")
    parser.add_argument("--out-sub", default=None, help="Optional submission.parquet path")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    proc_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    oof_dir = PROJECT_ROOT / cfg["paths"]["oof_dir"]
    oof_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(proc_dir / "folds_5_sgkf.parquet")
    test_df = pd.read_csv(raw_dir / "test.csv")
    pool_df = pd.read_parquet(args.pool_path) if args.pool_path else None

    oof_probs, test_probs = run_cv(
        folds_df=folds_df,
        test_df=test_df,
        labels=cfg["labels"],
        label_to_lab=get_label_to_lab(cfg),
        mode=args.mode,
        pool_df=pool_df,
        sim_k=cfg["validation"]["sim_test_k"],
        sim_seeds=cfg["validation"]["sim_test_seeds"],
    )

    oof_name = "oof_exp000_baseline.npy" if args.mode == "baseline" else "oof_exp001_4view_svc.npy"
    np.save(oof_dir / oof_name, oof_probs)
    print(f"Saved OOF to {oof_dir / oof_name}")

    if args.out_sub:
        preds = [cfg["labels"][i] for i in np.argmax(test_probs, axis=1)]
        sub_df = pd.DataFrame({"id": test_df["id"], "model": preds})
        sub_path = Path(args.out_sub)
        sub_path.parent.mkdir(parents=True, exist_ok=True)
        sub_df.to_parquet(sub_path, index=False)
        validate_submission(sub_path, raw_dir / "test.csv", cfg["labels"])
        print(f"Saved and validated submission at {sub_path}")


if __name__ == "__main__":
    main()
