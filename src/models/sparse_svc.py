"""Phase 0 Baseline (TF-IDF + LogReg) and Phase 1 (4-View TF-IDF + Stylometry LinearSVC)."""

import argparse
import gc
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

from src.config import PROJECT_ROOT, get_label_to_lab, load_config
from src.eval.metrics import (
    evaluate_oof_full,
    evaluate_oof_simulated_test,
    generate_error_audit,
)
from src.features.stylometry import extract_stylometry_matrix
from src.inference.validate_submission import validate_submission


def fit_4view_transformers(fit_texts: pd.Series, for_large_pool: bool = False):
    """Fit 4-View TF-IDF (float32, lowercase=False) and stylometry StandardScaler."""
    min_df_char = 15 if for_large_pool else 3
    min_df_word = 5 if for_large_pool else 2
    vecs = [
        TfidfVectorizer(
            ngram_range=(1, 2), lowercase=False, min_df=min_df_word,
            max_features=60_000, sublinear_tf=True, dtype=np.float32,
        ),
        TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), lowercase=False, min_df=min_df_char,
            max_features=60_000, sublinear_tf=True, dtype=np.float32,
        ),
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), lowercase=False, min_df=min_df_char,
            max_features=45_000, sublinear_tf=True, dtype=np.float32,
        ),
        TfidfVectorizer(
            token_pattern=r"[^\w\s]+|\b[A-Z]{2,}\b", lowercase=False, ngram_range=(1, 2),
            min_df=min_df_word, max_features=15_000, dtype=np.float32,
        ),
    ]
    for vec in vecs:
        vec.fit(fit_texts)

    scaler = StandardScaler()
    scaler.fit(extract_stylometry_matrix(fit_texts))
    return vecs, scaler


def transform_4view_chunked(
    texts: pd.Series,
    vecs: list[TfidfVectorizer],
    scaler: StandardScaler,
    chunk_size: int = 50_000,
) -> csr_matrix:
    """Transform texts in memory-bounded chunks into a single float32 CSR matrix."""
    n = len(texts)
    if n <= chunk_size:
        blocks = [vec.transform(texts) for vec in vecs]
        style_arr = normalize(scaler.transform(extract_stylometry_matrix(texts))).astype(np.float32)
        style = csr_matrix(style_arr)
        out = hstack(blocks + [style], format="csr", dtype=np.float32)
        del blocks, style, style_arr
        return out

    chunks = []
    for start in range(0, n, chunk_size):
        sub = texts.iloc[start : start + chunk_size]
        blocks = [vec.transform(sub) for vec in vecs]
        style_arr = normalize(scaler.transform(extract_stylometry_matrix(sub))).astype(np.float32)
        style = csr_matrix(style_arr)
        chunks.append(hstack(blocks + [style], format="csr", dtype=np.float32))
        del blocks, style, style_arr
        gc.collect()
    out = vstack(chunks, format="csr", dtype=np.float32)
    del chunks
    gc.collect()
    return out


def run_cv(
    folds_df: pd.DataFrame,
    test_df: pd.DataFrame,
    labels: list[str],
    label_to_lab: dict[str, str],
    mode: str = "baseline",
    pool_df: pd.DataFrame | None = None,
    sim_k: int = 2,
    sim_seeds: int = 100,
    save_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 5-fold StratifiedGroupKFold training and return (oof_probs, test_probs)."""
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    y_all = folds_df["model"].map(label_to_idx).to_numpy()
    oof_probs = np.zeros((len(folds_df), len(labels)), dtype=np.float64)
    test_probs = np.zeros((len(test_df), len(labels)), dtype=np.float64)
    n_folds = folds_df["fold"].nunique()

    # Pre-vectorize large external pool ONCE (zero leakage since it never touches train val folds)
    X_pool = None
    y_pool = None
    sw_pool = None
    X_train_all = None
    X_test_all = None
    if mode == "4view-svc" and pool_df is not None and not pool_df.empty:
        t_vec = time.time()
        pool_texts = pool_df["text"].astype(str)
        vecs, scaler = fit_4view_transformers(pool_texts, for_large_pool=True)
        if save_dir is not None:
            import joblib
            save_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"vecs": vecs, "scaler": scaler}, save_dir / "transformers.joblib", compress=3)
        X_pool = transform_4view_chunked(pool_texts, vecs, scaler, chunk_size=50_000)
        X_train_all = transform_4view_chunked(folds_df["text"].astype(str), vecs, scaler)
        X_test_all = transform_4view_chunked(test_df["text"].astype(str), vecs, scaler)
        y_pool = pool_df["model"].map(label_to_idx).to_numpy()
        sw_pool = pool_df["sample_weight"].to_numpy(dtype=np.float64)
        del vecs, scaler
        gc.collect()
        pool_mb = (X_pool.data.nbytes + X_pool.indices.nbytes + X_pool.indptr.nbytes) / 1e6
        print(f"[4view-svc] Pre-vectorized pool {X_pool.shape} ({pool_mb:.1f} MB) in {time.time() - t_vec:.1f}s", flush=True)

    for fold in sorted(folds_df["fold"].unique()):
        t0 = time.time()
        tr_mask = (folds_df["fold"] != fold).to_numpy()
        va_mask = (folds_df["fold"] == fold).to_numpy()

        if mode == "baseline":
            tr_texts = folds_df.loc[tr_mask, "text"].astype(str)
            y_tr = y_all[tr_mask]
            sw_tr = np.ones(len(y_tr), dtype=np.float64)
            if pool_df is not None and not pool_df.empty:
                tr_texts = pd.concat([tr_texts, pool_df["text"].astype(str)], ignore_index=True)
                y_tr = np.concatenate([y_tr, pool_df["model"].map(label_to_idx).to_numpy()])
                sw_tr = np.concatenate([sw_tr, pool_df["sample_weight"].to_numpy(dtype=np.float64)])

            vec = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), lowercase=False,
                min_df=2, max_features=60_000, sublinear_tf=True, dtype=np.float32,
            )
            X_tr = vec.fit_transform(tr_texts)
            X_va = vec.transform(folds_df.loc[va_mask, "text"].astype(str))
            X_te = vec.transform(test_df["text"].astype(str))
            clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr, y_tr, sample_weight=sw_tr)
            oof_probs[va_mask] = clf.predict_proba(X_va)
            test_probs += clf.predict_proba(X_te) / n_folds
        elif mode == "4view-svc":
            if X_pool is not None:
                X_tr = vstack([X_train_all[tr_mask], X_pool], format="csr", dtype=np.float32)
                X_va = X_train_all[va_mask]
                X_te = X_test_all
                y_tr = np.concatenate([y_all[tr_mask], y_pool])
                sw_tr = np.concatenate([np.ones(tr_mask.sum(), dtype=np.float64), sw_pool])
            else:
                tr_texts = folds_df.loc[tr_mask, "text"].astype(str)
                vecs, scaler = fit_4view_transformers(tr_texts, for_large_pool=False)
                X_tr = transform_4view_chunked(tr_texts, vecs, scaler)
                X_va = transform_4view_chunked(folds_df.loc[va_mask, "text"].astype(str), vecs, scaler)
                X_te = transform_4view_chunked(test_df["text"].astype(str), vecs, scaler)
                y_tr = y_all[tr_mask]
                sw_tr = np.ones(len(y_tr), dtype=np.float64)

            clf = LinearSVC(C=0.5, dual=True, tol=1e-3, max_iter=1000, class_weight="balanced", random_state=42)
            clf.fit(X_tr, y_tr, sample_weight=sw_tr)
            if save_dir is not None and X_pool is not None:
                import joblib
                joblib.dump(clf, save_dir / f"fold_{fold}_clf.joblib", compress=3)
            oof_probs[va_mask] = softmax(clf.decision_function(X_va), axis=1)
            test_probs += softmax(clf.decision_function(X_te), axis=1) / n_folds
            del X_tr, clf
            gc.collect()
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


def predict_from_saved_openpool_svc(save_dir: Path, test_df: pd.DataFrame) -> np.ndarray:
    """Load pre-fitted 4-view transformers + 5-fold LinearSVC artifacts and predict test probabilities."""
    import joblib

    bundle = joblib.load(save_dir / "transformers.joblib")
    X_te = transform_4view_chunked(test_df["text"].astype(str), bundle["vecs"], bundle["scaler"])
    fold_files = sorted(save_dir.glob("fold_*_clf.joblib"))
    if not fold_files:
        raise FileNotFoundError(f"No fold_*_clf.joblib found in {save_dir}")
    probs = None
    for ff in fold_files:
        clf = joblib.load(ff)
        fp = softmax(clf.decision_function(X_te), axis=1)
        probs = fp / len(fold_files) if probs is None else (probs + fp / len(fold_files))
    return probs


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
