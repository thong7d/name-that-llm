"""Isolated subprocess worker for one Bi-Cluster reader (returns 100% GPU VRAM on exit)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd

from src.config import load_config
from src.models.bicluster_reader import predict_bicluster


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--groups-npy", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--quant-4bit", action="store_true")
    parser.add_argument("--max-cluster-tokens", type=int, default=1280)
    parser.add_argument("--pack-tokens", type=int, default=0)
    parser.add_argument("--target-labels", default="")
    parser.add_argument("--config-path", default="")
    args = parser.parse_args()

    if args.target_labels.strip():
        labels = [x.strip() for x in args.target_labels.split(",") if x.strip()]
    else:
        cfg_path = Path(args.config_path) if args.config_path else (Path(__file__).resolve().parents[2] / "configs" / "competition.yaml")
        labels = load_config(cfg_path)["labels"]

    df = pd.read_csv(args.query_csv, dtype={"id": str})
    texts = df["text"].fillna("").astype(str).tolist()
    groups = np.load(args.groups_npy)
    if groups.shape != (len(texts),):
        raise ValueError(f"groups shape {groups.shape} != ({len(texts)},)")

    res = predict_bicluster(
        name=args.name,
        model_path=args.model_path,
        ckpt_dir=args.ckpt_dir,
        target_labels=labels,
        texts=texts,
        groups=groups,
        temp=args.temp,
        quant_4bit=args.quant_4bit,
        max_cluster_tokens=args.max_cluster_tokens,
        pack_tokens=(args.pack_tokens if args.pack_tokens > 0 else None),
        log=lambda *x: print(f"[bicl:{args.name} {time.time() - t0:5.0f}s]", *x, flush=True),
    )

    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        ids=df["id"].astype(str).to_numpy(dtype="U"),
        labels=np.array(labels, dtype="U"),
        plain=res["plain"],
        cent=res["cent"],
        multi=res["multi"],
        seconds=np.array([res["seconds"]], dtype=np.float64),
    )
    print(f"[run_bicluster:{args.name}] Saved {res['plain'].shape} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
