"""Modal L40S 48GB (bf16) Phase 5B: Two-Stage 72k Open-Pool Qwen3-8B LoRA + Whitened-PCA Gaussian Head."""

from __future__ import annotations

from pathlib import Path
import modal

app = modal.App("ntl-phase5b-qwen3-8b-wpca")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.49.0,<5.0.0",
        "peft>=0.14.0",
        "accelerate>=1.2.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "pandas>=2.2.0",
        "pyarrow>=15.0.0",
        "scikit-learn>=1.5.0",
        "scipy>=1.13.0",
        "pyyaml>=6.0",
        "numpy>=1.26.0,<2.3.0",
    )
    .add_local_dir("src", remote_path="/app/src")
    .add_local_dir("configs", remote_path="/app/configs")
)

data_vol = modal.Volume.from_name("ntl-data", create_if_missing=True)
out_vol = modal.Volume.from_name("ntl-artifacts", create_if_missing=True)


@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 60 * 3,  # 3h hard cap (<= $5.85, well under remaining ~$9.20 budget)
    volumes={"/data": data_vol, "/artifacts": out_vol},
)
def run_phase5b(
    model_id: str = "Qwen/Qwen3-8B-Base",
    run_name: str = "qwen3_8b_phase5b_45k_wpca",
    stage1_max_rows: int = 45_000,
    stage1_epochs: int = 1,
    stage2_epochs: int = 4,
    batch_size: int = 24,
    grad_accum: int = 2,
    max_length: int = 384,
    lora_r: int = 32,
    lora_alpha: int = 64,
    wpca_dim: int = 256,
) -> dict:
    import sys

    sys.path.insert(0, "/app")
    from src.training.train_qwen3_2stage_colab import train_phase5b_two_stage

    out_root = Path("/artifacts") / run_name
    results = train_phase5b_two_stage(
        model_id=model_id,
        folds_path=Path("/data/folds_5_sgkf.parquet"),
        pool_path=Path("/data/clean_open_pool.parquet"),
        out_root=out_root,
        stage1_max_rows=stage1_max_rows,
        stage1_epochs=stage1_epochs,
        stage2_epochs=stage2_epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        max_length=max_length,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        wpca_dim=wpca_dim,
        on_checkpoint=out_vol.commit,
    )
    out_vol.commit()
    return results


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3-8B-Base",
    run_name: str = "qwen3_8b_phase5b_45k_wpca",
    stage1_max_rows: int = 45_000,
) -> None:
    call = run_phase5b.spawn(
        model_id=model_id,
        run_name=run_name,
        stage1_max_rows=stage1_max_rows,
    )
    print("Phase 5B Modal spawned cleanly. Call ID:", call.object_id)
