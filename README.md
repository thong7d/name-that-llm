# Name That LLM — Solo $0 3-Tier Forensic Attribution Pipeline

End-to-end solo `$0` codebase for the Kaggle **Name That LLM** competition (18-class LLM authorship attribution, Balanced Accuracy, 9h offline `2xT4`, `submission.parquet`).

## Kết quả tiến trình (Dual-CV ↔ Public LB)

| Phase | Submission Ref | Cấu hình chính | OOF `k=2` (100 seeds) | Public LB |
|---|---|---|---:|---:|
| Phase 0 | — | Baseline `char_wb(3-5)` TF-IDF + LogReg (`exp000`) | `0.2906 ± 0.0211` | — |
| Phase 1 | `59103168` | `4-View TF-IDF + 25 Stylometry + LinearSVC + Open Pool v16 (238,862 rows)` | `0.4884 ± 0.0248` | **`0.439`** |
| Phase 2 | `59182272` | Two-Stage `DeBERTa-v3-Large` + `ModernBERT-Large` + `SVC` + `SiblingResidual` | `0.5833 ± 0.0241` | **`0.545`** |
| Phase 3 | `59517306` | `+ Multi-Layer LoRA Qwen3-8B-Base` (8-depth LayerNorm, BOS-excluded) + Tầng 3 | `0.5980 ± 0.0226` | **`0.561`** |
| Phase 4 | `59585344` | `+ OpenPool-SVC + Streaming Real GLM-5.3 & Flash IQ3_XXS` (`ntl-segrun`, User-Prefix) | `0.6489 ± 0.0238` | **`0.610`** |
| Phase 5A | `59633757` | Pre-fitted `OpenPool-SVC` (`7,114s → 4.5s`) + `59-feat GLM (C=0.1)` + Low-Margin `ATLAS` | `0.6513 ± 0.0228` | **`0.610`** |
| Phase 5B | `59725117` | `+ Two-Stage Qwen3-8B (45k Open Pool, r=32, len=384) Linear & WPCA-256` (Modal L40S) | `0.6655 ± 0.0255` | **`0.613`** |
| Phase 5C.1 | `59782294` | `+ Per-Model Temperature Scaling + Nested OOF Log-Loss (SVC ≤ 0.20)` | **`0.6704 ± 0.0256`** | **`0.619`** |
| Phase 6 | *running* | Final #1 (`Full Power`: `+ nlm-enc-v5`, `ATLAS max_rows=800`, Sinkhorn `0.20/0.30`) & Final #2 (`Shake-up Hedge`: `SVC ≤ 0.15`, No Sinkhorn) | `0.6704` / `0.6692` | *pending* |

## Kiến trúc 3 tầng (Offline `2xT4`, Subprocess Isolation)
1. **Tầng 1 — Multi-Paradigm Calibrated Ensemble:**
   - Pre-fitted 5-fold `OpenPool 4-View SVC` (`src/models/sparse_svc.py`, `< 5s` inference).
   - Two-Stage Bidirectional Encoders: `DeBERTa-v3-Large` (`desklib` init) + `ModernBERT-Large` + `nlm-enc-v5` (`src/inference/run_branch.py`).
   - Two-Stage Causal LLM: `Qwen3-8B-Base` 8-depth LayerNorm Multi-Layer LoRA (`45k` Open Pool → 5-fold) + single-pass `WPCAGaussianHead(256)` (`src/models/llm_multilayer_lora.py`, `src/models/wpca_gaussian.py`).
   - Hiệu chuẩn nhiệt độ theo từng model (`T_m`) + `Nested OOF Log-Loss` với trần `SVC` (`src/postproc/calibration.py`).
2. **Tầng 2 — Specialist Likelihood Routing (Dynamic Time Budgeting):**
   - **Stage 2A:** Streaming `GLM-5.3-Flash` (6 segments) & `GLM-5.3` (19 segments) `IQ3_XXS` qua `ntl-segrun` với User-Prefix chuẩn, `59` đặc trưng (`48` gốc + `11` cross-model deltas, `C=0.1`), định tuyến top `25%` + `--budget-s` / `--shrink-min` + `apply_guarded_glm_fable_blend` (`src/models/glm_streaming.py`).
   - **Stage 2B:** `ATLAS Qwen3-8B` source-conditioned likelihood trên các mẫu `margin < 0.30` (`max_rows=800`).
3. **Tầng 3 — Calibration & Post-Processing:**
   - `Soft Typography Filter (0.15)` + `Damped Soft Sinkhorn (alpha=0.20, rho=0.30)` cho bản `Full Power`; tắt `Sinkhorn` cho bản `Shake-up Hedge` (`src/postproc/pipeline.py`).

## Cấu trúc thư mục
- `configs/competition.yaml`: 18 nhãn chuẩn, `lab_map` (6 hãng), siêu tham số validation & hậu xử lý.
- `src/data/`, `src/features/`, `src/models/`, `src/postproc/`, `src/eval/`, `src/training/`, `src/inference/`.
- `modal_jobs/`: Script huấn luyện `bf16` trên Modal L40S 48GB (`train_phase5b_wpca.py`).
- `kaggle_notebooks/`: Notebook tái lập cho từng phase (`phase1` → `phase6_final_full` & `phase6_final_hedge`).
- `experiments/`: `log.csv` & `ablation.md` ghi nhận toàn bộ thực nghiệm và điểm CV/LB.
- `tests/`: Bộ kiểm thử đơn vị + stress test `4,000` dòng (`23 passed`).

## Lệnh tái lập (Local Control Center)
```powershell
uv sync --extra dev
uv run pytest -q
uv run python -m src.eval.eval_phase4_local
```
