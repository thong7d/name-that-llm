# Ablation Study Log — Kaggle "Name That LLM"

| Exp ID | Phase | Description | OOF `k=18` | OOF `k=2` (100 seeds) | Public LB | Decision |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `exp000` | Phase 0 | Baseline `char_wb(3-5)` TF-IDF (`lowercase=False`) + LogReg | `0.2930` | `0.2906 ± 0.0211` | *pending* | KEEP (Baseline) |
| `exp001` | Phase 1 | `4-View TF-IDF` + `25 Stylometry` + `LinearSVC` (train-only) | `0.3560` | `0.3549 ± 0.0252` | *pending* | KEEP (`+0.0643` vs `exp000`) |
| `exp002` | Phase 1 | `4-View TF-IDF (float32)` + `25 Stylometry` + `LinearSVC` + `Open Pool v16` (`238,862` rows) | `0.4882` | `0.4884 ± 0.0248` | `0.439` | KEEP (`+0.1335` vs `exp001`) |
| `exp003` | Phase 2 | Two-Stage `DeBERTa-v3-Large` (`desklib` init, 115k Pool → 5-fold) | `0.5123` | `0.5139 ± 0.0230` | *pending* | KEEP (`+0.0255` vs `exp002`) |
| `exp004` | Phase 2 | Two-Stage `ModernBERT-Large` (`sdpa`, 115k Pool → 5-fold) | `0.5653` | `0.5671 ± 0.0248` | *pending* | KEEP (`+0.0787` vs `exp002`) |
| `exp005` | Phase 2 | Nelder-Mead Blend (`DeBERTa + ModernBERT + SVC`) + `SiblingResidual` | `0.5801` | `0.5833 ± 0.0241` | `0.545` | KEEP (`+0.106` LB vs `exp002`) |
| `exp006` | Phase 3 | Multi-Layer LoRA `Qwen3-8B-Base` (8-depth LayerNorm) | `0.5109` | `0.5142 ± 0.0244` | *pending* | KEEP (Causal LLM family diversity) |
| `exp007` | Phase 3 | Multi-Layer LoRA `OLMo-2-1124-7B` (8-depth LayerNorm) | `0.5286` | `0.5297 ± 0.0249` | *pending* | KEEP (Modal OOF verified) |
| `exp008` | Phase 4 | Streaming `GLM-5.3` & `GLM-5.3-Flash` `IQ3_XXS` User-Prefix 48-feat | `0.2319` | `0.2319` | *pending* | KEEP (GLM specialist) |
| `exp009` | Phase 4 | 4-Model Stage 1 (`0.5980`) + Guarded GLM-5.3 Top-30% Routing | `0.6350` | `0.6350 ± 0.0235` | *pending* | KEEP (`+0.0370` OOF `k=2`) |
| `exp006_submit` | Phase 3 | 4-Model Offline Blend (`SVC_tr + DeBERTa + ModernBERT + Qwen3-8B-LoRA`) + Tầng 3 | `0.5957` | `0.5980 ± 0.0226` | **`0.561`** | KEEP (`+0.016` LB vs Phase 2; ref `59517306`) |
| `exp009_submit` | Phase 4 | `OpenPool-SVC + DeBERTa + ModernBERT + Qwen3-8B` + Streaming `GLM-5.3/Flash` (top 25%) + Tầng 3 (`NoSib`, `sa=0.20`, `sr=0.30`) | `0.6479` | `0.6489 ± 0.0238` | **`0.610`** | KEEP (`+0.049` LB vs Phase 3; v5 `16,025s`; ref `59585344`) |
| `exp010_phase5a_submit` | Phase 5A | Pre-fitted `OpenPool-SVC` (`4.5s`) + 59-feat `GLM-5.3/Flash` (`C=0.1`) + Low-Margin `ATLAS Qwen3-8B` (`w=0.12`) + Tầng 3 | `0.6502` | `0.6513 ± 0.0228` *(pre-ATLAS)* | **`0.610`** | KEEP_INFRA (LB giữ `0.610`, tiết kiệm ~2h runtime; ref `59633757`) |
| `exp011_qwen3_8b_5b_45k_wpca` | Phase 5B | Two-Stage `Qwen3-8B-Base` (`45k` Open Pool → 5-fold, `r=32`, `len=384`) + `WPCA-256` | `0.5490` | `0.5489 ± 0.0276` | *pending* | KEEP (`+0.0347` vs `exp006` `0.5142`; Modal L40S) |
| `exp011_phase5b_submit` | Phase 5B | Pre-fitted `OpenPool-SVC` + `DeBERTa` + `ModernBERT` + `5B Qwen3-8B Linear & WPCA` + `59-feat GLM` + `ATLAS` + Tầng 3 | `0.6650` | `0.6655 ± 0.0255` *(pre-ATLAS)* | **`0.613`** | KEEP (`+0.003` LB vs `0.610`; gap `-0.0525` do Nelder-Mead overfit trọng số SVC `0.343`; ref `59725117`) |
| `exp012_phase5c1_submit` | Phase 5C.1 | Per-Model Temp Calibration + Nested OOF Log-Loss (`SVC≤0.20`, `ModernBERT=0.264`) + `5B Qwen3-8B` + `59-feat GLM` + `ATLAS` + Tầng 3 | `0.6694` | `0.6704 ± 0.0256` *(pre-ATLAS)* | **`0.619`** | KEEP (**`+0.006` LB** vs `0.613`; ref `59782294`) |
| `exp013_family_specialists` | Phase 6 | Two-Stage `ModernBERT-Large` 3-class Specialists (`google_flash 0.4667`, `openai_gpt56 0.4844`, Colab L4) | `0.6701` | `0.6708 ± 0.0256` | *n/a* | **DROP** (`+0.0004` OOF `k=2`, không đủ mạnh so với học chung 18 lớp) |
| `exp014_roberta_large` | Phase 6 | Two-Stage 18-class `FacebookAI/roberta-large` (`89.8k` Pool → 5-fold, `len=512`, Colab L4) | `0.3372` | `0.3372` | *n/a* | **DROP** (quá yếu so với `ModernBERT 0.5671` & `Qwen3-8B 0.5490`) |
| `exp015_phase6_final_full` | Phase 6 | **Final #1 (`Full Power`):** Calibrated Stage 1A (`SVC≤0.20`) + `nlm-enc-v5 (0.18)` + `59-feat GLM` + `ATLAS (800)` + `Sinkhorn (0.20/0.30)` | `0.6694` | `0.6704 ± 0.0256` *(pre-nlm/ATLAS)* | **`0.530`** | **REJECT_BUG** (`-0.089` vs `0.619`; lỗi lệch thứ tự nhãn 0/18 ở `nlm-enc-v5` & `ATLAS`; ref `59834665`) |
| `exp016_phase6_final_hedge` | Phase 6 | **Final #2 (`Shake-up Hedge`):** Calibrated Stage 1A (`SVC≤0.15`) + `nlm-enc-v5 (0.18)` + `59-feat GLM` + `ATLAS (800)` + `No Sinkhorn` | `0.6683` | `0.6692 ± 0.0256` *(pre-nlm/ATLAS)* | **`0.510`** | **REJECT_BUG** (`-0.109` vs `0.619`; cùng lỗi lệch nhãn + bỏ Sinkhorn giảm thêm `-0.020`; ref `59841296`) |
