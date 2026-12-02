# Ablation Study Log — Kaggle "Name That LLM"

| Exp ID | Phase | Description | OOF `k=18` | OOF `k=2` (100 seeds) | Public LB | Decision |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `exp000` | Phase 0 | Baseline `char_wb(3-5)` TF-IDF (`lowercase=False`) + LogReg | `0.2930` | `0.2906 ± 0.0211` | *pending* | KEEP (Baseline) |
| `exp001` | Phase 1 | `4-View TF-IDF` + `25 Stylometry` + `LinearSVC` (train-only) | `0.3560` | `0.3549 ± 0.0252` | *pending* | KEEP (`+0.0643` vs `exp000`) |
| `exp002` | Phase 1 | `4-View TF-IDF (float32)` + `25 Stylometry` + `LinearSVC` + `Open Pool v16` (`238,862` rows) | `0.4882` | `0.4884 ± 0.0248` | `0.439` | KEEP (`+0.1335` vs `exp001`) |
| `exp003` | Phase 2 | Two-Stage `DeBERTa-v3-Large` (`desklib` init, 115k Pool → 5-fold) | `0.5123` | `0.5139 ± 0.0230` | *pending* | KEEP (`+0.0255` vs `exp002`) |
| `exp004` | Phase 2 | Two-Stage `ModernBERT-Large` (`sdpa`, 115k Pool → 5-fold) | `0.5653` | `0.5671 ± 0.0248` | *pending* | KEEP (`+0.0787` vs `exp002`) |
| `exp005` | Phase 2 | Nelder-Mead Blend (`DeBERTa + ModernBERT + SVC`) + `SiblingResidual` | `0.5801` | `0.5833 ± 0.0241` | `0.545` | KEEP (`+0.106` LB vs `exp002`) |
