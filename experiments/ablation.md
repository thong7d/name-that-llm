# Ablation Study Log — Kaggle "Name That LLM"

| Exp ID | Phase | Description | OOF `k=18` | OOF `k=2` (100 seeds) | Public LB | Decision |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `exp000` | Phase 0 | Baseline `char_wb(3-5)` TF-IDF (`lowercase=False`) + LogReg | `0.2930` | `0.2906 ± 0.0211` | *pending* | KEEP (Baseline) |
| `exp001` | Phase 1 | `4-View TF-IDF` + `25 Stylometry` + `LinearSVC` (train-only) | `0.3560` | `0.3549 ± 0.0252` | *pending* | KEEP (`+0.0643` vs `exp000`) |
