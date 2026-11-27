# Name That LLM — Solo $0 Forensic Stylometry Pipeline

Repo chiến lược & mã nguồn thực chiến cho cuộc thi Kaggle **Name That LLM** (18-class LLM authorship attribution, Balanced Accuracy, 9h offline `2xT4`).

## Cấu trúc thư mục
- `configs/competition.yaml`: 18 nhãn chuẩn, `lab_map` (6 hãng), siêu tham số validation & hậu xử lý.
- `docs/PLAN.md`: Kế hoạch 7 giai đoạn (`27/11/2026 – 13/01/2027`) & phân bổ GPU `$0` (Kaggle `T4 x2`, Colab Pro, Modal `$30/mo`).
- `src/data/`: Tạo fold `StratifiedGroupKFold(groups=prompt_id)`, kiểm toán & làm sạch `open-pool` v16.
- `src/eval/`: Chấm điểm kép `OOF k=18` + `OOF k=2` (mô phỏng mật độ test thật) + Error Audit 18×18.
- `src/features/`: Đặc trưng kiểu chữ & phong cách (`stylometry.py`).
- `src/models/`: Baseline `sparse_svc.py` (4-View TF-IDF + LinearSVC), Encoders, LLM Multi-Layer LoRA.
- `src/postproc/`: Nelder-Mead blend, Within-Family Sibling Residual, Soft Typography, Damped Soft Sinkhorn.
- `src/inference/`: Khung Kaggle submission (`FAST_COMMIT`, `REHEARSAL`, `validate_submission.py`).
- `experiments/`: `log.csv` & `ablation.md` theo dõi vòng lặp cải thiện liên tục.

## Lệnh nhanh (Local Control Center)
```powershell
uv sync --extra dev
uv run pytest
uv run python -m src.data.make_folds
uv run python -m src.data.eda
```
