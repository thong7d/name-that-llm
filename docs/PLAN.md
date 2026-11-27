# Kế Hoạch Thực Thi Toàn Diện (Solo · $0 Chi Phí): Kaggle "Name That LLM"

- **Thời gian:** `27/11/2026` → `13/01/2027 23:59 UTC` (`06:59 14/01/2027` giờ VN)
- **Hạn đăng ký / ghép đội:** `06/01/2027 23:59 UTC` (`06:59 07/01/2027` giờ VN)
- **Mục tiêu:** Chắc chắn Huy chương Đồng/Bạc (`0.728+`) trước, đẩy lên Top 1% nếu còn quota.
- **Chiến lược:** Hybrid (tự train mô hình cốt lõi trên 5-fold cố định `folds_5_sgkf.parquet`, dùng weight mở cho phần siêu nặng như `GLM-5.3 IQ3_XXS`).

## Phân bổ Compute ($0 phát sinh)
1. **Local PC** (`i5-4200U / 11.9GB RAM / GT 750M`): Control Center (`uv`, `git`, EDA, OOF metrics `k=2`, Nelder-Mead blend).
2. **Kaggle CPU** (`30GB RAM`, free unlimited): Làm sạch `open-pool` v16 (`231,036` dòng), train `4-View TF-IDF + LinearSVC`.
3. **Kaggle GPU `T4 x2`** (`thongpham796@gmail.com`, `30h/tuần`): Diễn tập `REHEARSAL` 4,000 dòng, Streaming `GLM-5.3 IQ3_XXS`, Submission Notebook 9h offline.
4. **Colab Pro** (`thongphamfff@gmail.com`, 100 CU/tháng): Train `DeBERTa-v3-Large`, `ModernBERT-Large`, `Qwen3-8B` / `Llama-3.1-8B` LoRA.
5. **Modal.com** (`thongpham796@gmail.com`): Còn `$5.67` trong chu kỳ `1–30 Nov`; reset `$30` vào `1 Dec` và `1 Jan` → dùng cho `Qwen3-14B` Multi-Layer LoRA & thí nghiệm Phase 5.

## Lộ trình 7 Giai đoạn
- **Phase 0 (`27/11 – 28/11`):** Repo, `folds_5_sgkf.parquet`, Dual-CV (`k=18` & `k=2`), Submission #1 (`~0.35`).
- **Phase 1 (`29/11 – 02/12`):** Làm sạch `open-pool` v16 (lọc `flag_gemini37_routing_risk`, `match_weight`) + `4-View LinearSVC` + `ntl_style` trên Kaggle CPU (`0.42+` LB).
- **Phase 2 (`03/12 – 10/12`):** Two-Stage `DeBERTa-v3-Large` (`desklib`) + `ModernBERT-Large` + `Within-Family Sibling Residual` (`0.55–0.60+` LB).
- **Phase 3 (`11/12 – 19/12`):** Two-Stage Multi-Layer LoRA (`Qwen3-8B/14B`, `Llama-3.1-8B`) + Tầng 3 Hậu xử lý 4 bước (`0.66–0.68+` LB).
- **Phase 4 (`20/12 – 27/12`):** Tầng 2 Streaming `GLM-5.3/Flash (IQ3_XXS)` + User Prefix + Dynamic Time Budgeting + `ATLAS` (`0.715–0.728+` LB).
- **Phase 5 (`28/12 – 05/01`):** Loop đột phá Solo (Prompt-Matched Contrastive, Pairwise Verifiers, Positional Style, thêm backbone) (`0.728–0.745+` LB).
- **Phase 6 (`06/01 – 13/01`):** Ensemble Pruning, Diễn tập 4,000 dòng, 2 Final Submissions (Full Power vs Shake-up Hedge), đóng gói Portfolio.
