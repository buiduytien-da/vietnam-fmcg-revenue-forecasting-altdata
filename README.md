**Tiếng Việt** | [English](./README.en.md)

# Dự báo doanh thu doanh nghiệp tiêu dùng Việt Nam bằng Alternative Data & Machine Learning

Project nghiên cứu khả năng ứng dụng dữ liệu thay thế (**Alt-data**) từ sàn TMĐT Shopee và Google Trends để dự báo doanh thu thuần hàng quý cho 5 doanh nghiệp niêm yết trên HOSE (**KDC, MCH, PNJ, SAB, VNM**), giúp khắc phục độ trễ công bố báo cáo tài chính truyền thống.

* **Báo cáo toàn văn (Tiếng Anh):** [Xem Thesis PDF tại đây](./report/Thesis_Revenue_Forecasting_AltData.pdf)
* **Pipeline thực thi:** [Xem toàn bộ Notebooks tại đây](./notebooks/)

---

### 1. Pipeline 6 bước
![Research Pipeline](./assets/Process.png)

1. **Thu thập dữ liệu (2022Q1 - 2025Q4):**
   * **Shopee reviews:** Thu thập 22,437 đánh giá khách hàng từ gian hàng chính hãng của 5 doanh nghiệp.
   * **Google trends:** Chỉ số tìm kiếm hàng tuần qua `pytrends` API, tổng hợp theo quý.
   * **Tài chính & Vĩ mô:** Doanh thu thuần quý từ Vietstock API; tăng trưởng GDP và lạm phát CPI từ Tổng cục Thống kê.
   * **Lưu ý:** Do hạn chế lưu trữ của Shopee nên dữ liệu trở về trước (review) sẽ không có/thưa thớt không đầy đủ giữa các doanh nghiệp.
2. **Xử lý ngôn ngữ tự nhiên (NLP):** Làm sạch slang/emoji tiếng Việt, lọc 18,903 đánh giá hợp lệ và trích xuất cảm xúc bằng mô hình `5CD-AI/Vietnamese-Sentiment-visobert` từ Hugging Face.
3. **Feature engineering:**
   * Dùng biến mục tiêu `log_growth = log(R_t / R_{t-1})` thay vì doanh thu tuyệt đối để loại bỏ chênh lệch quy mô 6-7 lần giữa các doanh nghiệp (KDC ~2,378 tỷ vs. VNM ~15,668 tỷ/quý).
   * Chọn độ trễ (lag) bằng **Within-firm demeaned correlation** chỉ trên tập huấn luyện nhằm tránh data leakage.
4. **Feature selection:** Kiểm soát đa cộng tuyến (Max VIF = 2.31 < 5) và áp dụng quy tắc **One-in-Ten Rule (OTR)** cho tập huấn luyện mẫu nhỏ (`n_train = 43`) qua 4 bộ biến ablation (`A_Full`, `B_Review`, `C_Search`, `D_Parsimonious`).
5. **Modeling & Walk-forward validation:** Chia chuỗi thời gian nghiêm ngặt (Train: 2022Q2–2024Q4, Test: 2025 gồm 20 quan sát), tinh chỉnh siêu tham số bằng `GridSearchCV` kết hợp `TimeSeriesSplit(3)` cho **Ridge regression**, **Random forest**, **XGBoost** và đối chứng với **ARIMA**.
6. **Giải thích mô hình & Phân tích độ trễ:** Đánh giá độ suy giảm tín hiệu giữa dự báo trước 1 quý (Lag 1Q) và 4 quý (Lag 4Q), đồng thời dùng **SHAP** trên tập test để đo lường đóng góp của từng nhóm tín hiệu.

---

### 2. Kết quả (Test set 2025)

| Mô hình | Bộ biến | MAPE (%) | sMAPE (%) | RMSE (tỷ VND) | R² |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **D_Parsimonious (4 biến)** | **10.26%** | **9.78%** | 1,220.4 | 0.928 |
| Random Forest | C_Search (5 biến) | 10.35% | 9.88% | 1,196.5 | 0.931 |
| XGBoost | C_Search (5 biến) | 10.41% | 10.16% | **1,174.0** | **0.933** |
| Ridge Regression | C_Search (5 biến) | 13.26% | 12.84% | 1,307.4 | 0.917 |
| ARIMA (Baseline) | Revenue only | 18.48% | 16.49% | 1,619.5 | 0.873 |

![Model Comparison](./assets/model_comparison.png)
![Actual vs Predicted 2025](./assets/actual_vs_predicted.png)

---

### 3. Phát hiện chính (Key Findings)
![SHAP Feature Attribution](./assets/shap_analysis.png)

* **Hiệu quả vượt trội từ Alternative Data:** Mô hình tốt nhất (**Random Forest - Set D**) đạt **10.26% MAPE** trên tập test 2025, giảm **8.22 điểm phần trăm** sai số so với baseline ARIMA (18.48%) chỉ với 4 biến đầu vào công khai.
* **Tín hiệu Tìm kiếm áp đảo Đánh giá (SHAP):** Trái với kỳ vọng ban đầu từ Lý thuyết Tín hiệu, nhóm biến **Search-based** (Group SHAP = `0.0498`, nổi bật là `search_trend_qoq_w` = `0.0329`) đóng góp cao hơn hẳn nhóm **Review-based** (`0.0287`). Nguyên nhân đến từ sự khớp về mặt thời gian (tìm kiếm phản ánh ý định mua ngay trong quý, còn đánh giá xuất hiện sau giao dịch) và thiên lệch tích cực rất mạnh trên Shopee (điểm trung bình `4.92/5.0`, `91.4%` đánh giá cực kỳ tích cực).
* **Hiệu ứng suy giảm theo chân trời dự báo (Horizon Effect):** Khi kéo dài tầm dự báo từ 1 quý lên 4 quý, MAPE của Random Forest tăng từ **10.26%** lên **16.87%** và XGBoost tăng từ **10.49%** lên **18.41%**, khẳng định Alternative Data phát huy giá trị tốt nhất cho bài toán nowcasting ngắn hạn.

---

### 4. Hạn chế phương pháp luận
* **Cỡ mẫu nhỏ & Rủi ro overfitting tập test:** Tập huấn luyện chỉ gồm `43` quan sát (giảm còn `28` ở tầm dự báo 4 quý) và tập kiểm định gồm `20` quan sát. Dù đã kiểm soát chặt bằng Walk-Forward, TimeSeriesSplit và ràng buộc OTR, việc đánh giá nhiều tổ hợp mô hình và bộ biến trên tập test 20 điểm vẫn tiềm ẩn rủi ro multiple testing bias (khớp cục bộ vào năm 2025). Do đó, kết quả cần được nhìn nhận như một bằng chứng định hướng thay vì khẳng định tổng quát.
* **Mẫu thuận tiện (Convenience Sample) & Độ phủ kênh bán:** 5 doanh nghiệp được chọn dựa trên tiêu chí có gian hàng Shopee hoạt động ổn định, nên kết quả không thể suy rộng cho toàn ngành bán lẻ truyền thống. Bên cạnh đó, tỷ trọng doanh thu TMĐT trên tổng doanh thu hợp nhất tạo ra một mức trần tự nhiên về sức giải thích của dữ liệu thay thế.
* **Giới hạn lưu trữ lịch sử & Thiên lệch nền tảng:** Shopee cắt bớt và ẩn dần các đánh giá cũ nên không thể mở rộng chuỗi dữ liệu về trước 2022Q2; đồng thời thiên lệch tích cực rất mạnh trên sàn làm nén phương sai của nhóm biến NLP.
* **Hướng phát triển:** Mở rộng mẫu lên 15-20 doanh nghiệp để tăng bậc tự do thống kê, bổ sung dữ liệu từ TikTok Shop (đặc biệt là tín hiệu livestream), và thu hẹp biến mục tiêu xuống cấp độ doanh thu kênh online hoặc từng nhóm ngành hàng cụ thể thay vì doanh thu hợp nhất.
