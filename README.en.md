[Tiếng Việt](./README.md) | **English**

# Revenue Forecasting for Vietnamese Consumer Goods Enterprises Using Alternative Data & Machine Learning

A research project investigating the application of **Alternative Data (Alt-data)** from Shopee and Google Trends to forecast quarterly net revenue for 5 HOSE-listed consumer goods enterprises (**KDC, MCH, PNJ, SAB, VNM**), bridging the reporting lag inherent in traditional financial statements.

- **Full Report (English):** [View Thesis PDF here](./report/Thesis_Revenue_Forecasting_AltData.pdf)
- **Execution Pipeline:** [Browse all Notebooks here](./notebooks/)

---

### 1. 6 Step pipeline
![Research Pipeline](./assets/Process.png)

1. **Data Collection (2022Q1 – 2025Q4):**
  - **Shopee reviews:** Scraped 22,437 customer reviews from official brand storefronts of the 5 enterprises.
  - **Google Trends:** Weekly search interest indices retrieved via `pytrends` API and aggregated quarterly.
  - **Financial & Macro Data:** Quarterly net revenue from Vietstock API; GDP growth and CPI inflation from the General Statistics Office (GSO).
  - **Note:** Due to Shopee's rolling data retention limits, historical review data prior to the observation window is unavailable or sparse across firms.
2. **Natural Language Processing (NLP):** Cleaned Vietnamese slang and emojis, filtered 18,903 valid reviews, and extracted sentiment scores using `5CD-AI/Vietnamese-Sentiment-visobert` from Hugging Face.
3. **Feature engineering:**
  - Defined the target variable as `log_growth = log(R_t / R_{t-1})` instead of absolute revenue to eliminate 6–7x cross-sectional scale differences across firms (KDC ~2,378 bn vs. VNM ~15,668 bn VND/quarter).
  - Selected optimal lag structures using **Within-firm demeaned correlation** strictly on the training set to prevent data leakage.
4. **Feature Selection:** Controlled multicollinearity (Max VIF = 2.31 < 5) and enforced the **One-in-Ten Rule (OTR)** for the small training sample (`n_train = 43`) across 4 ablation feature sets (`A_Full`, `B_Review`, `C_Search`, `D_Parsimonious`).
5. **Modeling & Walk-Forward Validation:** Applied a strict temporal split (Train: 2022Q2–2024Q4; Test: 2025 with 20 observations), tuning hyperparameters via `GridSearchCV` with `TimeSeriesSplit(3)` for **Ridge Regression**, **Random Forest**, and **XGBoost**, benchmarked against univariate **ARIMA**.
6. **Model Explainability & Lead Time Analysis:** Evaluated signal decay between 1-quarter (Lag 1Q) and 4-quarter (Lag 4Q) forecast horizons, and applied **SHAP** on the test set to quantify the contribution of each signal group.

---

### 2. Results (Test Set 2025)

| Model | Feature Set | MAPE (%) | sMAPE (%) | RMSE (bn VND) | R² |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **D_Parsimonious (4 vars)** | **10.26%** | **9.78%** | 1,220.4 | 0.928 |
| Random Forest | C_Search (5 vars) | 10.35% | 9.88% | 1,196.5 | 0.931 |
| XGBoost | C_Search (5 vars) | 10.41% | 10.16% | **1,174.0** | **0.933** |
| Ridge Regression | C_Search (5 vars) | 13.26% | 12.84% | 1,307.4 | 0.917 |
| ARIMA (Baseline) | Revenue only | 18.48% | 16.49% | 1,619.5 | 0.873 |

![Model Comparison](./assets/model_comparison.png)
![Actual vs Predicted 2025](./assets/actual_vs_predicted.png)

---

### 3. Key findings
![SHAP Feature Attribution](./assets/shap_analysis.png)

- **Strong lift from alternative data:** The best-performing model (**Random Forest - Set D**) achieved **10.26% MAPE** on the 2025 test set, reducing forecasting error by **8.22 percentage points** compared to the ARIMA baseline (18.48%) using only 4 publicly available features.
- **Search signals outperform reviews (SHAP):** Contrary to initial expectations from Signaling Theory, **Search-based** features (Group SHAP = `0.0498`, led by `search_trend_qoq_w` = `0.0329`) contributed significantly more than **Review-based** features (`0.0287`). This is driven by temporal alignment (search queries reflect prospective buying intent within the quarter, whereas reviews are retrospective post-purchase signals) and severe positivity bias on Shopee (mean rating `4.92/5.0`, `91.4%` extreme positive reviews).
- **Horizon effect:** Extending the forecast horizon from 1 to 4 quarters increased Random Forest MAPE from **10.26%** to **16.87%** and XGBoost MAPE from **10.49%** to **18.41%**, confirming that Alternative Data is most effective for short-term nowcasting.

---

### 4. Methodological limitations
- **Small Sample Size & Test-Set overfitting risk:** The training set contains only `43` observations (dropping to `28` at the 4-quarter horizon) and the test set has `20` observations. Despite strict controls via Walk-Forward validation, TimeSeriesSplit, and the OTR constraint, evaluating multiple model and feature-set combinations on a 20-point test set still carries multiple testing bias (local overfitting to 2025). Therefore, the results should be interpreted as directional evidence rather than a generalizable guarantee.
- **Convenience sample & Channel coverage:** The 5 firms were selected based on having mature, active Shopee storefronts, meaning the findings cannot be generalized to traditional offline-dominant retailers. Furthermore, the share of e-commerce revenue within total consolidated revenue imposes a natural ceiling on the explanatory power of alternative data.
- **Historical retention limits & platform bias:** Shopee truncates and hides older reviews over time, preventing panel extension prior to 2022Q2; meanwhile, heavy positivity bias on the platform compresses the variance of NLP sentiment features.
- **Future directions:** Expand the sample to 15–20 firms to increase statistical degrees of freedom, incorporate TikTok Shop data (particularly livestream signals), and narrow the target variable to online channel revenue or specific product categories rather than consolidated corporate revenue.
