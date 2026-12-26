# ChurnIQ — Customer Churn Prediction & Analytics System

An end-to-end, production-style Machine Learning and analytics application built on the IBM Telco Customer Churn dataset (`7,043` customers, `21` attributes). **ChurnIQ** combines leak-free Scikit-learn preprocessing, domain-driven feature engineering, stratified 5-fold cross-validation across four algorithms (**Logistic Regression**, **Random Forest**, **XGBoost**, and **CatBoost**), validation-only threshold tuning, global & customer-level **SHAP** explainability, automated testing (`70` pytest tests), and a multi-page **Streamlit** dashboard.

---

## Table of Contents

1. [Business Problem & Objectives](#business-problem--objectives)
2. [Key Features](#key-features)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Repository Structure](#repository-structure)
6. [Dataset Description & Attribution](#dataset-description--attribution)
7. [Data Preprocessing & Feature Engineering](#data-preprocessing--feature-engineering)
8. [Modeling, Tuning & Evaluation Methodology](#modeling-tuning--evaluation-methodology)
9. [Actual Model Performance](#actual-model-performance)
10. [Explainable AI (SHAP)](#explainable-ai-shap)
11. [Visualizations & Report Outputs](#visualizations--report-outputs)
12. [Local Setup & Installation](#local-setup--installation)
13. [Running the Pipeline & Application](#running-the-pipeline--application)
14. [Testing](#testing)
15. [Deployment (Streamlit Community Cloud)](#deployment-streamlit-community-cloud)
16. [Limitations & Future Improvements](#limitations--future-improvements)
17. [License & Acknowledgments](#license--acknowledgments)

---

## Business Problem & Objectives

Acquiring a new telecommunications customer is significantly more expensive than retaining an existing one. Historically, **26.54%** (`1,869` of `7,043`) of customers in the Telco dataset churned—creating substantial recurring revenue loss, particularly among first-year (`0–12m`) and month-to-month fiber-optic accounts.

**Objectives:**
- Predict customer churn probability and classify retention risk (`Low`, `Medium`, `High`).
- Prioritize churn-class recall while balancing false-positive intervention costs via validation-set threshold tuning.
- Compare linear, bagging, and gradient-boosted tree families under identical stratified splits.
- Provide transparent global and per-customer SHAP explanations to guide retention outreach.
- Deliver an interactive SaaS-style Streamlit web interface for analysts and retention teams.

---

## Key Features

- **Schema & Quality Validation (`src/data_loader.py`):** Enforces expected columns, dtypes, blank `TotalCharges` detection, duplicate ID checks, numerical bounds, and clear Kaggle setup instructions if raw data is absent.
- **Leak-Free Preprocessing (`src/preprocessing.py`):** Row-local cleaning plus a `ColumnTransformer` fitted exclusively on the training split (`4,507` rows).
- **Reproducible Domain Features (`src/feature_engineering.py`):** Scikit-learn-compatible `TelcoFeatureEngineer` transformer guaranteeing identical training and inference transformations.
- **4-Model Benchmark & Tuning (`src/train.py`):** Stratified 5-fold CV hyperparameter search across Logistic Regression (baseline), Random Forest, XGBoost, and CatBoost with class-imbalance handling.
- **Validation Threshold Optimization & Holdout Evaluation (`src/evaluate.py`):** Tunes the decision threshold (`0.6215`) on validation data only (`1,127` rows) before a single final evaluation on the untouched test split (`1,409` rows).
- **Global & Local SHAP Explainability (`src/explainability.py`):** Uses model-specific explainers (`TreeExplainer` / `LinearExplainer` with permutation fallback) to generate beeswarm plots, global rankings, customer-level CSV explanations, and real-time single-customer explanations.
- **4-Page ChurnIQ Streamlit Dashboard (`app/`):**
  - **Overview (`app/streamlit_app.py`):** KPI summary, model readiness, comparison table, and quick CSV scorer.
  - **Analytics Dashboard (`app/pages/1_Dashboard.py`):** Historical churn segmentation, tenure/demographic cuts, financial revenue exposure, and dynamic insights.
  - **Individual Prediction (`app/pages/2_Predict.py`):** Logically validated customer form, probability & threshold readout, live SHAP driver chart, and tailored retention actions.
  - **Batch Prediction (`app/pages/3_Batch_Prediction.py`):** SHA-256 upload state tracking (prevents stale predictions across uploads), CSV validation, risk filtering, probability sorting, and high-risk export.
  - **Model Insights (`app/pages/4_Model_Insights.py`):** Multi-model benchmarks, confusion matrix, ROC/PR curves, global SHAP drivers, and customer-level SHAP explorer.

---

## Technology Stack

- **Language:** Python 3.11 (`3.11.9`)
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost, CatBoost, Joblib
- **Explainable AI:** SHAP (`0.47.2`)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web Application:** Streamlit (`1.45.1`)
- **Testing:** Pytest (`70` automated unit, leakage, pipeline, and Streamlit `AppTest` smoke tests)

---

## System Architecture

```mermaid
flowchart LR
    A["Raw CSV<br/>(7,043 x 21)"] --> B["Data Validation & Cleaning<br/>(src/data_loader.py, src/preprocessing.py)"]
    B --> C["Stratified Split<br/>Train 4,507 | Val 1,127 | Test 1,409"]
    C --> D["TelcoFeatureEngineer + ColumnTransformer<br/>(45 Encoded Features, Fit on Train Only)"]
    D --> E["5-Fold Stratified CV Tuning<br/>LogReg | Random Forest | XGBoost | CatBoost"]
    E --> F["Validation Selection &<br/>F1 Threshold Tuning (0.6215)"]
    F --> G["Single Holdout Evaluation<br/>(src/evaluate.py -> evaluation_report.json)"]
    G --> H["SHAP Explainability<br/>(TreeExplainer -> Global + Customer CSVs)"]
    G --> I["Persisted Artifacts<br/>(models/churn_model.joblib + metadata)"]
    I --> J["ChurnIQ Streamlit App<br/>Dashboard | Predict | Batch | Model Insights"]
```

---

## Repository Structure

```text
customer-churn-prediction/
│
├── .streamlit/
│   └── config.toml                 # SaaS blue-and-white Streamlit theme & server config
├── app/
│   ├── __init__.py
│   ├── streamlit_app.py            # Main ChurnIQ overview & navigation entry point
│   ├── components/
│   │   ├── __init__.py
│   │   ├── charts.py               # Reusable Plotly chart components
│   │   └── metrics.py              # Shared CSS theme, mtime-safe loaders, session state helpers
│   └── pages/
│       ├── 1_Dashboard.py          # Historical analytics, segmentation & financial exposure
│       ├── 2_Predict.py            # Individual customer scoring, validation & live SHAP
│       ├── 3_Batch_Prediction.py   # Batch CSV scoring with upload-signature state isolation
│       └── 4_Model_Insights.py     # Model benchmarks, ROC/PR/CM curves & SHAP explorer
│
├── data/
│   ├── raw/                        # Place WA_Fn-UseC_-Telco-Customer-Churn.csv here
│   └── processed/                  # Cleaned dataset generated by preprocessing pipeline
│
├── models/
│   ├── churn_model.joblib          # Final selected Scikit-learn + CatBoost pipeline
│   ├── model_metadata.json         # Threshold, schema, CV/val/test metrics & parameters
│   └── shap_background.joblib      # 100-row training reference sample for live SHAP UI
│
├── notebooks/
│   └── exploratory_analysis.ipynb  # Executed 19-cell EDA notebook with tables & charts
│
├── reports/
│   ├── evaluation_report.json      # Final holdout evaluation & classification report
│   ├── model_comparison.csv        # Tabular 4-model CV & validation comparison
│   ├── model_comparison.json       # Full hyperparameter tuning & CV trial records
│   ├── shap_global_importance.csv  # Ranked 45-feature global SHAP contributions
│   ├── shap_customer_explanations.csv # Customer-level local SHAP explanations (100 customers)
│   └── figures/                    # Saved EDA, evaluation (09-11), and SHAP (12-13) plots
│
├── src/
│   ├── __init__.py
│   ├── config.py                   # Relative paths, schema definitions & risk cutoffs
│   ├── data_loader.py              # Dataset discovery & schema/anomaly validation
│   ├── preprocessing.py            # Cleaning, target encoding, stratified splits & ColumnTransformer
│   ├── eda.py                      # Reproducible EDA aggregations & chart generation
│   ├── feature_engineering.py      # TelcoFeatureEngineer transformer (45 features)
│   ├── train.py                    # 5-fold CV tuning & validation model comparison
│   ├── evaluate.py                 # Validation threshold optimization & holdout test evaluation
│   ├── explainability.py           # Global & local SHAP explainer pipeline
│   └── predict.py                  # Inference validation, scoring, risk tiers & recommendations
│
├── tests/
│   ├── test_app_smoke.py           # Headless Streamlit AppTest smoke & predict flow tests
│   ├── test_data_loader.py         # Schema & missing dataset validation tests
│   ├── test_eda.py                 # EDA aggregation, figure & notebook execution tests
│   ├── test_explainability.py      # Global/local SHAP & 4-model explainer tests
│   ├── test_feature_engineering.py # Feature logic, clone, joblib & leakage tests
│   ├── test_model.py               # Threshold optimization, metrics & evaluation report tests
│   ├── test_prediction.py          # Inference, validation, batch state & recommendation tests
│   ├── test_preprocessing.py       # Cleaning, split & leakage-prevention tests
│   └── test_train.py               # 4-model training & holdout test-isolation tests
│
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
└── run.py
```

---

## Dataset Description & Attribution

- **Dataset:** IBM Telco Customer Churn
- **Source:** [Kaggle — Telco Customer Churn (`blastchar/telco-customer-churn`)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Local Path:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (fallback: `data/raw/dataset.csv`)
- **Size:** `7,043` customer records × `21` columns (`0` duplicate rows, `0` duplicate `customerID`s)
- **Target Variable (`Churn`):** `No` = `5,174` (`73.46%`), `Yes` = `1,869` (`26.54%`)

---

## Data Preprocessing & Feature Engineering

### Preprocessing (`src/preprocessing.py`)
1. Strips whitespace across string fields and normalizes blank strings to `NaN`.
2. Coerces `TotalCharges` to `float64`. Inspection of the `11` blank `TotalCharges` records confirmed all `11` correspond to `tenure == 0` (brand-new accounts prior to first billing); these are deterministically assigned `0.0` (zero leakage), while any future missing `TotalCharges` with `tenure > 0` is imputed inside the training-fitted `SimpleImputer(strategy="median")`.
3. Drops `customerID` before modeling to prevent identifier memorization.
4. Splits data into stratified **Train (`4,507`)**, **Validation (`1,127`)**, and **Test (`1,409`)** partitions (`random_state=42`, ~`26.54%` churn in each).
5. Encodes categorical features via `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` and standardizes continuous numerical features via `StandardScaler` fitted strictly on `X_train`.

### Feature Engineering (`src/feature_engineering.py`)
- **`TenureGroup`** (`0-12m`, `13-24m`, `25-48m`, `49+m`): Captures sharp first-year attrition (`47.44%` churn in `0–12m` vs `9.51%` in `49–72m`).
- **`ServiceCount`** (`0–8`) & **`HasMultipleServices`** (`ServiceCount >= 3`): Measures customer ecosystem depth across phone and internet add-on subscriptions.
- **`IsMonthToMonth`** (`Contract == "Month-to-month"`) & **`HasLongTermContract`** (`Contract == "Two year"`): Encodes all three contract tiers cleanly without duplicating `Contract_Month-to-month` (`drop_raw_contract=True`, leaving `One year` as `(0, 0)` reference).
- **Redundancy Check:** `AverageMonthlyValue` (`TotalCharges / tenure`) exhibited `r = 0.9963` correlation with `MonthlyCharges` on `X_train` and slightly degraded Random Forest CV AUC, so it was intentionally excluded to keep the feature space compact (`45` encoded features).

---

## Modeling, Tuning & Evaluation Methodology

- **Algorithms Trained:** Logistic Regression (`solver="newton-cholesky"`, `class_weight="balanced"`), Random Forest (`class_weight="balanced_subsample"`), XGBoost (`scale_pos_weight=2.7684` computed from `y_train`), and CatBoost (`auto_class_weights="Balanced"`).
- **Hyperparameter Tuning:** 5-fold Stratified Cross-Validation on `X_train` (`4,507` rows) with `n_iter_search=8` (`6` grid values for Logistic Regression, `8` sampled configurations each for Random Forest, XGBoost, and CatBoost; `random_state=42`).
- **Model Selection & Threshold Optimization:** Models were ranked on the **validation split (`1,127` rows)** using threshold-independent **ROC-AUC** and **PR-AUC** alongside churn **Recall**. On the selected model (**CatBoost**), the probability cutoff maximizing validation F1 (`0.6215`) was chosen strictly from `X_val` / `y_val` before evaluating the held-out test set (`1,409` rows) exactly once.
- **Risk Categorization (`src/predict.py`):** Continuous predicted probabilities map to `Low` (`< 0.35`), `Medium` (`0.35–0.65`), and `High` (`>= 0.65`) risk tiers.

---

## Actual Model Performance

### 1. Multi-Model Comparison (5-Fold CV & Validation Split at `0.50` Threshold)

| Model | CV ROC-AUC | CV PR-AUC | CV Recall | Val ROC-AUC | Val PR-AUC | Val Recall | Val Precision | Val F1 | Val Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CatBoost (Selected)** | 0.8436 | **0.6619** | 0.7827 | **0.8507** | **0.6729** | **0.7793** | 0.5308 | 0.6314 | 0.7587 |
| Logistic Regression (Baseline) | 0.8440 | 0.6599 | **0.7927** | 0.8496 | 0.6717 | 0.7759 | 0.5237 | 0.6253 | 0.7533 |
| XGBoost | 0.8366 | 0.6573 | 0.7592 | 0.8487 | 0.6600 | 0.7759 | **0.5498** | **0.6436** | **0.7720** |
| Random Forest | **0.8444** | 0.6612 | 0.7501 | 0.8454 | 0.6566 | 0.7458 | 0.5373 | 0.6246 | 0.7622 |

**Selected Model:** **CatBoost** (`iterations=400`, `depth=5`, `learning_rate=0.03`, `l2_leaf_reg=9.0`) achieved the highest validation **ROC-AUC (`0.8507`)**, **PR-AUC (`0.6729`)**, and **Recall (`0.7793`)**, with a small `0.0071` CV-to-validation ROC-AUC gap confirming stable generalization.

### 2. Final Holdout Test Set Evaluation (CatBoost, Tuned Threshold = `0.6215`)

| Metric | Validation (at `0.6215`) | Holdout Test (`n = 1,409`) |
|---|---:|---:|
| **Accuracy** | 0.8128 | **0.7821** (`78.21%`) |
| **Precision (Churn)** | 0.6375 | **0.5774** (`57.74%`) |
| **Recall (Churn)** | 0.6823 | **0.6684** (`66.84%`) |
| **F1-Score (Churn)** | 0.6591 | **0.6196** |
| **ROC-AUC** | 0.8507 | **0.8436** |
| **PR-AUC** | 0.6729 | **0.6657** |

**Holdout Confusion Matrix (`n = 1,409`):** `852` True Negatives | `183` False Positives | `124` False Negatives | `250` True Positives.

---

## Explainable AI (SHAP)

SHAP explanations are computed for the final CatBoost pipeline using `shap.TreeExplainer(CatBoostClassifier)` against a `100`-customer training background (`models/shap_background.joblib`) over `300` test-set customers for global rankings and `100` customers (`8` top drivers each) in `reports/shap_customer_explanations.csv`.

**Top 10 Global Churn Drivers (Mean |SHAP|):**
1. `IsMonthToMonth` (`0.4565`) — Higher values increase predicted risk
2. `tenure` (`0.3684`) — Higher values decrease predicted risk
3. `HasLongTermContract` (`0.2706`) — Higher values decrease predicted risk
4. `InternetService_Fiber optic` (`0.2441`) — Higher values increase predicted risk
5. `MonthlyCharges` (`0.2308`) — Higher values increase predicted risk
6. `PaymentMethod_Electronic check` (`0.1834`) — Higher values increase predicted risk
7. `OnlineSecurity_No` (`0.1773`) — Higher values increase predicted risk
8. `TechSupport_No` (`0.1746`) — Higher values increase predicted risk
9. `PaperlessBilling_Yes` (`0.1676`) — Higher values increase predicted risk
10. `TenureGroup_0-12m` (`0.1505`) — Higher values increase predicted risk

*Note: SHAP attributions quantify statistical associations learned by the model; they do not establish real-world causality.*

---

## Visualizations & Report Outputs

Generated plots stored in `reports/figures/`:
- **EDA Figures:** [01_churn_distribution.png](reports/figures/01_churn_distribution.png), [02_numerical_distributions.png](reports/figures/02_numerical_distributions.png), [03_correlation_heatmap.png](reports/figures/03_correlation_heatmap.png), [04_contract_and_payment_churn.png](reports/figures/04_contract_and_payment_churn.png), [05_internet_security_support_churn.png](reports/figures/05_internet_security_support_churn.png), [06_tenure_and_charges_comparison.png](reports/figures/06_tenure_and_charges_comparison.png), [07_customer_segmentation.png](reports/figures/07_customer_segmentation.png), [08_interactive_churn_segmentation.html](reports/figures/08_interactive_churn_segmentation.html)
- **Evaluation Figures:** [09_confusion_matrix.png](reports/figures/09_confusion_matrix.png), [10_roc_curve.png](reports/figures/10_roc_curve.png), [11_precision_recall_curve.png](reports/figures/11_precision_recall_curve.png)
- **SHAP Figures:** [12_shap_summary.png](reports/figures/12_shap_summary.png), [13_shap_feature_importance.png](reports/figures/13_shap_feature_importance.png)

---

## Local Setup & Installation

### 1. Clone the Repository
```powershell
git clone https://github.com/vinit-0110/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create & Activate Python 3.11 Virtual Environment
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Place the Raw Dataset (Required for Re-training & EDA)
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it at:
```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

---

## Running the Pipeline & Application

1. **Validate Raw Dataset:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.data_loader
   ```
2. **Preprocess & Generate Cleaned Dataset:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.preprocessing
   ```
3. **Generate EDA Figures:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.eda
   ```
4. **Train & Tune All 4 Models (`n_iter=8`):**
   ```powershell
   .\.venv\Scripts\python.exe -m src.train --n-iter 8
   ```
5. **Optimize Threshold on Validation & Evaluate Holdout Test Set:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.evaluate
   ```
6. **Generate Global & Customer-Level SHAP Reports:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.explainability
   ```
7. **Batch Prediction via CLI:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.predict --input path\to\customers.csv --output reports\customer_churn_predictions.csv
   ```
8. **Single Customer Prediction in Python:**
   ```python
   from src.predict import predict_single_customer

   result = predict_single_customer({
       "gender": "Female",
       "SeniorCitizen": 0,
       "Partner": "No",
       "Dependents": "No",
       "tenure": 5,
       "PhoneService": "Yes",
       "MultipleLines": "No",
       "InternetService": "Fiber optic",
       "OnlineSecurity": "No",
       "OnlineBackup": "No",
       "DeviceProtection": "No",
       "TechSupport": "No",
       "StreamingTV": "Yes",
       "StreamingMovies": "No",
       "Contract": "Month-to-month",
       "PaperlessBilling": "Yes",
       "PaymentMethod": "Electronic check",
       "MonthlyCharges": 85.0,
       "TotalCharges": 425.0,
   })
   print(result["churn_probability"], result["predicted_label"], result["risk_level"])
   ```
9. **Launch the Streamlit Dashboard:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
   # Or via helper entry point:
   .\.venv\Scripts\python.exe run.py
   ```

---

## Testing

Run the full automated suite (`70` tests covering data loading, preprocessing, EDA, feature engineering, model training, evaluation, prediction, SHAP explainability, and headless Streamlit `AppTest` smoke checks):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## Deployment (Streamlit Community Cloud)

The repository is preconfigured with relative paths, `.streamlit/config.toml`, `requirements.txt`, and lightweight runtime artifacts (`models/churn_model.joblib` is ~247 KB, `models/shap_background.joblib` is ~9 KB):

1. Push the repository to GitHub (ensuring `models/churn_model.joblib`, `models/model_metadata.json`, `models/shap_background.joblib`, and `reports/` are committed; raw CSVs and `candidate_pipelines.joblib` remain gitignored).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch (`main`), and main file path: `app/streamlit_app.py`.
4. Under **Advanced settings**, choose **Python 3.11**.
5. Click **Deploy**.
   - *Note on `1_Dashboard.py` in Cloud Hosting:* Because raw/processed CSVs are excluded by `.gitignore` for dataset licensing hygiene, the Analytics Dashboard page displays a clear data-placement notice unless you also provide `data/processed/cleaned_telco_churn.csv` in your deployment repository. Overview, Individual Prediction (including live SHAP), Batch CSV Prediction, and Model Insights work immediately from the committed model and report artifacts.

---

## Limitations & Future Improvements

### Limitations
- **Static Cross-Sectional Snapshot:** The IBM Telco dataset lacks calendar timestamps, service outage telemetry, or competitor pricing signals, preventing temporal cohort drift modeling.
- **Equal-Cost F1 Thresholding:** Threshold `0.6215` maximizes F1 on validation data; real retention campaigns with asymmetric offer cost vs customer lifetime value (LTV) should calibrate thresholds using net expected profit.
- **Associative Explanations:** SHAP reflects patterns learned by CatBoost on historical records rather than causal intervention effects.

### Future Improvements
- Cost-sensitive threshold optimization weighted by customer LTV and campaign budget.
- FastAPI REST microservice alongside Streamlit for real-time CRM scoring webhooks.
- Automated population stability index (PSI) / feature drift monitoring and scheduled retraining workflows.

---

## License & Acknowledgments

- **License:** [MIT License](LICENSE)
- **Dataset Attribution:** IBM Watson Analytics / Kaggle Telco Customer Churn (`blastchar/telco-customer-churn`).
- **Author:** Vinit Gajjar ([GitHub](https://github.com/vinit-0110))
