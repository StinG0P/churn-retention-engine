# Customer Churn & Revenue Retention Engine

End-to-end churn prediction, SQL cohort/RFM analytics, SHAP explainability, and INR cost-benefit retention simulation for an Indian SaaS/D2C subscription platform (`Basic ₹499`, `Pro ₹1,499`, `Enterprise ₹3,999`).

## Business Impact
Evaluated strictly on a held-out test set of **750 subscribers** (20.4% churn rate), replacing a blanket 20% retention discount with a profit-optimal probability cutoff (`p >= 0.46`) increases net profit saved from **₹82,575** (35.16% ROI) to **₹119,923** (167.49% ROI) while cutting campaign spend by **69.5%**.

## Architecture

```mermaid
flowchart LR
    A["SQLite / PostgreSQL<br/>(users, transactions, tickets, activity)"] --> B["ANSI SQL Pipeline<br/>(Audit, Cohorts, RFM, Feature Store)"]
    B --> C["ML Pipeline<br/>(LogReg / XGBoost / LightGBM + SHAP)"]
    C --> D["INR Profit Simulator<br/>(Test-Set ROI & Triage Queue)"]
    D --> E["Streamlit Dashboard<br/>(app.py)"]
```

## Benchmark Results

### 1. Data Quality Audit (`sql/01_data_quality_audit.sql`)
| Check | Table | Issue Count | Total Rows | Issue % | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `null_csat_score` | `support_tickets` | 712 | 4,971 | 14.32% | WARN |
| `duplicate_transactions` | `transactions` | 415 | 28,150 | 1.47% | WARN |
| `non_positive_txn_amount` | `transactions` | 69 | 28,150 | 0.25% | WARN |
| `non_positive_session_or_minutes` | `app_activity` | 0 | 136,571 | 0.00% | PASS |

### 2. Model Comparison (`70/15/15` Stratified Split)
| Model | CV PR-AUC | Val PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Precision@Top15% | Recall@Top15% | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** *(Selected)* | 0.5072 | **0.5241** | **0.7320** | **0.5014** | 0.4853 | **0.5398** | **0.3987** | 0.1929 |
| XGBoost | 0.4626 | 0.4646 | 0.7132 | 0.4578 | 0.4647 | 0.5221 | 0.3856 | **0.1784** |
| LightGBM | 0.4774 | 0.4616 | 0.7152 | 0.4488 | **0.4884** | 0.4867 | 0.3595 | 0.1820 |

### 3. Held-Out Test-Set INR ROI Comparison
Assumptions: 20% fee discount + ₹50 outreach cost per targeted user, 30% save rate among true churners, 6-month retained revenue horizon.

| Strategy | Targeted Users | True Churners Targeted | Expected Saves | Retained Revenue (₹) | Campaign Cost (₹) | Net Profit Saved (₹) | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Do Nothing | 0 | 0 | 0.0 | ₹0.00 | ₹0.00 | ₹0.00 | 0.00% |
| 2. Blanket Offer (All Users) | 750 | 153 | 45.9 | ₹317,424.60 | ₹234,850.00 | ₹82,574.60 | 35.16% |
| 3. Target Top 15% Risk | 113 | 61 | 18.3 | ₹122,290.20 | ₹32,127.40 | ₹90,162.80 | **280.64%** |
| 4. Profit-Optimal (`p >= 0.46`) | 247 | 98 | 29.4 | ₹191,523.60 | ₹71,600.60 | **₹119,923.00** | 167.49% |

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m scripts.generate_data
python -m scripts.run_sql_pipeline
python -m scripts.run_ml_pipeline
python -m scripts.test_phase3
streamlit run app.py
```

### PostgreSQL / Neon Configuration
Set `DATABASE_URL` in `.env` (see `.env.example`):
```env
DATABASE_URL=postgresql+psycopg2://<user>:<password>@<neon-host>/<dbname>?sslmode=require
```
All four `.sql` files use ANSI SQL compatible with both SQLite 3.35+ and PostgreSQL.
