# CMP307 Database Management Systems — Term Project: E-Commerce Late Delivery Risk (PostgreSQL + ML)

**Course:** CMP307 Database Management Systems (Fall 2026)  
**Student:** Eren Ozan Yazar (240408037)  
**Database:** PostgreSQL 16 (Docker)  
**Dataset:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

---

## 1. Project Overview & Setup Instructions

This project integrates a normalized 3NF PostgreSQL database with a scikit-learn classification pipeline to predict late order deliveries (`delivered_customer_ts > estimated_delivery_ts`) using a two-way database-to-model data flow. Instead of reading raw CSV files directly into the model, all features are extracted via multi-table SQL queries (`JOIN`, `GROUP BY`, date arithmetic) and all model metrics and predictions are written back to PostgreSQL (`ml_model_runs`, `order_risk_predictions`) for live re-display.

### Prerequisites
- Docker Desktop (with `docker compose`)
- Python 3.11+

### Step-by-Step Setup
1. Start PostgreSQL 16 in Docker (schema is initialized automatically from `sql/01_schema.sql`):
   ```bash
   docker compose up -d
   docker compose ps
   ```
2. Create a Python virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Download the Olist Kaggle dataset into `data/raw/` and run the ETL loader:
   ```bash
   python src/etl_load.py
   ```
4. Train and evaluate the models (pulls features via SQL, writes metrics and predictions back to PostgreSQL):
   ```bash
   python src/ml_pipeline.py
   ```
5. Run the normalized 3NF vs. denormalized JSONB query benchmark:
   ```bash
   python src/benchmark.py
   ```
6. Launch the Streamlit dashboard to inspect persisted predictions and score new orders live:
   ```bash
   streamlit run app/dashboard.py
   ```

---

## 2. Architecture & File Organization

```text
Project/
├── docker-compose.yml        # PostgreSQL 16 + optional pgAdmin4 service
├── requirements.txt          # Python dependencies (psycopg, pandas, scikit-learn, streamlit)
├── sql/
│   ├── 01_schema.sql         # 3NF relational tables, ML output tables, JSONB table, B-tree indexes
│   └── 02_ml_features.sql    # 6-table JOIN + GROUP BY SQL feature extraction query
├── src/
│   ├── db.py                 # psycopg connection helper
│   ├── etl_load.py           # Loads raw Kaggle CSVs into 3NF PostgreSQL tables + JSONB mirror
│   ├── ml_pipeline.py        # Direct SQL extraction, preprocessing, LogisticRegression & RandomForest, DB write-back
│   └── benchmark.py          # EXPLAIN ANALYZE + timing comparison (3NF joins vs. JSONB)
├── app/
│   └── dashboard.py          # Streamlit UI for model runs, stored predictions, and live 2-way scoring
└── diagrams/
    ├── architecture_diagram.drawio / .svg / .png
    └── erd_3nf_schema.drawio / .svg / .png
```

---

## 3. Technical Challenges & Solutions

1. **Preventing Cartesian Row Multiplication Across Multi-Table Joins:** Joining `orders` with both `order_items` and `order_payments` directly inflates `SUM(price)` and `SUM(freight_value)` when an order has multiple payment rows (e.g., voucher + credit card). I resolved this in `sql/02_ml_features.sql` by aggregating `order_payments` inside a `WITH payment_agg AS (...)` CTE before joining to `orders`.
2. **Foreign-Key Integrity for Unmapped Product Categories:** A small subset of rows in `olist_products_dataset.csv` reference `product_category_name` values missing from `product_category_name_translation.csv`. The ETL loader (`src/etl_load.py`) detects unmapped non-null categories before bulk `COPY` and inserts them into `product_categories` so foreign-key constraints hold without dropping products.
3. **Avoiding Target Leakage in Delivery Risk Features:** Post-dispatch timestamps (`delivered_carrier_ts`, `delivered_customer_ts`) and customer review scores are excluded from `X` because they are unavailable at checkout/approval time; only pre-dispatch features (estimated window, approval delay, item weight/volume, freight ratio, same-state seller ratio, and payment installments) are fed to the classifier.
