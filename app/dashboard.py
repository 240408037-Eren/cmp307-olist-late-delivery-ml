"""Streamlit dashboard for two-way PostgreSQL <-> ML delivery risk inspection."""

from datetime import datetime, timedelta
from pathlib import Path
import statistics
import sys
import uuid

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from benchmark import JSONB_SQL, NORMALIZED_SQL, time_query
from db import get_connection
from ml_pipeline import CATEGORICAL_COLS, NUMERIC_COLS, classify_risk_tier


MODEL_PATH = PROJECT_ROOT / "models" / "best_delivery_model.joblib"

st.set_page_config(page_title="Olist Delivery Risk (PostgreSQL + ML)", layout="wide")
st.title("Olist E-Commerce Late Delivery Risk — PostgreSQL + ML Integration")


def query_df(sql: str, params: tuple | None = None) -> pd.DataFrame:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    return pd.DataFrame(rows)


tab1, tab2, tab3, tab4 = st.tabs([
    "Model Runs",
    "Stored Predictions",
    "Live Order Scoring (2-Way DB)",
    "Storage Benchmark (3NF vs JSONB)",
])

with tab1:
    st.subheader("Logged Training Runs (`ml_model_runs`)")
    runs_df = query_df(
        """
        SELECT run_id, model_name, feature_source, train_rows, test_rows,
               accuracy, precision_score, recall_score, f1_score, roc_auc,
               sql_extract_ms, created_at
        FROM ml_model_runs
        ORDER BY run_id DESC;
        """
    )
    if runs_df.empty:
        st.info("No model runs recorded yet. Run `python src/ml_pipeline.py` first.")
    else:
        st.dataframe(runs_df, use_container_width=True)

with tab2:
    st.subheader("Persisted Predictions Re-Queried from PostgreSQL")
    tier_filter = st.selectbox("Filter by Risk Tier", ["ALL", "HIGH", "MEDIUM", "LOW"])
    limit_rows = st.slider("Max rows", min_value=20, max_value=500, value=100, step=20)

    tier_summary = query_df(
        """
        SELECT
            p.risk_tier,
            COUNT(*) AS order_count,
            ROUND(AVG(p.late_probability)::NUMERIC, 4) AS avg_pred_prob,
            ROUND(AVG(CASE WHEN o.delivered_customer_ts > o.estimated_delivery_ts THEN 1.0 ELSE 0.0 END)::NUMERIC, 4) AS actual_late_rate
        FROM order_risk_predictions p
        JOIN orders o ON o.order_id = p.order_id
        WHERE p.run_id = (SELECT MAX(run_id) FROM ml_model_runs)
        GROUP BY p.risk_tier
        ORDER BY avg_pred_prob DESC;
        """
    )
    if not tier_summary.empty:
        st.markdown("**Calibration Summary (Latest Run)**")
        st.dataframe(tier_summary, use_container_width=True)

    where_clause = "WHERE p.run_id = (SELECT MAX(run_id) FROM ml_model_runs)"
    params = []
    if tier_filter != "ALL":
        where_clause += " AND p.risk_tier = %s"
        params.append(tier_filter)
    params.append(limit_rows)

    preds_df = query_df(
        f"""
        SELECT
            p.order_id,
            c.state AS customer_state,
            o.purchase_ts,
            o.estimated_delivery_ts,
            o.delivered_customer_ts,
            p.late_probability,
            p.predicted_late,
            p.risk_tier,
            m.model_name
        FROM order_risk_predictions p
        JOIN orders o ON o.order_id = p.order_id
        JOIN customers c ON c.customer_id = o.customer_id
        JOIN ml_model_runs m ON m.run_id = p.run_id
        {where_clause}
        ORDER BY p.late_probability DESC
        LIMIT %s;
        """,
        tuple(params),
    )
    st.dataframe(preds_df, use_container_width=True)

with tab3:
    st.subheader("Insert New Order -> Query via SQL -> Predict -> Persist & Re-Display")
    if not MODEL_PATH.exists():
        st.warning("Trained model file not found. Run `python src/ml_pipeline.py` first.")
    else:
        bundle = joblib.load(MODEL_PATH)
        pipeline = bundle["pipeline"]

        col1, col2 = st.columns(2)
        with col1:
            customer_state = st.selectbox("Customer State", ["SP", "RJ", "MG", "RS", "BA", "PR", "PE", "CE"])
            seller_state = st.selectbox("Seller State", ["SP", "RJ", "MG", "PR", "SC", "RS"])
            estimated_days = st.slider("Estimated Delivery Window (days)", 3, 45, 14)
            installments = st.slider("Payment Installments", 1, 12, 3)
        with col2:
            price = st.number_input("Item Price (BRL)", min_value=10.0, max_value=5000.0, value=149.90)
            freight = st.number_input("Freight Value (BRL)", min_value=5.0, max_value=500.0, value=24.50)
            weight_g = st.number_input("Product Weight (g)", min_value=50, max_value=30000, value=1200)
            payment_type = st.selectbox("Payment Type", ["credit_card", "boleto", "voucher", "debit_card"])

        if st.button("Insert Order & Score in PostgreSQL"):
            new_order_id = f"demo_{uuid.uuid4().hex[:27]}"
            now_ts = datetime.now()
            est_ts = now_ts + timedelta(days=int(estimated_days))
            app_ts = now_ts + timedelta(minutes=15)

            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT customer_id FROM customers WHERE state = %s LIMIT 1;",
                        (customer_state,),
                    )
                    cust_id = cur.fetchone()["customer_id"]
                    cur.execute(
                        "SELECT seller_id FROM sellers WHERE state = %s LIMIT 1;",
                        (seller_state,),
                    )
                    seller_id = cur.fetchone()["seller_id"]
                    cur.execute("SELECT product_id FROM products LIMIT 1;")
                    product_id = cur.fetchone()["product_id"]

                    cur.execute(
                        """
                        INSERT INTO orders (
                            order_id, customer_id, order_status, purchase_ts, approved_ts, estimated_delivery_ts
                        ) VALUES (%s, %s, 'invoiced', %s, %s, %s);
                        """,
                        (new_order_id, cust_id, now_ts, app_ts, est_ts),
                    )
                    cur.execute(
                        """
                        INSERT INTO order_items (
                            order_id, order_item_id, product_id, seller_id, shipping_limit_ts, price, freight_value
                        ) VALUES (%s, 1, %s, %s, %s, %s, %s);
                        """,
                        (new_order_id, product_id, seller_id, now_ts + timedelta(days=2), price, freight),
                    )
                    cur.execute(
                        """
                        INSERT INTO order_payments (
                            order_id, payment_sequential, payment_type, payment_installments, payment_value
                        ) VALUES (%s, 1, %s, %s, %s);
                        """,
                        (new_order_id, payment_type, installments, price + freight),
                    )

                    # Pull features back out via SQL (same feature logic)
                    cur.execute(
                        """
                        SELECT
                            o.order_id,
                            c.state AS customer_state,
                            EXTRACT(MONTH FROM o.purchase_ts)::INT AS purchase_month,
                            EXTRACT(DOW FROM o.purchase_ts)::INT AS purchase_dow,
                            EXTRACT(EPOCH FROM (o.estimated_delivery_ts - o.purchase_ts)) / 86400.0 AS estimated_window_days,
                            COALESCE(EXTRACT(EPOCH FROM (o.approved_ts - o.purchase_ts)) / 3600.0, 0.0) AS approval_delay_hours,
                            COUNT(oi.order_item_id) AS item_count,
                            SUM(oi.price)::FLOAT AS total_price,
                            SUM(oi.freight_value)::FLOAT AS total_freight,
                            (SUM(oi.freight_value) / NULLIF(SUM(oi.price), 0))::FLOAT AS freight_ratio,
                            %s::FLOAT AS total_weight_g,
                            8000.0::FLOAT AS total_volume_cm3,
                            COUNT(DISTINCT oi.seller_id) AS distinct_sellers,
                            AVG(CASE WHEN s.state = c.state THEN 1.0 ELSE 0.0 END)::FLOAT AS same_state_ratio,
                            MAX(op.payment_installments)::INT AS max_installments,
                            SUM(op.payment_value)::FLOAT AS total_payment_value,
                            MAX(op.payment_type) AS primary_payment_type
                        FROM orders o
                        JOIN customers c ON c.customer_id = o.customer_id
                        JOIN order_items oi ON oi.order_id = o.order_id
                        JOIN sellers s ON s.seller_id = oi.seller_id
                        JOIN order_payments op ON op.order_id = o.order_id
                        WHERE o.order_id = %s
                        GROUP BY o.order_id, c.state, o.purchase_ts, o.approved_ts, o.estimated_delivery_ts;
                        """,
                        (weight_g, new_order_id),
                    )
                    feat_row = cur.fetchone()
                    feat_df = pd.DataFrame([feat_row])[NUMERIC_COLS + CATEGORICAL_COLS]
                    prob = float(pipeline.predict_proba(feat_df)[0, 1])
                    pred = bool(prob >= 0.5)
                    tier = classify_risk_tier(prob)

                    cur.execute("SELECT MAX(run_id) AS run_id FROM ml_model_runs;")
                    latest_run_id = cur.fetchone()["run_id"]
                    cur.execute(
                        """
                        INSERT INTO order_risk_predictions (
                            order_id, run_id, late_probability, predicted_late, risk_tier
                        ) VALUES (%s, %s, %s, %s, %s);
                        """,
                        (new_order_id, latest_run_id, round(prob, 4), pred, tier),
                    )
                conn.commit()

            st.success(f"Order `{new_order_id}` inserted, scored, and persisted to PostgreSQL.")
            persisted = query_df(
                """
                SELECT p.order_id, c.state AS customer_state, p.late_probability,
                       p.predicted_late, p.risk_tier, p.predicted_at
                FROM order_risk_predictions p
                JOIN orders o ON o.order_id = p.order_id
                JOIN customers c ON c.customer_id = o.customer_id
                WHERE p.order_id = %s;
                """,
                (new_order_id,),
            )
            st.dataframe(persisted, use_container_width=True)

with tab4:
    st.subheader("Query Latency Benchmark: Normalized 3NF Joins vs. Denormalized JSONB")
    st.write(
        "Compares the 6-table normalized 3NF SQL extraction query (`sql/02_ml_features.sql`) "
        "against a single-table `JSONB` scan (`orders_jsonb_denorm`) across all delivered orders."
    )
    runs = st.slider("Benchmark runs per query", min_value=1, max_value=5, value=3)
    if st.button("Run 3NF vs JSONB Benchmark"):
        norm_sql = NORMALIZED_SQL.read_text(encoding="utf-8")
        with st.spinner("Running live PostgreSQL benchmark..."):
            with get_connection() as conn:
                with conn.cursor() as cur:
                    norm_times, norm_rows = time_query(cur, norm_sql, runs=runs)
                    json_times, json_rows = time_query(cur, JSONB_SQL, runs=runs)

                    cur.execute(f"EXPLAIN ANALYZE {norm_sql}")
                    norm_plan = [r["QUERY PLAN"] for r in cur.fetchall()]
                    cur.execute(f"EXPLAIN ANALYZE {JSONB_SQL}")
                    json_plan = [r["QUERY PLAN"] for r in cur.fetchall()]

        bench_df = pd.DataFrame([
            {
                "Structure": "3NF Normalized (6-table JOIN + CTE)",
                "Rows": norm_rows,
                "Mean (ms)": round(statistics.mean(norm_times), 2),
                "Min (ms)": round(min(norm_times), 2),
                "Max (ms)": round(max(norm_times), 2),
            },
            {
                "Structure": "Denormalized JSONB (Single table)",
                "Rows": json_rows,
                "Mean (ms)": round(statistics.mean(json_times), 2),
                "Min (ms)": round(min(json_times), 2),
                "Max (ms)": round(max(json_times), 2),
            },
        ])
        st.dataframe(bench_df, use_container_width=True)
        st.bar_chart(bench_df.set_index("Structure")["Mean (ms)"])

        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("3NF `EXPLAIN ANALYZE` (summary)")
            st.code("\n".join(norm_plan[-3:]), language="text")
        with col_b:
            st.caption("JSONB `EXPLAIN ANALYZE` (summary)")
            st.code("\n".join(json_plan[-3:]), language="text")
