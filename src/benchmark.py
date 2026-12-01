"""Benchmark normalized 3NF SQL JOIN extraction vs. denormalized JSONB extraction."""

from pathlib import Path
import statistics
import time
from db import get_connection


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NORMALIZED_SQL = PROJECT_ROOT / "sql" / "02_ml_features.sql"

JSONB_SQL = """
SELECT
    order_id,
    order_doc->>'customer_state' AS customer_state,
    EXTRACT(MONTH FROM (order_doc->>'purchase_ts')::TIMESTAMP)::INT AS purchase_month,
    EXTRACT(DOW FROM (order_doc->>'purchase_ts')::TIMESTAMP)::INT AS purchase_dow,
    EXTRACT(EPOCH FROM ((order_doc->>'estimated_delivery_ts')::TIMESTAMP - (order_doc->>'purchase_ts')::TIMESTAMP)) / 86400.0 AS estimated_window_days,
    COALESCE(EXTRACT(EPOCH FROM ((order_doc->>'approved_ts')::TIMESTAMP - (order_doc->>'purchase_ts')::TIMESTAMP)) / 3600.0, 0.0) AS approval_delay_hours,
    (order_doc->>'item_count')::INT AS item_count,
    (order_doc->>'total_price')::FLOAT AS total_price,
    (order_doc->>'total_freight')::FLOAT AS total_freight,
    CASE
        WHEN (order_doc->>'total_price')::FLOAT > 0
        THEN (order_doc->>'total_freight')::FLOAT / (order_doc->>'total_price')::FLOAT
        ELSE 0.0
    END AS freight_ratio,
    (order_doc->>'total_weight_g')::FLOAT AS total_weight_g,
    (order_doc->>'distinct_sellers')::INT AS distinct_sellers,
    CASE
        WHEN (order_doc->>'item_count')::INT > 0
        THEN (order_doc->>'same_state_items')::FLOAT / (order_doc->>'item_count')::FLOAT
        ELSE 0.0
    END AS same_state_ratio,
    (order_doc->>'max_installments')::INT AS max_installments,
    (order_doc->>'total_payment_value')::FLOAT AS total_payment_value,
    CASE
        WHEN (order_doc->>'delivered_customer_ts')::TIMESTAMP > (order_doc->>'estimated_delivery_ts')::TIMESTAMP THEN 1
        ELSE 0
    END AS is_late
FROM orders_jsonb_denorm
WHERE order_doc->>'order_status' = 'delivered'
  AND order_doc->>'delivered_customer_ts' IS NOT NULL;
"""


def time_query(cur, sql_text: str, runs: int = 5) -> tuple[list[float], int]:
    """Execute query multiple times and return timings in ms plus row count."""
    timings = []
    row_count = 0
    for _ in range(runs):
        t0 = time.perf_counter()
        cur.execute(sql_text)
        rows = cur.fetchall()
        timings.append((time.perf_counter() - t0) * 1000.0)
        row_count = len(rows)
    return timings, row_count


def main() -> None:
    norm_sql = NORMALIZED_SQL.read_text(encoding="utf-8")
    with get_connection() as conn:
        with conn.cursor() as cur:
            norm_times, norm_rows = time_query(cur, norm_sql, runs=5)
            json_times, json_rows = time_query(cur, JSONB_SQL, runs=5)

            cur.execute(f"EXPLAIN ANALYZE {norm_sql}")
            norm_plan = [r["QUERY PLAN"] for r in cur.fetchall()]
            cur.execute(f"EXPLAIN ANALYZE {JSONB_SQL}")
            json_plan = [r["QUERY PLAN"] for r in cur.fetchall()]

    print("=== Query Extraction Benchmark (5 runs each) ===")
    print(
        f"3NF Normalized (6-table JOIN + GROUP BY): rows={norm_rows:,}, "
        f"mean={statistics.mean(norm_times):.2f} ms, min={min(norm_times):.2f} ms, max={max(norm_times):.2f} ms"
    )
    print(
        f"Denormalized JSONB (single-table scan):    rows={json_rows:,}, "
        f"mean={statistics.mean(json_times):.2f} ms, min={min(json_times):.2f} ms, max={max(json_times):.2f} ms"
    )
    print("\n--- 3NF EXPLAIN ANALYZE (tail) ---")
    for line in norm_plan[-4:]:
        print(line)
    print("\n--- JSONB EXPLAIN ANALYZE (tail) ---")
    for line in json_plan[-4:]:
        print(line)


if __name__ == "__main__":
    main()
