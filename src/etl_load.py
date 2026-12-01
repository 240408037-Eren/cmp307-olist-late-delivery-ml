"""Load raw Olist Kaggle CSV files into the normalized 3NF PostgreSQL schema."""

import argparse
from pathlib import Path
import pandas as pd

from db import get_connection


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_FILE = PROJECT_ROOT / "sql" / "01_schema.sql"


def _to_int_or_none(series: pd.Series) -> list:
    return [int(v) if pd.notna(v) else None for v in series]


def _to_str_or_none(series: pd.Series) -> list:
    return [str(v).strip() if pd.notna(v) and str(v).strip() != "" else None for v in series]


def _to_ts_or_none(series: pd.Series) -> list:
    parsed = pd.to_datetime(series, errors="coerce")
    return [v.to_pydatetime() if pd.notna(v) else None for v in parsed]


def _copy_rows(cur, table: str, columns: list[str], rows: list[tuple]) -> int:
    col_list = ", ".join(columns)
    with cur.copy(f"COPY {table} ({col_list}) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)
    return len(rows)


def load_database(reset_schema: bool = False) -> None:
    """Load all Olist CSVs into PostgreSQL in foreign-key dependency order."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw data directory not found: {RAW_DIR}")

    categories_df = pd.read_csv(RAW_DIR / "product_category_name_translation.csv")
    products_df = pd.read_csv(RAW_DIR / "olist_products_dataset.csv")
    customers_df = pd.read_csv(RAW_DIR / "olist_customers_dataset.csv")
    sellers_df = pd.read_csv(RAW_DIR / "olist_sellers_dataset.csv")
    orders_df = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv")
    items_df = pd.read_csv(RAW_DIR / "olist_order_items_dataset.csv")
    payments_df = pd.read_csv(RAW_DIR / "olist_order_payments_dataset.csv")
    reviews_df = pd.read_csv(RAW_DIR / "olist_order_reviews_dataset.csv")

    # Ensure every product category referenced by products exists in product_categories
    cat_map = dict(
        zip(
            categories_df["product_category_name"].astype(str),
            categories_df["product_category_name_english"].astype(str),
        )
    )
    for pt_name in products_df["product_category_name"].dropna().astype(str).unique():
        if pt_name not in cat_map:
            cat_map[pt_name] = pt_name.replace("_", " ").title()

    reviews_df = reviews_df.drop_duplicates(subset=["review_id", "order_id"])

    with get_connection() as conn:
        with conn.cursor() as cur:
            if reset_schema:
                cur.execute(SCHEMA_FILE.read_text(encoding="utf-8"))

            counts = {}
            counts["product_categories"] = _copy_rows(
                cur,
                "product_categories",
                ["category_name_pt", "category_name_en"],
                list(cat_map.items()),
            )

            counts["products"] = _copy_rows(
                cur,
                "products",
                [
                    "product_id",
                    "category_name_pt",
                    "name_length",
                    "description_length",
                    "photos_qty",
                    "weight_g",
                    "length_cm",
                    "height_cm",
                    "width_cm",
                ],
                list(
                    zip(
                        _to_str_or_none(products_df["product_id"]),
                        _to_str_or_none(products_df["product_category_name"]),
                        _to_int_or_none(products_df["product_name_lenght"]),
                        _to_int_or_none(products_df["product_description_lenght"]),
                        _to_int_or_none(products_df["product_photos_qty"]),
                        _to_int_or_none(products_df["product_weight_g"]),
                        _to_int_or_none(products_df["product_length_cm"]),
                        _to_int_or_none(products_df["product_height_cm"]),
                        _to_int_or_none(products_df["product_width_cm"]),
                    )
                ),
            )

            counts["customers"] = _copy_rows(
                cur,
                "customers",
                ["customer_id", "customer_unique_id", "zip_code_prefix", "city", "state"],
                list(
                    zip(
                        _to_str_or_none(customers_df["customer_id"]),
                        _to_str_or_none(customers_df["customer_unique_id"]),
                        _to_str_or_none(customers_df["customer_zip_code_prefix"]),
                        _to_str_or_none(customers_df["customer_city"]),
                        _to_str_or_none(customers_df["customer_state"]),
                    )
                ),
            )

            counts["sellers"] = _copy_rows(
                cur,
                "sellers",
                ["seller_id", "zip_code_prefix", "city", "state"],
                list(
                    zip(
                        _to_str_or_none(sellers_df["seller_id"]),
                        _to_str_or_none(sellers_df["seller_zip_code_prefix"]),
                        _to_str_or_none(sellers_df["seller_city"]),
                        _to_str_or_none(sellers_df["seller_state"]),
                    )
                ),
            )

            counts["orders"] = _copy_rows(
                cur,
                "orders",
                [
                    "order_id",
                    "customer_id",
                    "order_status",
                    "purchase_ts",
                    "approved_ts",
                    "delivered_carrier_ts",
                    "delivered_customer_ts",
                    "estimated_delivery_ts",
                ],
                list(
                    zip(
                        _to_str_or_none(orders_df["order_id"]),
                        _to_str_or_none(orders_df["customer_id"]),
                        _to_str_or_none(orders_df["order_status"]),
                        _to_ts_or_none(orders_df["order_purchase_timestamp"]),
                        _to_ts_or_none(orders_df["order_approved_at"]),
                        _to_ts_or_none(orders_df["order_delivered_carrier_date"]),
                        _to_ts_or_none(orders_df["order_delivered_customer_date"]),
                        _to_ts_or_none(orders_df["order_estimated_delivery_date"]),
                    )
                ),
            )

            counts["order_items"] = _copy_rows(
                cur,
                "order_items",
                [
                    "order_id",
                    "order_item_id",
                    "product_id",
                    "seller_id",
                    "shipping_limit_ts",
                    "price",
                    "freight_value",
                ],
                list(
                    zip(
                        _to_str_or_none(items_df["order_id"]),
                        _to_int_or_none(items_df["order_item_id"]),
                        _to_str_or_none(items_df["product_id"]),
                        _to_str_or_none(items_df["seller_id"]),
                        _to_ts_or_none(items_df["shipping_limit_date"]),
                        items_df["price"].astype(float).tolist(),
                        items_df["freight_value"].astype(float).tolist(),
                    )
                ),
            )

            counts["order_payments"] = _copy_rows(
                cur,
                "order_payments",
                [
                    "order_id",
                    "payment_sequential",
                    "payment_type",
                    "payment_installments",
                    "payment_value",
                ],
                list(
                    zip(
                        _to_str_or_none(payments_df["order_id"]),
                        _to_int_or_none(payments_df["payment_sequential"]),
                        _to_str_or_none(payments_df["payment_type"]),
                        _to_int_or_none(payments_df["payment_installments"]),
                        payments_df["payment_value"].astype(float).tolist(),
                    )
                ),
            )

            counts["order_reviews"] = _copy_rows(
                cur,
                "order_reviews",
                [
                    "review_id",
                    "order_id",
                    "review_score",
                    "review_creation_ts",
                    "review_answer_ts",
                ],
                list(
                    zip(
                        _to_str_or_none(reviews_df["review_id"]),
                        _to_str_or_none(reviews_df["order_id"]),
                        _to_int_or_none(reviews_df["review_score"]),
                        _to_ts_or_none(reviews_df["review_creation_date"]),
                        _to_ts_or_none(reviews_df["review_answer_timestamp"]),
                    )
                ),
            )

            # Populate denormalized JSONB table inside PostgreSQL for benchmark comparison
            cur.execute(
                """
                INSERT INTO orders_jsonb_denorm (order_id, order_doc)
                SELECT
                    o.order_id,
                    jsonb_build_object(
                        'order_id', o.order_id,
                        'order_status', o.order_status,
                        'purchase_ts', o.purchase_ts,
                        'approved_ts', o.approved_ts,
                        'delivered_customer_ts', o.delivered_customer_ts,
                        'estimated_delivery_ts', o.estimated_delivery_ts,
                        'customer_state', c.state,
                        'customer_zip_prefix', c.zip_code_prefix,
                        'item_count', COALESCE(oi.item_count, 0),
                        'total_price', COALESCE(oi.total_price, 0),
                        'total_freight', COALESCE(oi.total_freight, 0),
                        'total_weight_g', COALESCE(oi.total_weight_g, 0),
                        'distinct_sellers', COALESCE(oi.distinct_sellers, 0),
                        'same_state_items', COALESCE(oi.same_state_items, 0),
                        'max_installments', COALESCE(op.max_installments, 1),
                        'total_payment_value', COALESCE(op.total_payment_value, 0)
                    )
                FROM orders o
                JOIN customers c ON c.customer_id = o.customer_id
                LEFT JOIN (
                    SELECT
                        i.order_id,
                        COUNT(*) AS item_count,
                        SUM(i.price) AS total_price,
                        SUM(i.freight_value) AS total_freight,
                        SUM(COALESCE(p.weight_g, 0)) AS total_weight_g,
                        COUNT(DISTINCT i.seller_id) AS distinct_sellers,
                        SUM(CASE WHEN s.state = c2.state THEN 1 ELSE 0 END) AS same_state_items
                    FROM order_items i
                    JOIN orders o2 ON o2.order_id = i.order_id
                    JOIN customers c2 ON c2.customer_id = o2.customer_id
                    JOIN products p ON p.product_id = i.product_id
                    JOIN sellers s ON s.seller_id = i.seller_id
                    GROUP BY i.order_id
                ) oi ON oi.order_id = o.order_id
                LEFT JOIN (
                    SELECT
                        order_id,
                        MAX(payment_installments) AS max_installments,
                        SUM(payment_value) AS total_payment_value
                    FROM order_payments
                    GROUP BY order_id
                ) op ON op.order_id = o.order_id;
                """
            )
            counts["orders_jsonb_denorm"] = cur.rowcount

        conn.commit()

    for table_name, n_rows in counts.items():
        print(f"Loaded {table_name}: {n_rows:,} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load Olist CSVs into PostgreSQL.")
    parser.add_argument("--reset", action="store_true", help="Drop and recreate schema before loading.")
    args = parser.parse_args()
    load_database(reset_schema=args.reset)
