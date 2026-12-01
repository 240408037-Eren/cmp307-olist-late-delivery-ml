-- SQL Feature Extraction Query (Normalized 3NF Relational Schema)
-- Pulls order-level features directly from PostgreSQL without reading CSVs.

WITH payment_agg AS (
    SELECT
        order_id,
        MAX(payment_installments) AS max_installments,
        SUM(payment_value) AS total_payment_value,
        (ARRAY_AGG(payment_type ORDER BY payment_sequential ASC))[1] AS primary_payment_type
    FROM order_payments
    GROUP BY order_id
)
SELECT
    o.order_id,
    c.state AS customer_state,
    EXTRACT(MONTH FROM o.purchase_ts)::INT AS purchase_month,
    EXTRACT(DOW FROM o.purchase_ts)::INT AS purchase_dow,
    EXTRACT(EPOCH FROM (o.estimated_delivery_ts - o.purchase_ts)) / 86400.0 AS estimated_window_days,
    COALESCE(EXTRACT(EPOCH FROM (o.approved_ts - o.purchase_ts)) / 3600.0, 0.0) AS approval_delay_hours,
    COUNT(oi.order_item_id) AS item_count,
    COALESCE(SUM(oi.price), 0.0)::FLOAT AS total_price,
    COALESCE(SUM(oi.freight_value), 0.0)::FLOAT AS total_freight,
    CASE
        WHEN COALESCE(SUM(oi.price), 0) > 0
        THEN (SUM(oi.freight_value) / SUM(oi.price))::FLOAT
        ELSE 0.0
    END AS freight_ratio,
    COALESCE(SUM(COALESCE(p.weight_g, 0)), 0)::FLOAT AS total_weight_g,
    COALESCE(SUM(COALESCE(p.length_cm, 0) * COALESCE(p.height_cm, 0) * COALESCE(p.width_cm, 0)), 0)::FLOAT AS total_volume_cm3,
    COUNT(DISTINCT oi.seller_id) AS distinct_sellers,
    COALESCE(AVG(CASE WHEN s.state = c.state THEN 1.0 ELSE 0.0 END), 0.0)::FLOAT AS same_state_ratio,
    COALESCE(pa.max_installments, 1)::INT AS max_installments,
    COALESCE(pa.total_payment_value, 0.0)::FLOAT AS total_payment_value,
    COALESCE(pa.primary_payment_type, 'credit_card') AS primary_payment_type,
    CASE
        WHEN o.delivered_customer_ts > o.estimated_delivery_ts THEN 1
        ELSE 0
    END AS is_late
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
JOIN order_items oi ON oi.order_id = o.order_id
JOIN products p ON p.product_id = oi.product_id
JOIN sellers s ON s.seller_id = oi.seller_id
LEFT JOIN payment_agg pa ON pa.order_id = o.order_id
WHERE o.order_status = 'delivered'
  AND o.delivered_customer_ts IS NOT NULL
GROUP BY
    o.order_id,
    c.state,
    o.purchase_ts,
    o.approved_ts,
    o.estimated_delivery_ts,
    o.delivered_customer_ts,
    pa.max_installments,
    pa.total_payment_value,
    pa.primary_payment_type;
