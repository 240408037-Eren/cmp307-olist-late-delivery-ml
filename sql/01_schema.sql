-- CMP307 Database Management Systems - Term Project
-- 3NF Relational Schema for Olist E-Commerce + Two-Way ML Integration

DROP TABLE IF EXISTS order_risk_predictions CASCADE;
DROP TABLE IF EXISTS ml_model_runs CASCADE;
DROP TABLE IF EXISTS orders_jsonb_denorm CASCADE;
DROP TABLE IF EXISTS order_reviews CASCADE;
DROP TABLE IF EXISTS order_payments CASCADE;
DROP TABLE IF EXISTS order_items CASCADE;
DROP TABLE IF EXISTS orders CASCADE;
DROP TABLE IF EXISTS products CASCADE;
DROP TABLE IF EXISTS product_categories CASCADE;
DROP TABLE IF EXISTS sellers CASCADE;
DROP TABLE IF EXISTS customers CASCADE;

CREATE TABLE product_categories (
    category_name_pt VARCHAR(100) PRIMARY KEY,
    category_name_en VARCHAR(100) NOT NULL
);

CREATE TABLE products (
    product_id VARCHAR(32) PRIMARY KEY,
    category_name_pt VARCHAR(100) REFERENCES product_categories(category_name_pt),
    name_length INT,
    description_length INT,
    photos_qty INT,
    weight_g INT,
    length_cm INT,
    height_cm INT,
    width_cm INT
);

CREATE TABLE customers (
    customer_id VARCHAR(32) PRIMARY KEY,
    customer_unique_id VARCHAR(32) NOT NULL,
    zip_code_prefix VARCHAR(10),
    city VARCHAR(100),
    state CHAR(2) NOT NULL
);

CREATE TABLE sellers (
    seller_id VARCHAR(32) PRIMARY KEY,
    zip_code_prefix VARCHAR(10),
    city VARCHAR(100),
    state CHAR(2) NOT NULL
);

CREATE TABLE orders (
    order_id VARCHAR(32) PRIMARY KEY,
    customer_id VARCHAR(32) NOT NULL REFERENCES customers(customer_id),
    order_status VARCHAR(20) NOT NULL,
    purchase_ts TIMESTAMP NOT NULL,
    approved_ts TIMESTAMP,
    delivered_carrier_ts TIMESTAMP,
    delivered_customer_ts TIMESTAMP,
    estimated_delivery_ts TIMESTAMP NOT NULL
);

CREATE TABLE order_items (
    order_id VARCHAR(32) NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    order_item_id INT NOT NULL,
    product_id VARCHAR(32) NOT NULL REFERENCES products(product_id),
    seller_id VARCHAR(32) NOT NULL REFERENCES sellers(seller_id),
    shipping_limit_ts TIMESTAMP NOT NULL,
    price NUMERIC(10, 2) NOT NULL,
    freight_value NUMERIC(10, 2) NOT NULL,
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE order_payments (
    order_id VARCHAR(32) NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    payment_sequential INT NOT NULL,
    payment_type VARCHAR(30) NOT NULL,
    payment_installments INT NOT NULL,
    payment_value NUMERIC(10, 2) NOT NULL,
    PRIMARY KEY (order_id, payment_sequential)
);

CREATE TABLE order_reviews (
    review_id VARCHAR(32) NOT NULL,
    order_id VARCHAR(32) NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    review_score SMALLINT NOT NULL CHECK (review_score BETWEEN 1 AND 5),
    review_creation_ts TIMESTAMP,
    review_answer_ts TIMESTAMP,
    PRIMARY KEY (review_id, order_id)
);

-- Two-way ML integration tables
CREATE TABLE ml_model_runs (
    run_id SERIAL PRIMARY KEY,
    model_name VARCHAR(80) NOT NULL,
    feature_source VARCHAR(40) NOT NULL,
    train_rows INT NOT NULL,
    test_rows INT NOT NULL,
    accuracy NUMERIC(6, 4) NOT NULL,
    precision_score NUMERIC(6, 4) NOT NULL,
    recall_score NUMERIC(6, 4) NOT NULL,
    f1_score NUMERIC(6, 4) NOT NULL,
    roc_auc NUMERIC(6, 4) NOT NULL,
    sql_extract_ms NUMERIC(10, 2) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE TABLE order_risk_predictions (
    prediction_id SERIAL PRIMARY KEY,
    order_id VARCHAR(32) NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    run_id INT NOT NULL REFERENCES ml_model_runs(run_id) ON DELETE CASCADE,
    late_probability NUMERIC(6, 4) NOT NULL,
    predicted_late BOOLEAN NOT NULL,
    risk_tier VARCHAR(10) NOT NULL CHECK (risk_tier IN ('LOW', 'MEDIUM', 'HIGH')),
    predicted_at TIMESTAMP NOT NULL DEFAULT NOW(),
    UNIQUE (order_id, run_id)
);

-- Denormalized JSONB table for data-structure query performance benchmark
CREATE TABLE orders_jsonb_denorm (
    order_id VARCHAR(32) PRIMARY KEY,
    order_doc JSONB NOT NULL
);

-- Indexes for foreign keys, ML feature joins, and prediction lookups
CREATE INDEX idx_orders_customer_id ON orders(customer_id);
CREATE INDEX idx_orders_status_purchase ON orders(order_status, purchase_ts);
CREATE INDEX idx_order_items_product_id ON order_items(product_id);
CREATE INDEX idx_order_items_seller_id ON order_items(seller_id);
CREATE INDEX idx_order_payments_order_id ON order_payments(order_id);
CREATE INDEX idx_predictions_run_tier ON order_risk_predictions(run_id, risk_tier);
CREATE INDEX idx_predictions_order_id ON order_risk_predictions(order_id);
