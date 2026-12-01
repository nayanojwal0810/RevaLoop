CREATE SCHEMA IF NOT EXISTS raw;

CREATE TABLE IF NOT EXISTS raw.purchase_events (
    dataset_split TEXT NOT NULL,
    event_row_number BIGINT NOT NULL,
    variant_id BIGINT NOT NULL,
    customer_id BIGINT NOT NULL,
    is_returned SMALLINT NOT NULL,
    CONSTRAINT pk_purchase_events PRIMARY KEY (dataset_split, event_row_number),
    CONSTRAINT chk_purchase_events_split CHECK (dataset_split IN ('training', 'testing')),
    CONSTRAINT chk_purchase_events_row_number CHECK (event_row_number > 0),
    CONSTRAINT chk_purchase_events_is_returned CHECK (is_returned IN (0, 1))
);

CREATE TABLE IF NOT EXISTS raw.products (
    dataset_split TEXT NOT NULL,
    variant_id BIGINT NOT NULL,
    product_id BIGINT,
    supplier_ref BIGINT,
    product_type TEXT,
    brand_desc TEXT,
    avg_gbp_price DOUBLE PRECISION,
    avg_discount_value DOUBLE PRECISION,
    sales_per_product BIGINT,
    returns_per_product BIGINT,
    product_return_rate DOUBLE PRECISION,
    CONSTRAINT pk_products PRIMARY KEY (dataset_split, variant_id),
    CONSTRAINT chk_products_split CHECK (dataset_split IN ('training', 'testing'))
);

CREATE TABLE IF NOT EXISTS raw.customers (
    dataset_split TEXT NOT NULL,
    customer_id BIGINT NOT NULL,
    year_of_birth BIGINT,
    is_male BIGINT,
    shipping_country TEXT,
    premier BIGINT,
    sales_per_customer BIGINT,
    returns_per_customer BIGINT,
    customer_return_rate DOUBLE PRECISION,
    CONSTRAINT pk_customers PRIMARY KEY (dataset_split, customer_id),
    CONSTRAINT chk_customers_split CHECK (dataset_split IN ('training', 'testing'))
);
