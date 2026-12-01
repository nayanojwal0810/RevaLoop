CREATE SCHEMA IF NOT EXISTS analytics;

-- Join on both dataset_split and entity key to preserve split boundaries and unmatched events.
CREATE OR REPLACE VIEW analytics.purchase_details AS
SELECT
    e.dataset_split,
    e.event_row_number,
    e.variant_id,
    e.customer_id,
    e.is_returned,
    p.product_id,
    p.product_type,
    p.brand_desc,
    p.avg_gbp_price,
    p.avg_discount_value,
    c.shipping_country,
    c.premier,
    (p.variant_id IS NOT NULL) AS product_matched,
    (c.customer_id IS NOT NULL) AS customer_matched
FROM raw.purchase_events AS e
LEFT JOIN raw.products AS p
    ON p.dataset_split = e.dataset_split
    AND p.variant_id = e.variant_id
LEFT JOIN raw.customers AS c
    ON c.dataset_split = e.dataset_split
    AND c.customer_id = e.customer_id;
