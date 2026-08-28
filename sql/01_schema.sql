-- Run with: make schema
-- Three layers, deliberately separated:
--   raw_*        untouched copy of the source, so you can always replay
--   stg_*        cleaned and typed, business rules applied
--   feat_/pred_  modelling inputs and outputs

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS stg;
CREATE SCHEMA IF NOT EXISTS mart;

-- ---------------------------------------------------------------- raw
DROP TABLE IF EXISTS raw.transactions;
CREATE TABLE raw.transactions (
    invoice       TEXT,
    stock_code    TEXT,
    description   TEXT,
    quantity      INTEGER,
    invoice_date  TIMESTAMP,
    price         NUMERIC(12, 4),
    customer_id   TEXT,          -- TEXT on purpose: has nulls and is an ID, not a number
    country       TEXT,
    source_file   TEXT,          -- which sheet/partition this row came from
    ingested_at   TIMESTAMP DEFAULT now()
);

-- ---------------------------------------------------------------- staging
-- Cancellations (invoice starting with 'C') are kept, not dropped:
-- they carry negative quantity and must reduce net revenue, or CLV is inflated.
DROP TABLE IF EXISTS stg.transactions;
CREATE TABLE stg.transactions (
    line_id       BIGSERIAL PRIMARY KEY,
    invoice       TEXT        NOT NULL,
    stock_code    TEXT        NOT NULL,
    description   TEXT,
    quantity      INTEGER     NOT NULL,
    invoice_date  TIMESTAMP   NOT NULL,
    unit_price    NUMERIC(12, 4) NOT NULL,
    line_revenue  NUMERIC(14, 4) NOT NULL,   -- quantity * unit_price, negative for refunds
    customer_id   TEXT        NOT NULL,
    country       TEXT,
    is_cancellation BOOLEAN   NOT NULL
);
CREATE INDEX idx_stg_customer ON stg.transactions (customer_id);
CREATE INDEX idx_stg_date     ON stg.transactions (invoice_date);
CREATE INDEX idx_stg_stock    ON stg.transactions (stock_code);

-- ---------------------------------------------------------------- mart
-- One row per customer per cutoff date. Keeping cutoff_date as a column
-- lets you regenerate the whole thing at a different date without dropping history.
DROP TABLE IF EXISTS mart.customer_features;
CREATE TABLE mart.customer_features (
    customer_id        TEXT        NOT NULL,
    cutoff_date        DATE        NOT NULL,
    recency_days       INTEGER,
    frequency          INTEGER,
    monetary_total     NUMERIC(14, 4),
    monetary_avg       NUMERIC(14, 4),
    tenure_days        INTEGER,
    distinct_products  INTEGER,
    avg_basket_size    NUMERIC(10, 2),
    return_rate        NUMERIC(6, 4),
    avg_days_between   NUMERIC(10, 2),
    country            TEXT,
    -- labels, populated from the post-cutoff window
    label_churn        SMALLINT,
    label_clv          NUMERIC(14, 4),
    PRIMARY KEY (customer_id, cutoff_date)
);

DROP TABLE IF EXISTS mart.predictions;
CREATE TABLE mart.predictions (
    customer_id      TEXT        NOT NULL,
    scored_at        TIMESTAMP   NOT NULL DEFAULT now(),
    model_version    TEXT        NOT NULL,
    churn_probability NUMERIC(6, 5),
    predicted_clv    NUMERIC(14, 4),
    revenue_at_risk  NUMERIC(14, 4) GENERATED ALWAYS AS
                     (churn_probability * predicted_clv) STORED,
    segment          TEXT,
    PRIMARY KEY (customer_id, scored_at, model_version)
);
