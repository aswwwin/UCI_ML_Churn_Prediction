"""
Phase 1, step 1: turn 812k transaction rows into one row per customer.

    python -m src.features.build_features

THE CENTRAL IDEA
----------------
Pick a cutoff date. Split the timeline in two:

    |<------- FEATURE WINDOW ------->|<---- LABEL WINDOW ---->|
    2009-12-01                  2011-06-09              2011-12-09
    what we know about a customer     what actually happened

Features may ONLY look left of the cutoff. Labels may ONLY look right of it.
If a single feature peeks right, the model learns from the future, scores
beautifully offline, and is worthless in production. This is called leakage
and it is the most common way a churn project fails silently.

The guard here is structural, not a matter of remembering: two CTEs, `pre` and
`post`, each filtered by date exactly once. Every feature derives from `pre`.
Every label derives from `post`. There is no third source. `assert_no_leakage()`
then re-checks it against the database afterwards.
"""

import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

CUTOFF = os.getenv("CUTOFF_DATE", "2011-06-09")
HORIZON_DAYS = int(os.getenv("HORIZON_DAYS", "183"))


# --------------------------------------------------------------------------
# The table. Recreated each run so the column set can evolve as you add
# features; `cutoff_date` is part of the primary key so several cutoffs can
# coexist when you validate the model across time periods.
# --------------------------------------------------------------------------
DDL = """
DROP TABLE IF EXISTS mart.customer_features;
CREATE TABLE mart.customer_features (
    customer_id         TEXT           NOT NULL,
    cutoff_date         DATE           NOT NULL,

    -- RFM core
    recency_days        INTEGER,
    frequency           INTEGER,
    monetary_total      NUMERIC(14, 4),
    monetary_avg        NUMERIC(14, 4),

    -- lifecycle
    tenure_days         INTEGER,
    active_span_days    INTEGER,
    avg_days_between    NUMERIC(10, 2),
    std_days_between    NUMERIC(10, 2),

    -- basket behaviour
    distinct_products   INTEGER,
    total_items         INTEGER,
    avg_basket_size     NUMERIC(10, 2),
    avg_unit_price      NUMERIC(10, 4),

    -- returns
    return_rate         NUMERIC(6, 4),
    refund_amount       NUMERIC(14, 4),

    -- short-term momentum (the strongest churn signals, usually)
    orders_90d          INTEGER,
    revenue_90d         NUMERIC(14, 4),
    revenue_prev_90d    NUMERIC(14, 4),
    revenue_trend       NUMERIC(10, 4),

    country             TEXT,

    -- labels, from the LABEL WINDOW only
    label_churn         SMALLINT,
    label_clv           NUMERIC(14, 4),

    PRIMARY KEY (customer_id, cutoff_date)
);
"""


# --------------------------------------------------------------------------
# The feature query. Read the `pre` and `post` CTEs first -- they are the
# entire leakage guard.
# --------------------------------------------------------------------------
FEATURE_SQL = """
WITH params AS (
    SELECT CAST(:cutoff AS date)                                   AS cutoff_date,
           CAST(:cutoff AS date) + (:horizon || ' days')::interval AS horizon_end
),

-- ========== FEATURE WINDOW: strictly before the cutoff ==========
pre AS (
    SELECT t.*
    FROM stg.transactions t
    CROSS JOIN params p
    WHERE t.invoice_date < p.cutoff_date
),

-- ========== LABEL WINDOW: cutoff up to the horizon ==========
post AS (
    SELECT t.*
    FROM stg.transactions t
    CROSS JOIN params p
    WHERE t.invoice_date >= p.cutoff_date
      AND t.invoice_date <  p.horizon_end
),

-- one row per real order, used for the gap calculations
pre_orders AS (
    SELECT customer_id,
           invoice,
           MIN(invoice_date)::date AS order_date,
           SUM(line_revenue)       AS order_revenue,
           SUM(quantity)           AS order_items
    FROM pre
    WHERE NOT is_cancellation
    GROUP BY customer_id, invoice
),

-- days between consecutive orders: is this customer regular or sporadic?
gaps AS (
    SELECT customer_id,
           AVG(gap_days)    AS avg_days_between,
           STDDEV(gap_days) AS std_days_between
    FROM (
        SELECT customer_id,
               order_date - LAG(order_date) OVER (
                   PARTITION BY customer_id ORDER BY order_date
               ) AS gap_days
        FROM pre_orders
    ) g
    WHERE gap_days IS NOT NULL
    GROUP BY customer_id
),

base AS (
    SELECT
        pre.customer_id,
        (p.cutoff_date - MAX(pre.invoice_date)::date)   AS recency_days,
        (p.cutoff_date - MIN(pre.invoice_date)::date)   AS tenure_days,
        (MAX(pre.invoice_date)::date
            - MIN(pre.invoice_date)::date)              AS active_span_days,
        COUNT(DISTINCT pre.invoice)
            FILTER (WHERE NOT pre.is_cancellation)      AS frequency,
        SUM(pre.line_revenue)                           AS monetary_total,
        COUNT(DISTINCT pre.stock_code)                  AS distinct_products,
        SUM(pre.quantity) FILTER (WHERE NOT pre.is_cancellation) AS total_items,
        COUNT(*)                                        AS n_lines,
        COUNT(*) FILTER (WHERE pre.is_cancellation)     AS n_refund_lines,
        COALESCE(SUM(pre.line_revenue)
            FILTER (WHERE pre.is_cancellation), 0)      AS refund_amount,
        -- momentum windows
        COUNT(DISTINCT pre.invoice) FILTER (
            WHERE NOT pre.is_cancellation
              AND pre.invoice_date >= p.cutoff_date - INTERVAL '90 days'
        )                                               AS orders_90d,
        COALESCE(SUM(pre.line_revenue) FILTER (
            WHERE pre.invoice_date >= p.cutoff_date - INTERVAL '90 days'
        ), 0)                                           AS revenue_90d,
        COALESCE(SUM(pre.line_revenue) FILTER (
            WHERE pre.invoice_date >= p.cutoff_date - INTERVAL '180 days'
              AND pre.invoice_date <  p.cutoff_date - INTERVAL '90 days'
        ), 0)                                           AS revenue_prev_90d
    FROM pre
    CROSS JOIN params p
    GROUP BY pre.customer_id, p.cutoff_date
),

-- a customer can order from more than one country; take the most frequent
country_mode AS (
    SELECT DISTINCT ON (customer_id) customer_id, country
    FROM (
        SELECT customer_id, country, COUNT(*) AS n
        FROM pre
        GROUP BY customer_id, country
    ) c
    ORDER BY customer_id, n DESC, country
),

-- ========== LABELS ==========
labels AS (
    SELECT customer_id,
           COUNT(DISTINCT invoice) FILTER (WHERE NOT is_cancellation) AS post_orders,
           SUM(line_revenue)                                          AS post_revenue
    FROM post
    GROUP BY customer_id
)

INSERT INTO mart.customer_features
SELECT
    b.customer_id,
    (SELECT cutoff_date FROM params),

    b.recency_days,
    b.frequency,
    b.monetary_total,
    CASE WHEN b.frequency > 0
         THEN b.monetary_total / b.frequency END                  AS monetary_avg,

    b.tenure_days,
    b.active_span_days,
    g.avg_days_between,
    g.std_days_between,

    b.distinct_products,
    b.total_items,
    CASE WHEN b.frequency > 0
         THEN b.total_items::numeric / b.frequency END            AS avg_basket_size,
    CASE WHEN b.total_items > 0
         THEN b.monetary_total / b.total_items END                AS avg_unit_price,

    CASE WHEN b.n_lines > 0
         THEN b.n_refund_lines::numeric / b.n_lines END           AS return_rate,
    b.refund_amount,

    b.orders_90d,
    b.revenue_90d,
    b.revenue_prev_90d,
    -- ratio of recent to previous quarter; 90 days of nothing after activity
    -- is a strong churn signal. Guarded against divide-by-zero.
    CASE WHEN b.revenue_prev_90d > 0
         THEN b.revenue_90d / b.revenue_prev_90d END              AS revenue_trend,

    cm.country,

    -- churn: no real order in the label window
    CASE WHEN COALESCE(l.post_orders, 0) = 0 THEN 1 ELSE 0 END    AS label_churn,
    -- CLV: net revenue in the label window, floored at zero.
    -- Net, because refunds must count. Floored, because a customer whose only
    -- post-cutoff activity was a refund has value 0, not negative value --
    -- and the Tweedie objective used later requires a non-negative target.
    GREATEST(COALESCE(l.post_revenue, 0), 0)                      AS label_clv

FROM base b
LEFT JOIN gaps         g  ON g.customer_id  = b.customer_id
LEFT JOIN country_mode cm ON cm.customer_id = b.customer_id
LEFT JOIN labels       l  ON l.customer_id  = b.customer_id
WHERE b.frequency > 0;
"""


# --------------------------------------------------------------------------
# Verification. Not optional -- this is what makes the leakage claim credible.
# --------------------------------------------------------------------------
LEAKAGE_CHECKS = {
    "no feature row references a post-cutoff purchase": """
        SELECT count(*) FROM mart.customer_features f
        WHERE f.recency_days < 0
    """,
    "every customer had at least one pre-cutoff order": """
        SELECT count(*) FROM mart.customer_features WHERE frequency < 1
    """,
    "recency never exceeds tenure": """
        SELECT count(*) FROM mart.customer_features
        WHERE recency_days > tenure_days
    """,
    "no negative CLV": """
        SELECT count(*) FROM mart.customer_features WHERE label_clv < 0
    """,
}


def engine():
    return create_engine(
        f"postgresql+psycopg2://{os.environ['POSTGRES_USER']}:"
        f"{os.environ['POSTGRES_PASSWORD']}@{os.environ['POSTGRES_HOST']}:"
        f"{os.environ['POSTGRES_PORT']}/{os.environ['POSTGRES_DB']}"
    )


def assert_no_leakage(conn) -> None:
    print("\nleakage and sanity checks:")
    failed = []
    for label, sql in LEAKAGE_CHECKS.items():
        bad = conn.execute(text(sql)).scalar()
        mark = "ok  " if bad == 0 else "FAIL"
        print(f"  [{mark}] {label}" + (f"  ({bad} rows)" if bad else ""))
        if bad:
            failed.append(label)
    if failed:
        raise SystemExit(f"\nleakage checks failed: {failed}")


def report(conn) -> None:
    row = conn.execute(text("""
        SELECT count(*)                                   AS customers,
               sum(label_churn)                           AS churned,
               round(avg(label_churn)::numeric, 4)        AS churn_rate,
               round(avg(label_clv)::numeric, 2)          AS mean_clv,
               round(sum(label_clv)::numeric, 2)          AS total_clv,
               count(*) FILTER (WHERE label_clv = 0)      AS zero_clv
        FROM mart.customer_features
    """)).fetchone()

    print(f"\n{row.customers:,} customers at cutoff {CUTOFF}")
    print(f"  churned in next {HORIZON_DAYS} days : {row.churned:,} "
          f"({row.churn_rate:.1%})")
    print(f"  mean CLV                     : {row.mean_clv:,.2f}")
    print(f"  total CLV in window          : {row.total_clv:,.2f}")
    print(f"  customers with zero CLV      : {row.zero_clv:,} "
          f"({row.zero_clv / row.customers:.1%})")

    print("\nchurn rate by recency decile (sanity: should rise monotonically)")
    df = pd.read_sql(text("""
        SELECT ntile(10) OVER (ORDER BY recency_days) AS decile,
               recency_days,
               label_churn
        FROM mart.customer_features
    """), conn)
    summary = (df.groupby("decile")
                 .agg(min_recency=("recency_days", "min"),
                      max_recency=("recency_days", "max"),
                      customers=("label_churn", "size"),
                      churn_rate=("label_churn", "mean"))
                 .reset_index())
    for _, r in summary.iterrows():
        bar = "#" * int(r.churn_rate * 40)
        print(f"  {int(r.decile):2d}  {int(r.min_recency):4d}-{int(r.max_recency):4d}d  "
              f"n={int(r.customers):5d}  {r.churn_rate:5.1%}  {bar}")


def main() -> None:
    eng = engine()
    print(f"building features  cutoff={CUTOFF}  horizon={HORIZON_DAYS}d")

    with eng.begin() as conn:
        for stmt in DDL.strip().split(";"):
            if stmt.strip():
                conn.execute(text(stmt))
        conn.execute(text(FEATURE_SQL),
                     {"cutoff": CUTOFF, "horizon": str(HORIZON_DAYS)})

    with eng.connect() as conn:
        assert_no_leakage(conn)
        report(conn)

    print("\nmart.customer_features is ready.")


if __name__ == "__main__":
    main()
