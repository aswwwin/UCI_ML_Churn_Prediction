"""
Phase 1, step 4: score every customer and write the results back to Postgres.

    python -m src.models.score_customers

This is where the two models become one business answer.

    revenue_at_risk = P(churn) x predicted_CLV

That multiplication is why calibration mattered in training. If the churn
model says 0.8 for a group that actually churns 50% of the time, every revenue
figure downstream is inflated by 60% -- and nobody would notice, because the
number still looks plausible.

SEGMENTS
--------
Customers are placed in quadrants by churn risk and predicted value, split at
the medians. Each quadrant implies a different action, which is the point --
a churn probability on its own tells a retention team nothing about what to do.

                  high value
                       |
      At Risk          |     Champions
   (act first)         |   (protect, upsell)
    -------------------+-------------------  high risk ->
      Lost Cause       |     Steady
   (do not spend)      |   (nurture cheaply)
                       |
                   low value

The medians are a deliberate simplification. A real deployment would set the
thresholds from the cost of an intervention versus the value saved, which is a
business decision rather than a statistical one.
"""

import os
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

MODEL_DIR = Path("models")
CUTOFF = os.getenv("CUTOFF_DATE", "2011-06-09")
MODEL_VERSION = f"phase1_{CUTOFF}"

DROP_COLS = ["customer_id", "cutoff_date", "label_churn", "label_clv"]
CATEGORICAL = ["country"]


def engine():
    return create_engine(
        f"postgresql+psycopg2://{os.environ['POSTGRES_USER']}:"
        f"{os.environ['POSTGRES_PASSWORD']}@{os.environ['POSTGRES_HOST']}:"
        f"{os.environ['POSTGRES_PORT']}/{os.environ['POSTGRES_DB']}"
    )


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    for col in X.columns:
        if col in CATEGORICAL:
            X[col] = X[col].astype("category")
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    return X


def assign_segment(churn: np.ndarray, clv: np.ndarray) -> np.ndarray:
    churn_hi = churn >= np.median(churn)
    value_hi = clv >= np.median(clv)
    seg = np.full(len(churn), "Steady", dtype=object)
    seg[value_hi & churn_hi] = "At Risk"
    seg[value_hi & ~churn_hi] = "Champion"
    seg[~value_hi & churn_hi] = "Lost Cause"
    seg[~value_hi & ~churn_hi] = "Steady"
    return seg


def main() -> None:
    churn_path = MODEL_DIR / "churn_lgbm.txt"
    clv_path = MODEL_DIR / "clv_lgbm.txt"
    for p in (churn_path, clv_path):
        if not p.exists():
            raise SystemExit(f"{p} not found -- train the models first")

    eng = engine()
    with eng.connect() as conn:
        df = pd.read_sql(text("SELECT * FROM mart.customer_features"), conn)
    print(f"scoring {len(df):,} customers")

    X = prepare(df)
    churn_model = lgb.Booster(model_file=str(churn_path))
    clv_model = lgb.Booster(model_file=str(clv_path))

    churn_p = churn_model.predict(X)
    clv_p = np.clip(clv_model.predict(X), 0, None)

    out = pd.DataFrame({
        "customer_id": df["customer_id"],
        "scored_at": datetime.utcnow(),
        "model_version": MODEL_VERSION,
        "churn_probability": churn_p.round(5),
        "predicted_clv": clv_p.round(4),
        "segment": assign_segment(churn_p, clv_p),
    })

    # revenue_at_risk is a GENERATED column in Postgres -- computed by the
    # database from the two columns above, so it can never drift out of sync
    # with them. Not inserted here on purpose.
    with eng.begin() as conn:
        conn.execute(text("DELETE FROM mart.predictions WHERE model_version = :v"),
                     {"v": MODEL_VERSION})
    out.to_sql("predictions", eng, schema="mart",
               if_exists="append", index=False, chunksize=5000, method="multi")

    with eng.connect() as conn:
        summary = pd.read_sql(text("""
            SELECT segment,
                   count(*)                        AS customers,
                   round(avg(churn_probability),3) AS avg_churn,
                   round(avg(predicted_clv),2)     AS avg_clv,
                   round(sum(revenue_at_risk),2)   AS revenue_at_risk
            FROM mart.predictions
            WHERE model_version = :v
            GROUP BY segment
            ORDER BY revenue_at_risk DESC NULLS LAST
        """), conn, params={"v": MODEL_VERSION})
        total = pd.read_sql(text("""
            SELECT round(sum(revenue_at_risk),2) AS total_at_risk,
                   round(sum(predicted_clv),2)   AS total_predicted
            FROM mart.predictions WHERE model_version = :v
        """), conn, params={"v": MODEL_VERSION}).iloc[0]

    print("\nsegments")
    print(summary.to_string(index=False))
    pct = 100 * float(total.total_at_risk) / float(total.total_predicted)
    print(f"\ntotal predicted revenue next {os.getenv('HORIZON_DAYS','183')} days: "
          f"{float(total.total_predicted):>14,.2f}")
    print(f"of which at risk from churn:            "
          f"{float(total.total_at_risk):>14,.2f}  ({pct:.1f}%)")
    print("\nmart.predictions is ready -- start the dashboard next.")


if __name__ == "__main__":
    main()
