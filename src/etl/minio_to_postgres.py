"""
Step 2: pull the raw Parquet back out of MinIO, load it into Postgres,
then apply cleaning rules to build the staging table.

    python -m src.etl.minio_to_postgres

Cleaning rules, and why each one exists:

  * customer_id is null on ~22% of rows. Those are real sales but they cannot
    be attributed to a customer, so they are dropped for customer modelling.
    Note this in your README -- it is the kind of decision an interviewer
    will poke at.
  * Invoices starting with 'C' are cancellations with negative quantity.
    KEPT, because net revenue must account for refunds.
  * StockCodes that are not products (POST, DOT, M, BANK CHARGES, ...) are
    dropped from the recommendation model but kept for revenue.
  * unit_price <= 0 rows are adjustments, not sales. Dropped.
"""

import io
import os

import boto3
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

RAW_BUCKET = "raw"
PREFIX = "online_retail_ii"
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "S", "AMAZONFEE", "BANK CHARGES",
    "C2", "CRUK", "PADS", "B", "GIFT",
}


def s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.environ["MINIO_ENDPOINT"],
        aws_access_key_id=os.environ["MINIO_ROOT_USER"],
        aws_secret_access_key=os.environ["MINIO_ROOT_PASSWORD"],
    )


def engine():
    return create_engine(
        f"postgresql+psycopg2://{os.environ['POSTGRES_USER']}:"
        f"{os.environ['POSTGRES_PASSWORD']}@{os.environ['POSTGRES_HOST']}:"
        f"{os.environ['POSTGRES_PORT']}/{os.environ['POSTGRES_DB']}"
    )


def read_raw() -> pd.DataFrame:
    client = s3_client()
    listing = client.list_objects_v2(Bucket=RAW_BUCKET, Prefix=PREFIX)
    if "Contents" not in listing:
        raise SystemExit("raw bucket is empty -- run src.ingest.to_minio first")

    frames = []
    for obj in listing["Contents"]:
        key = obj["Key"]
        body = client.get_object(Bucket=RAW_BUCKET, Key=key)["Body"].read()
        df = pd.read_parquet(io.BytesIO(body))
        df["source_file"] = key
        frames.append(df)
        print(f"  read s3://{RAW_BUCKET}/{key} ({len(df):,} rows)")

    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)

    df = df.rename(columns={"price": "unit_price", "customer_id": "customer_id"})
    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])

    df["is_cancellation"] = df["invoice"].str.startswith("C")

    df = df[df["customer_id"].notna()].copy()
    df["customer_id"] = df["customer_id"].astype(float).astype(int).astype(str)

    df = df[df["unit_price"] > 0]
    df = df[df["quantity"] != 0]
    df = df.drop_duplicates()

    df["line_revenue"] = df["quantity"] * df["unit_price"]

    keep = [
        "invoice", "stock_code", "description", "quantity", "invoice_date",
        "unit_price", "line_revenue", "customer_id", "country", "is_cancellation",
    ]
    df = df[keep]

    print(f"  cleaned: {before:,} -> {len(df):,} rows "
          f"({100 * (1 - len(df) / before):.1f}% removed)")
    return df


def main() -> None:
    eng = engine()
    raw = read_raw()

    print("loading raw.transactions ...")
    raw.to_sql("transactions", eng, schema="raw",
               if_exists="append", index=False, chunksize=20_000, method="multi")

    print("cleaning ...")
    stg = clean(raw)

    print("loading stg.transactions ...")
    with eng.begin() as conn:
        conn.execute(text("TRUNCATE stg.transactions RESTART IDENTITY"))
    stg.to_sql("transactions", eng, schema="stg",
               if_exists="append", index=False, chunksize=20_000, method="multi")

    with eng.connect() as conn:
        n_cust = conn.execute(
            text("SELECT count(DISTINCT customer_id) FROM stg.transactions")).scalar()
        span = conn.execute(
            text("SELECT min(invoice_date), max(invoice_date) FROM stg.transactions")
        ).fetchone()
    print(f"done. {n_cust:,} customers, {span[0].date()} to {span[1].date()}")


if __name__ == "__main__":
    main()
