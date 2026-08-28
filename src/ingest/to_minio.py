"""
Step 1 of the pipeline: land the source file in object storage.

    python -m src.ingest.to_minio --file data/online_retail_II.xlsx

The .xlsx has two sheets ("Year 2009-2010", "Year 2010-2011"). Each is written
as its own Parquet partition, so the raw bucket mirrors how a real ingestion
would land daily/monthly files rather than one blob.

Nothing is CLEANED here. Raw means raw -- if you ever change a business rule,
you replay from this bucket instead of re-downloading.

Two things are normalised, both structural rather than business decisions:

1. Column names. The source uses CamelCase ("StockCode", "InvoiceDate").
   Lowercasing alone gives "stockcode", which does not match the database
   schema. An explicit rename map fixes this and, more importantly, fails
   loudly if the source ever changes shape.

2. Identifier types. Parquet is a *typed* format: one type per column. Excel
   has no such rule, so `invoice` mixes integers (489434) with strings
   ('C489449' for cancellations), and `stock_code` mixes 85048 with '79323P'.
   Both are identifiers -- you never do arithmetic on an invoice number -- so
   the correct type is string in every case.
"""

import argparse
import io
import os
from pathlib import Path

import boto3
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

RAW_BUCKET = "raw"
PREFIX = "online_retail_ii"

# Source header -> the name used everywhere downstream.
# Keys are already lowercased/space-stripped when this is applied.
COLUMN_RENAMES = {
    "invoiceno": "invoice",
    "stockcode": "stock_code",
    "invoicedate": "invoice_date",
    "unitprice": "unit_price",
    "customerid": "customer_id",
    "customer_id": "customer_id",
}

# Columns that must exist after renaming, or nothing downstream will work.
REQUIRED = {
    "invoice", "stock_code", "description", "quantity",
    "invoice_date", "price", "customer_id", "country",
}

# Identifier columns: mixed int/str in the source, always string downstream.
ID_COLUMNS = ["invoice", "stock_code", "description", "country"]


def s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.environ["MINIO_ENDPOINT"],
        aws_access_key_id=os.environ["MINIO_ROOT_USER"],
        aws_secret_access_key=os.environ["MINIO_ROOT_PASSWORD"],
    )


def as_id_string(value):
    """Render an identifier as a string without inventing a decimal point.

    str(489434.0) would give '489434.0', which silently breaks every join
    against this column later. Integral floats are formatted as integers.
    """
    if pd.isna(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, strip, then apply the explicit rename map."""
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns=COLUMN_RENAMES)

    missing = REQUIRED - set(df.columns)
    if missing:
        raise SystemExit(
            f"Source file is not the shape this pipeline expects.\n"
            f"  missing: {sorted(missing)}\n"
            f"  found:   {sorted(df.columns)}\n"
            f"Add the mapping to COLUMN_RENAMES in this file."
        )
    return df


def normalise_types(df: pd.DataFrame) -> pd.DataFrame:
    """Force identifier columns to string so Parquet has one type per column."""
    for col in ID_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(as_id_string).astype("string")

    # Safety net: any object column still holding a mix of types will break
    # the Parquet write. Cast it to string and say so, rather than crashing.
    for col in df.columns:
        if df[col].dtype == "object":
            kinds = {type(v).__name__ for v in df[col].dropna().head(5000)}
            if len(kinds) > 1:
                print(f"    note: column '{col}' had mixed types {sorted(kinds)}"
                      f" -> cast to string")
                df[col] = df[col].map(as_id_string).astype("string")
    return df


def main(path: Path) -> None:
    if not path.exists():
        raise SystemExit(
            f"{path} not found.\n"
            "Download online_retail_II.xlsx from "
            "https://archive.ics.uci.edu/dataset/502/online+retail+ii "
            "and put it in data/"
        )

    client = s3_client()
    print(f"reading {path} (openpyxl is slow on 43MB, give it a minute)...")
    sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")

    for sheet_name, df in sheets.items():
        df = normalise_columns(df)
        df = normalise_types(df)

        partition = sheet_name.strip().replace(" ", "_").lower()
        key = f"{PREFIX}/sheet={partition}/data.parquet"

        buf = io.BytesIO()
        df.to_parquet(buf, index=False, engine="pyarrow")
        buf.seek(0)
        client.put_object(Bucket=RAW_BUCKET, Key=key, Body=buf.getvalue())

        print(f"  uploaded s3://{RAW_BUCKET}/{key}  ({len(df):,} rows)")

    print("done. check http://localhost:9001 to see the objects.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/online_retail_II.xlsx", type=Path)
    main(ap.parse_args().file)
