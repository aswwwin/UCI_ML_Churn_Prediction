# Customer Intelligence System

End-to-end customer intelligence on real retail transaction data: churn
probability, customer lifetime value, revenue at risk, segments and product
recommendations — served through an API and a dashboard, all running from one
`docker compose up`.

Built as a single production-shaped system rather than a set of notebooks.

---

## Data

**UCI Online Retail II** — 1,067,371 transaction lines from a UK non-store
online retailer, Dec 2009 to Dec 2011, ~5,900 customers and ~5,200 products.

Download `online_retail_II.xlsx` from
<https://archive.ics.uci.edu/dataset/502/online+retail+ii> and put it in `data/`.
The file is gitignored — the repo never contains the dataset.

The source has **no churn label and no CLV column**. Both are constructed here,
which is the point.

---

## How the labels are defined

Pick a cutoff date. Everything before it builds features; everything after it
builds labels. Default cutoff `2011-06-09`, horizon 183 days.

| Target | Definition |
| --- | --- |
| `label_churn` | Customer purchased before the cutoff and made **zero** purchases in the following 183 days |
| `label_clv` | Net revenue (purchases minus refunds) in the following 183 days |
| Revenue at risk | `P(churn) × predicted CLV`, aggregated |
| Recommendations | Implicit-feedback ALS over the customer × product matrix |

Two rules that everything else depends on:

1. **No feature may touch post-cutoff data.** Every leak inflates offline
   metrics and produces a model that fails in production.
2. **Cancellations are refunds, not sales.** Invoices starting with `C` carry
   negative quantity and must reduce net revenue.

---

## Architecture

```
online_retail_II.xlsx
        │
        ▼
   MinIO (S3-compatible)          raw/  processed/  mlflow/
        │
        ▼
   ETL  (Airflow, phase 4)
        │
        ▼
   PostgreSQL                     raw. → stg. → mart.
        │
        ▼
   Feature engineering            mart.customer_features
        │
        ▼
   LightGBM  ×3                   churn · CLV · recommender
        │
   MLflow  (tracking + registry, artifacts in MinIO)
        │
        ▼
   FastAPI  /predict
        │
        ▼
   Streamlit dashboard
```


## Setup

```bash
cp .env.example .env          # then edit the passwords
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make up                       # postgres :5432, minio :9000/:9001, mlflow :5000
make schema                   # create raw / stg / mart tables
make ingest                   # xlsx -> parquet -> MinIO
make etl                      # MinIO -> Postgres, cleaned
```

Check it worked:

```bash
make psql
\dt stg.*
SELECT count(*) FROM stg.transactions;
```

MinIO console at <http://localhost:9001>, MLflow at <http://localhost:5000>.

---

## Roadmap


- [x] **Phase 0** — Docker Compose stack, schema, ingestion, ETL
- [ ] **Phase 1** — Feature engineering + churn model + a dumb FastAPI endpoint + one Streamlit page. Ugly but end-to-end.
- [ ] **Phase 2** — MLflow tracking, model registry, proper evaluation (PR-AUC, calibration, lift by decile)
- [ ] **Phase 3** — CLV regressor (Tweedie), revenue at risk, RFM segments
- [ ] **Phase 4** — ALS recommender, "recommended actions" panel
- [ ] **Phase 5** — Airflow DAG orchestrating the whole thing on a schedule
- [ ] **Phase 6** — Tests, CI, monitoring (drift on the feature distributions)

---


