# Customer Intelligence System

End-to-end customer intelligence on 1.07M retail transactions: churn
probability, customer lifetime value, revenue at risk, segments and
recommended actions — built as a production-shaped pipeline rather than a set
of notebooks.

The source data has **no churn label and no CLV column**. Both are constructed
here, which is most of the work.

```
online_retail_II.xlsx → MinIO (S3) → PostgreSQL → feature engineering
    → LightGBM ×2 → MLflow → scored predictions → Streamlit dashboard
```

> **Screenshot goes here.** Add one — it is the first thing anyone looks at.
> `![Dashboard](docs/dashboard.png)`

---

## Results

| Model | Metric | Value |
| --- | --- | --- |
| Churn (LightGBM binary) | Validation ROC-AUC | **0.822** |
| | Validation PR-AUC | 0.777 |
| | Brier score | 0.174 (baseline 0.250) |
| | Top-decile lift | 1.81× (theoretical max 2.08×) |
| CLV (LightGBM Tweedie) | Validation Spearman | **0.602** |
| | Validation MAE | £579 |
| | Revenue in top predicted decile | **65% of total** |

Population: 4,966 customers with purchase history before the cutoff.
Observed churn rate 48.0% over the following 183 days.

---

## How the labels were built

The dataset is raw transaction lines from a UK online retailer, Dec 2009 to
Dec 2011. There is no target variable. Defining one is a modelling decision,
not a data-loading step.

The timeline is split at **2011-06-09**:

```
|<-------- FEATURE WINDOW -------->|<----- LABEL WINDOW ----->|
2009-12-01                    2011-06-09                2011-12-09
      what we know about a customer      what actually happened
```

| Target | Definition |
| --- | --- |
| `label_churn` | Purchased before the cutoff, **zero** purchases in the following 183 days |
| `label_clv` | Net revenue in the following 183 days, floored at zero |
| Revenue at risk | `P(churn) × predicted CLV` |

**Churn is defined by absence, not by an event.** This retailer has no
subscription and no cancellation signal, so churn can only be inferred from a
period of inactivity. The 183-day window is a judgement call: long enough that
a lapsed customer is genuinely gone, short enough to leave 18 months of
history for features. It produces a 48% churn rate — high, but this dataset
contains many one-time wholesale buyers.

### The leakage guard

Every feature reads from a CTE filtered to *before* the cutoff. Both labels
read from a CTE filtered to *after* it. There is no third source, so a feature
cannot see the future without someone editing those two lines:

```sql
pre  AS (SELECT * FROM stg.transactions WHERE invoice_date <  cutoff),
post AS (SELECT * FROM stg.transactions WHERE invoice_date >= cutoff
                                          AND invoice_date <  horizon_end)
```

The build then verifies against the database: no negative recency, no customer
without a pre-cutoff order, recency never exceeding tenure, no negative CLV.
It halts rather than emitting a poisoned feature table.

Sanity check on the result — churn rate by recency decile:

| Decile | Days since last order | Churn rate |
| --- | --- | --- |
| 1 | 1–14 | 17.3% |
| 5 | 90–143 | 45.9% |
| 10 | 394–555 | 86.9% |

Monotonic except for a small inversion at decile 1, which is expected: the most
recent cohort mixes genuine regulars with first-time buyers who ordered once
just before the cutoff and never returned. Recency alone cannot separate them;
frequency and tenure can.

---

## Data decisions

Cleaning removed 24.6% of rows (1,067,371 → 812,297). Each rule is a judgement
call worth stating:

**Cancellations are kept, not dropped.** Invoices prefixed `C` carry negative
quantity. They total **−£1.09M against £17.69M gross — 6.2% of revenue**.
Deleting them (as many published notebooks on this dataset do) silently
inflates every CLV figure. A customer who bought £500 and returned £400 is
worth £100.

**Rows without `customer_id` are dropped** (~22%). Real sales, but
unattributable, and every model here is per-customer. They remain intact in
the `raw` schema for any future analysis that does not need customer identity.

**Identifiers are stored as strings.** `invoice` mixes integers with strings
(`C489449`); `stock_code` mixes `85048` with `79323P`. Parquet rejects
mixed-type columns, which caught this at the storage boundary rather than as a
broken join later. Integral floats are formatted without a decimal point —
`str(489435.0)` would yield `"489435.0"` and silently fail to match `"489435"`.

**Rows with `unit_price <= 0` are dropped** as accounting adjustments.

---

## Modelling choices

### Churn — why not just AUC

`revenue_at_risk = P(churn) × CLV`. That multiplication only means anything if
the probability is calibrated. An uncalibrated model that ranks well produces
plausible-looking revenue figures that are quietly wrong, so the training
output reports Brier score and a calibration table alongside AUC, plus lift by
decile because that is how a retention team consumes the output.

### CLV — why Tweedie

48.2% of customers spend exactly zero in the horizon; the rest form a long
right tail topping out at £180,486. Squared error assumes symmetric residuals
and predicts negative revenue. A log transform dies on the zeros. Tweedie
models a point mass at zero plus a positive continuous tail — the standard
choice for insurance claims and retail spend.

Evaluated on MAE and Spearman rather than R², since R² on a long-tailed target
mostly measures how well a few large accounts were predicted, and ranking is
what gets used.

### Segments

Quadrants split at the medians of churn probability and predicted value:

| Segment | Action |
| --- | --- |
| **At Risk** — high value, high risk | Personal outreach; retention budget belongs here |
| **Champion** — high value, low risk | Do not discount; upsell and loyalty |
| **Steady** — low value, low risk | Automated, low cost |
| **Lost Cause** — low value, high risk | Rarely pays back |

Median thresholds are a placeholder. A real deployment would set them from the
cost of an intervention against the value saved — a business decision, not a
statistical one.

The dashboard's customer table sorts by **revenue at risk, not churn
probability**. A 95%-likely churner worth £20 matters less than a 60%-likely
churner worth £5,000.

---

## Known limitations

Stated plainly, because they are the parts that would matter in production.

**The churn model over-predicts at the low end.** Calibration tracks well
above p ≈ 0.3, but below it the model says 13% for a group that churns 5%.
Since risk is multiplied by CLV, the safest and most valuable customers have
their risk overstated by roughly 2×, inflating the dashboard total. An
isotonic calibration layer is the fix.

**CLV totals read low.** Predicted mean £653 against actual £852. The error is
concentrated almost entirely in the top decile — Tweedie deliberately shrinks
extreme predictions toward the mean, buying accuracy across the other 90% of
customers. Deciles 2–10 track within a few percent.

**CLV is dominated by past spend.** `monetary_total` carries 56% of model gain.
Not leakage (all pre-cutoff, checks pass), but close to "big spenders keep
spending" — honest, and genuinely how CLV behaves, but not a subtle model.

**Validation is a random split, not temporal.** Training on an earlier cutoff
and testing on a later one would be a more honest estimate of production
performance. The feature table is keyed on `(customer_id, cutoff_date)`
specifically so multiple cutoffs can coexist for this.

**Single cutoff date.** All results are conditioned on 2011-06-09. Stability
across cutoffs is untested.

---

## Architecture

| Component | Choice | Why |
| --- | --- | --- |
| Object storage | MinIO | S3-compatible; identical `boto3` code runs against real AWS with one URL change |
| Warehouse | PostgreSQL | `raw` → `stg` → `mart` schemas so cleaning rules can be replayed from the original |
| Format | Parquet, partitioned | Columnar, typed, compressed; typing caught two data bugs at ingest |
| Tracking | MLflow | Postgres backend store, MinIO artifact store — the production pattern, not a local `mlruns/` folder |
| Models | LightGBM | Native categorical and NaN handling; NaNs are informative here (single-order customers have no inter-order gap) |
| Dashboard | Streamlit | Reads stored predictions only — no model code, so displayed numbers cannot drift from what was scored |

---

## Running it

```bash
cp .env.example .env          # set passwords (8+ chars, MinIO requires it)
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

docker compose up -d --build  # postgres :5432, minio :9001, mlflow :5000
docker compose exec -T postgres psql -U ci_user -d retail < sql/01_schema.sql
```

Download `online_retail_II.xlsx` from the
[UCI repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
into `data/`, then:

```bash
python -m src.ingest.to_minio          # xlsx → Parquet → MinIO
python -m src.etl.minio_to_postgres    # MinIO → Postgres, cleaned
python -m src.features.build_features  # 812k rows → 4,966 customer rows
python -m src.models.train_churn
python -m src.models.train_clv
python -m src.models.score_customers
streamlit run dashboard/app.py         # http://localhost:8501
```

---

## Roadmap

- [x] Docker stack, layered schema, ingestion, ETL
- [x] Feature engineering with leakage guard and verification
- [x] Churn classifier, CLV regressor, MLflow tracking
- [x] Scoring, segmentation, dashboard
- [ ] Isotonic calibration of churn probabilities
- [ ] Temporal validation across multiple cutoff dates
- [ ] ALS recommender for the "recommended actions" panel
- [ ] FastAPI prediction endpoint
- [ ] Airflow DAG orchestrating the pipeline on a schedule
- [ ] Tests, CI, feature drift monitoring

---

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii),
UCI Machine Learning Repository (CC BY 4.0). 1,067,371 transaction lines,
5,939 customers, 5,243 products, Dec 2009 – Dec 2011. Not included in this
repository.
