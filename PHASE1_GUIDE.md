# Phase 1 — Features, Models, Dashboard

Run these in order, from the project root with `(.venv)` active and Docker up.

```
python -m src.features.build_features     # 812k rows  -> one row per customer
python -m src.models.train_churn          # LightGBM classifier -> models/churn_lgbm.txt
python -m src.models.train_clv            # Tweedie regressor   -> models/clv_lgbm.txt
python -m src.models.score_customers      # both models -> mart.predictions
streamlit run dashboard/app.py            # opens http://localhost:8501
```

MLflow at <http://localhost:5000> will show two experiments, `churn` and `clv`,
with metrics, parameters and artifacts for every run.

---

## What each step does

### 1. build_features

Splits the timeline at `CUTOFF_DATE` (2011-06-09 by default). Features come
only from before it, labels only from after. Two CTEs named `pre` and `post`
enforce this structurally — there is no third source a feature could read
from.

Then it verifies the result: no negative recency, no customer without a
pre-cutoff order, recency never exceeding tenure, no negative CLV. If a check
fails it stops rather than handing you a poisoned table.

**Read the recency decile table it prints.** Churn should rise steadily from
decile 1 to 10. If it does, features and labels are wired correctly. If it is
flat, something is wrong and no model will fix it.

### 2. train_churn

LightGBM binary classifier. Reported with ROC-AUC, PR-AUC, Brier score,
calibration and lift by decile.

- **PR-AUC** because the classes are imbalanced and precision on the positive
  class is what a retention team feels.
- **Calibration** because "80% likely to churn" has to mean 80 out of 100. You
  are about to multiply this number by CLV; an uncalibrated score makes every
  downstream pound wrong.
- **Lift by decile** because that is how the business consumes it: who are the
  top 500 to call this week?

Expect **valid AUC around 0.80–0.90**. Above 0.97 the script prints a leak
warning. Take it seriously — an implausibly good score is the normal symptom
of a feature that saw the future.

### 3. train_clv

Tweedie regression. Around 60% of customers spend exactly zero in the horizon
and the rest form a long right tail. Squared error assumes symmetric residuals
and will predict negative revenue; log-transform dies on the zeros. Tweedie
models a point mass at zero plus a positive tail — the standard choice for
insurance claims and retail spend.

Judged on **MAE and Spearman**, not R². On a long-tailed target R² mostly
measures how well you predicted a few whales. Ranking is what gets used.

Also check `mean predicted` against `mean actual`. They should be close — if
total predicted revenue does not roughly add up, the model is biased and every
aggregate on the dashboard inherits that bias.

### 4. score_customers

Combines them:

```
revenue_at_risk = P(churn) x predicted_CLV
```

Computed by Postgres as a `GENERATED` column, so it can never drift out of
sync with the two inputs.

Customers land in quadrants split at the medians:

| Segment | Meaning | Action |
| --- | --- | --- |
| **At Risk** | High value, high risk | Personal outreach. Retention budget belongs here. |
| **Champion** | High value, low risk | Do not discount. Upsell, loyalty. |
| **Steady** | Low value, low risk | Automated, cheap. |
| **Lost Cause** | Low value, high risk | Rarely pays back. |

Median thresholds are a simplification. A real deployment sets them from the
cost of an intervention versus the value saved — a business decision, not a
statistical one. Worth saying so in your README.

### 5. dashboard

Reads `mart.predictions` joined to `mart.customer_features`. No model code —
it is a view over what the pipeline produced. If the dashboard scored
customers itself, it would be a notebook with buttons and its numbers would
drift from what is stored.

The customer table sorts by **revenue at risk, not churn probability**. A 95%
likely churner worth £20 matters less than a 60% likely churner worth £5,000.
That ordering is the single most business-literate thing in the project.

---

## Troubleshooting

| Message | Fix |
| --- | --- |
| `mart.customer_features is empty` | Run `build_features` first |
| `models/churn_lgbm.txt not found` | Run the two training scripts first |
| `MLflow logging skipped` | MLflow container is down — models still train and save |
| `ModuleNotFoundError` | venv not active: `.venv\Scripts\activate` |
| Dashboard: `Could not read predictions` | Run `score_customers` |
| `relation "mart.predictions" does not exist` | Re-run `sql/01_schema.sql` |

## Commit when it works

```
git add .
git commit -m "Phase 1: features with leakage guard, churn + CLV models, dashboard"
```

## What to write up

The things that separate this from a Kaggle notebook:

- How the churn label was constructed, and why the cutoff sits where it does
- The leakage guard, and what the checks verify
- Why Tweedie for CLV
- Why calibration is load-bearing here, not a nicety
- What "revenue at risk" means as a business number
- Segment thresholds are a business decision, currently set at the median
