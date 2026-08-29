"""
Phase 1, step 5: the dashboard.

    streamlit run dashboard/app.py

Reads mart.predictions joined to mart.customer_features. No model code here on
purpose -- the dashboard is a *view* over what the pipeline produced. If it
had to load models and score customers itself, it would be a notebook with
buttons, and the scoring would drift from what is stored in the database.
"""

import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

st.set_page_config(page_title="Customer Intelligence", layout="wide")

SEGMENT_COLOURS = {
    "At Risk": "#d62728",
    "Champion": "#2ca02c",
    "Steady": "#1f77b4",
    "Lost Cause": "#8c8c8c",
}

SEGMENT_ACTIONS = {
    "At Risk": "High value, high churn risk. Personal outreach, retention "
               "offer. This is where a retention budget earns its return.",
    "Champion": "High value, low risk. Do not discount. Upsell, early access, "
                "loyalty perks.",
    "Steady": "Low value, low risk. Keep costs low: automated email, "
              "occasional promotion.",
    "Lost Cause": "Low value, high risk. Spending here rarely pays back. "
                  "Cheapest possible touch, or none.",
}


@st.cache_resource
def get_engine():
    return create_engine(
        f"postgresql+psycopg2://{os.environ['POSTGRES_USER']}:"
        f"{os.environ['POSTGRES_PASSWORD']}@{os.environ['POSTGRES_HOST']}:"
        f"{os.environ['POSTGRES_PORT']}/{os.environ['POSTGRES_DB']}"
    )


@st.cache_data(ttl=300)
def load_scored() -> pd.DataFrame:
    q = """
        SELECT p.customer_id, p.churn_probability, p.predicted_clv,
               p.revenue_at_risk, p.segment, p.model_version,
               f.recency_days, f.frequency, f.monetary_total,
               f.tenure_days, f.country, f.orders_90d, f.return_rate
        FROM mart.predictions p
        JOIN mart.customer_features f USING (customer_id)
        WHERE p.model_version = (
            SELECT model_version FROM mart.predictions
            ORDER BY scored_at DESC LIMIT 1
        )
    """
    with get_engine().connect() as conn:
        df = pd.read_sql(text(q), conn)
    for c in ["churn_probability", "predicted_clv", "revenue_at_risk",
              "monetary_total", "return_rate"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


st.title("Customer Intelligence")

try:
    df = load_scored()
except Exception as e:
    st.error(f"Could not read predictions: {e}")
    st.info("Run `python -m src.models.score_customers` first.")
    st.stop()

if df.empty:
    st.warning("No predictions found. Run `python -m src.models.score_customers`.")
    st.stop()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Filters")
segments = st.sidebar.multiselect(
    "Segment", sorted(df.segment.unique()), default=sorted(df.segment.unique()))
min_risk = st.sidebar.slider("Minimum churn probability", 0.0, 1.0, 0.0, 0.05)
countries = st.sidebar.multiselect(
    "Country", sorted(df.country.dropna().unique()), default=[])

view = df[df.segment.isin(segments) & (df.churn_probability >= min_risk)]
if countries:
    view = view[view.country.isin(countries)]

st.sidebar.caption(f"{len(view):,} of {len(df):,} customers")
st.sidebar.caption(f"model: `{df.model_version.iloc[0]}`")

# ---------------------------------------------------------------- headline
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(view):,}")
c2.metric("Predicted revenue", f"£{view.predicted_clv.sum():,.0f}")
c3.metric("Revenue at risk", f"£{view.revenue_at_risk.sum():,.0f}",
          delta=f"{100 * view.revenue_at_risk.sum() / max(view.predicted_clv.sum(), 1):.0f}% of total",
          delta_color="inverse")
c4.metric("Mean churn probability", f"{view.churn_probability.mean():.1%}")

st.caption(
    "Revenue at risk = churn probability x predicted CLV, summed. It is an "
    "expected value, not a forecast of what will be lost -- retention action "
    "is what changes it."
)

# ---------------------------------------------------------------- segments
st.subheader("Segments")
left, right = st.columns([3, 2])

seg = (view.groupby("segment")
           .agg(customers=("customer_id", "size"),
                revenue_at_risk=("revenue_at_risk", "sum"),
                predicted_clv=("predicted_clv", "sum"),
                avg_churn=("churn_probability", "mean"))
           .reset_index()
           .sort_values("revenue_at_risk", ascending=False))

with left:
    fig = px.scatter(
        view.sample(min(len(view), 3000), random_state=0),
        x="churn_probability", y="predicted_clv", color="segment",
        color_discrete_map=SEGMENT_COLOURS, opacity=0.6,
        labels={"churn_probability": "Churn probability",
                "predicted_clv": "Predicted CLV (£)"},
        hover_data=["customer_id", "country", "frequency"],
    )
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
    fig.update_yaxes(type="log")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("CLV on a log scale — a handful of wholesale accounts are "
               "orders of magnitude larger than the rest.")

with right:
    fig2 = px.bar(seg, x="revenue_at_risk", y="segment", orientation="h",
                  color="segment", color_discrete_map=SEGMENT_COLOURS,
                  labels={"revenue_at_risk": "Revenue at risk (£)", "segment": ""})
    fig2.update_layout(height=420, showlegend=False,
                       margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------------- actions
st.subheader("Recommended actions")
for _, r in seg.iterrows():
    with st.expander(
        f"**{r.segment}** — {int(r.customers):,} customers, "
        f"£{r.revenue_at_risk:,.0f} at risk"
    ):
        st.write(SEGMENT_ACTIONS.get(r.segment, ""))
        a, b, c = st.columns(3)
        a.metric("Avg churn probability", f"{r.avg_churn:.1%}")
        b.metric("Predicted revenue", f"£{r.predicted_clv:,.0f}")
        c.metric("Revenue at risk", f"£{r.revenue_at_risk:,.0f}")

# ---------------------------------------------------------------- table
st.subheader("Customers by revenue at risk")
st.caption("The call list. Sorted by expected money lost, not by churn "
           "probability — a 95% likely churner worth £20 matters less than a "
           "60% likely churner worth £5,000.")

table = (view.sort_values("revenue_at_risk", ascending=False)
             .head(200)
             [["customer_id", "segment", "churn_probability", "predicted_clv",
               "revenue_at_risk", "recency_days", "frequency",
               "monetary_total", "country"]])

st.dataframe(
    table,
    use_container_width=True, hide_index=True,
    column_config={
        "churn_probability": st.column_config.ProgressColumn(
            "Churn risk", min_value=0.0, max_value=1.0, format="%.2f"),
        "predicted_clv": st.column_config.NumberColumn(
            "Predicted CLV", format="£%.0f"),
        "revenue_at_risk": st.column_config.NumberColumn(
            "At risk", format="£%.0f"),
        "monetary_total": st.column_config.NumberColumn(
            "Historic spend", format="£%.0f"),
        "recency_days": st.column_config.NumberColumn("Days since order"),
    },
)

st.download_button(
    "Download this list as CSV",
    table.to_csv(index=False).encode(),
    file_name="at_risk_customers.csv",
    mime="text/csv",
)
