"""
Phase 1, step 3: predict customer lifetime value over the horizon.

    python -m src.models.train_clv

WHY TWEEDIE
-----------
Look at the CLV distribution: roughly 60% of customers spend exactly zero in
the next six months, and the rest form a long right tail where a handful spend
tens of thousands. That shape breaks ordinary regression.

  * Squared error (the default) assumes symmetric, roughly normal residuals.
    It will happily predict negative revenue and gets dragged around by the
    tail.
  * Log-transforming the target fails on the zeros -- log(0) is undefined, and
    the usual log(1+y) patch distorts the small values that make up most of
    the data.

Tweedie handles exactly this: a point mass at zero plus a continuous positive
tail. It is the standard choice for insurance claims and retail spend, for the
same reason. `tweedie_variance_power` around 1.5 sits between Poisson (1.0,
counts) and Gamma (2.0, positive continuous).

Evaluated with MAE and Spearman rather than R-squared. R-squared on a
long-tailed target mostly measures how well you predicted the few whales, and
the ranking is what the business uses.
"""

import os
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore", category=UserWarning)
load_dotenv()

CUTOFF = os.getenv("CUTOFF_DATE", "2011-06-09")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_DIR = Path("models")
SEED = 42

DROP_COLS = ["customer_id", "cutoff_date", "label_churn", "label_clv"]
CATEGORICAL = ["country"]

PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.5,
    "metric": "tweedie",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "seed": SEED,
}


def engine():
    return create_engine(
        f"postgresql+psycopg2://{os.environ['POSTGRES_USER']}:"
        f"{os.environ['POSTGRES_PASSWORD']}@{os.environ['POSTGRES_HOST']}:"
        f"{os.environ['POSTGRES_PORT']}/{os.environ['POSTGRES_DB']}"
    )


def load_features() -> pd.DataFrame:
    with engine().connect() as conn:
        df = pd.read_sql(text("SELECT * FROM mart.customer_features"), conn)
    if df.empty:
        raise SystemExit("mart.customer_features is empty -- run build_features first")
    return df


def prepare(df: pd.DataFrame):
    y = pd.to_numeric(df["label_clv"], errors="coerce").astype("float64").clip(lower=0)
    X = df.drop(columns=DROP_COLS)
    for col in X.columns:
        if col in CATEGORICAL:
            X[col] = X[col].astype("category")
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    return X, y


def value_decile_table(y_true, y_pred) -> pd.DataFrame:
    """Rank customers by predicted value; does actual value follow?

    This is the question that matters: if we act on the top decile, are they
    really the valuable ones?
    """
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred)})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), 10,
                          labels=range(10, 0, -1)).astype(int)
    return (d.groupby("decile")
              .agg(customers=("y", "size"),
                   mean_actual=("y", "mean"),
                   mean_predicted=("p", "mean"),
                   total_actual=("y", "sum"))
              .reset_index()
              .sort_values("decile"))


def train(df: pd.DataFrame, log_to_mlflow: bool = True):
    X, y = prepare(df)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.25, random_state=SEED
    )
    zero_share = (y == 0).mean()
    print(f"train {len(X_train):,}   valid {len(X_valid):,}   "
          f"zero-CLV {zero_share:.1%}   mean {y.mean():,.2f}   "
          f"max {y.max():,.2f}")

    dtrain = lgb.Dataset(X_train, y_train, categorical_feature=CATEGORICAL)
    dvalid = lgb.Dataset(X_valid, y_valid, reference=dtrain)

    model = lgb.train(
        PARAMS, dtrain,
        num_boost_round=1500,
        valid_sets=[dtrain, dvalid],
        valid_names=["train", "valid"],
        callbacks=[lgb.early_stopping(50, verbose=False),
                   lgb.log_evaluation(200)],
    )

    p_valid = np.clip(model.predict(X_valid, num_iteration=model.best_iteration), 0, None)
    p_train = np.clip(model.predict(X_train, num_iteration=model.best_iteration), 0, None)

    rho = spearmanr(y_valid, p_valid).statistic
    metrics = {
        "valid_mae": mean_absolute_error(y_valid, p_valid),
        "train_mae": mean_absolute_error(y_train, p_train),
        "valid_spearman": float(rho),
        "valid_mean_actual": float(y_valid.mean()),
        "valid_mean_predicted": float(p_valid.mean()),
        "best_iteration": model.best_iteration,
    }

    print("\nmetrics")
    print(f"  valid MAE          {metrics['valid_mae']:>12,.2f}")
    print(f"  train MAE          {metrics['train_mae']:>12,.2f}")
    print(f"  valid Spearman     {metrics['valid_spearman']:>12.4f}   "
          "(ranking quality -- the number that matters)")
    print(f"  mean actual        {metrics['valid_mean_actual']:>12,.2f}")
    print(f"  mean predicted     {metrics['valid_mean_predicted']:>12,.2f}   "
          "(should be close to actual -- total revenue must add up)")

    dec = value_decile_table(y_valid, p_valid)
    print("\nvalue decile (1 = highest predicted value)")
    print("  dec      n   mean actual   mean pred     total actual")
    for _, r in dec.iterrows():
        print(f"  {int(r.decile):3d}  {int(r.customers):5d}   "
              f"{r.mean_actual:11,.0f}   {r.mean_predicted:9,.0f}   "
              f"{r.total_actual:14,.0f}")

    top = dec[dec.decile == 1].total_actual.iloc[0]
    print(f"\n  top decile holds {top / dec.total_actual.sum():.0%} "
          "of all actual revenue in the window")

    imp = (pd.DataFrame({"feature": model.feature_name(),
                         "gain": model.feature_importance("gain")})
             .sort_values("gain", ascending=False).reset_index(drop=True))
    imp["share"] = imp["gain"] / imp["gain"].sum()
    print("\nfeature importance (gain)")
    for _, r in imp.head(10).iterrows():
        print(f"  {r.feature:20s} {r['share']:6.1%}  {'#' * int(r['share'] * 60)}")

    if log_to_mlflow:
        _log_mlflow(model, metrics, imp, dec, X)

    MODEL_DIR.mkdir(exist_ok=True)
    model.save_model(MODEL_DIR / "clv_lgbm.txt")
    print(f"\nsaved {MODEL_DIR / 'clv_lgbm.txt'}")
    return model, metrics


def _log_mlflow(model, metrics, imp, dec, X):
    try:
        import mlflow
        import mlflow.lightgbm

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("clv")
        with mlflow.start_run(run_name=f"tweedie_cutoff_{CUTOFF}"):
            mlflow.log_params({**PARAMS, "cutoff_date": CUTOFF,
                               "n_features": X.shape[1], "n_rows": len(X)})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for name, frame in [("feature_importance", imp), ("value_decile", dec)]:
                path = f"{name}.csv"
                frame.to_csv(path, index=False)
                mlflow.log_artifact(path)
                os.remove(path)
            mlflow.lightgbm.log_model(model, "model")
        print(f"\nlogged to MLflow at {MLFLOW_URI}  (experiment: clv)")
    except Exception as e:
        print(f"\nMLflow logging skipped: {type(e).__name__}: {e}")


def main():
    train(load_features(), log_to_mlflow=True)


if __name__ == "__main__":
    main()
