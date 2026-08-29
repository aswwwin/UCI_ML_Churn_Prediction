"""
Phase 1, step 2: train the churn model.

    python -m src.models.train_churn

Reads mart.customer_features, trains LightGBM, evaluates honestly, logs
everything to MLflow, and saves the model to disk.

WHAT "HONESTLY" MEANS HERE
--------------------------
ROC-AUC alone is close to useless for this problem. Three additions:

  * PR-AUC, because the classes are imbalanced and precision on the positive
    class is what a retention team actually cares about.
  * Calibration, because "80% likely to churn" should mean 80 out of 100 such
    customers actually churn. An uncalibrated score cannot be multiplied by
    CLV to get revenue at risk -- and that multiplication is the whole point
    of this project.
  * Lift by decile, because that is how the business will use it: "who are the
    top 500 customers to call this week?"

A suspiciously high AUC triggers a loud warning rather than celebration. On
this dataset an honest model lands around 0.80-0.90. Above ~0.97 means a
feature is leaking.
"""

import os
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore", category=UserWarning)
load_dotenv()

CUTOFF = os.getenv("CUTOFF_DATE", "2011-06-09")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_DIR = Path("models")
SEED = 42

# Everything except the identifiers and the labels.
DROP_COLS = ["customer_id", "cutoff_date", "label_churn", "label_clv"]
CATEGORICAL = ["country"]

PARAMS = {
    "objective": "binary",
    "metric": ["auc", "average_precision"],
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
    """Split into X / y, fixing dtypes.

    Postgres NUMERIC arrives as Python Decimal, which LightGBM cannot use.
    Every numeric column is forced to float. `country` becomes a pandas
    category, which LightGBM splits on natively -- no one-hot needed, and no
    silent ordinal encoding that would imply Belgium < Denmark.

    NaNs are left alone on purpose. avg_days_between is null for customers
    with a single order (no gap exists), and that null is informative.
    LightGBM learns a default direction for missing values at each split.
    """
    y = df["label_churn"].astype(int)
    X = df.drop(columns=DROP_COLS)

    for col in X.columns:
        if col in CATEGORICAL:
            X[col] = X[col].astype("category")
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")

    return X, y


def decile_table(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """How the business will actually read this model."""
    d = pd.DataFrame({"y": y_true, "p": y_prob})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), 10,
                          labels=range(10, 0, -1)).astype(int)
    base = d["y"].mean()
    out = (d.groupby("decile")
             .agg(customers=("y", "size"),
                  actual_churn=("y", "mean"),
                  mean_predicted=("p", "mean"))
             .reset_index()
             .sort_values("decile"))
    out["lift"] = out["actual_churn"] / base
    return out


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10):
    d = pd.DataFrame({"y": y_true, "p": y_prob})
    d["bin"] = pd.cut(d["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    return (d.groupby("bin", observed=True)
              .agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
              .reset_index())


def evaluate(y_true, y_prob, label: str) -> dict:
    return {
        f"{label}_roc_auc": roc_auc_score(y_true, y_prob),
        f"{label}_pr_auc": average_precision_score(y_true, y_prob),
        f"{label}_brier": brier_score_loss(y_true, y_prob),
    }


def train(df: pd.DataFrame, log_to_mlflow: bool = True):
    X, y = prepare(df)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    print(f"train {len(X_train):,}   valid {len(X_valid):,}   "
          f"churn rate {y.mean():.1%}   features {X.shape[1]}")

    dtrain = lgb.Dataset(X_train, y_train, categorical_feature=CATEGORICAL)
    dvalid = lgb.Dataset(X_valid, y_valid, reference=dtrain)

    model = lgb.train(
        PARAMS, dtrain,
        num_boost_round=1000,
        valid_sets=[dtrain, dvalid],
        valid_names=["train", "valid"],
        callbacks=[lgb.early_stopping(50, verbose=False),
                   lgb.log_evaluation(100)],
    )

    p_train = model.predict(X_train, num_iteration=model.best_iteration)
    p_valid = model.predict(X_valid, num_iteration=model.best_iteration)

    metrics = {**evaluate(y_train, p_train, "train"),
               **evaluate(y_valid, p_valid, "valid")}
    metrics["best_iteration"] = model.best_iteration

    print("\nmetrics")
    for k in ["train_roc_auc", "valid_roc_auc", "train_pr_auc",
              "valid_pr_auc", "valid_brier"]:
        print(f"  {k:16s} {metrics[k]:.4f}")

    # ---------------- the leakage alarm ----------------
    auc = metrics["valid_roc_auc"]
    if auc > 0.97:
        print("\n" + "!" * 68)
        print("  VALID AUC ABOVE 0.97 -- treat this as a LEAK, not a success.")
        print("  Some feature almost certainly encodes post-cutoff behaviour.")
        print("  Check the top of the importance table below: whichever")
        print("  feature dominates is the one to investigate first.")
        print("!" * 68)
    elif auc < 0.65:
        print("\n  note: AUC below 0.65 -- weaker than expected. Worth checking"
              "\n  that the cutoff leaves enough history to learn from.")

    imp = (pd.DataFrame({"feature": model.feature_name(),
                         "gain": model.feature_importance("gain")})
             .sort_values("gain", ascending=False)
             .reset_index(drop=True))
    imp["share"] = imp["gain"] / imp["gain"].sum()

    print("\nfeature importance (gain)")
    for _, r in imp.head(12).iterrows():
        bar = "#" * int(r["share"] * 60)
        print(f"  {r.feature:20s} {r['share']:6.1%}  {bar}")
    if imp.iloc[0]["share"] > 0.60:
        print(f"\n  note: '{imp.iloc[0].feature}' carries "
              f"{imp.iloc[0]['share']:.0%} of total gain. One dominant feature"
              "\n  is worth a second look -- it is the usual shape of a leak.")

    dec = decile_table(y_valid.values, p_valid)
    print("\nlift by decile (decile 1 = highest predicted risk)")
    print("  dec      n   actual   predicted   lift")
    for _, r in dec.iterrows():
        print(f"  {int(r.decile):3d}  {int(r.customers):5d}   "
              f"{r.actual_churn:6.1%}     {r.mean_predicted:6.1%}   "
              f"{r.lift:5.2f}x")

    cal = calibration_table(y_valid.values, p_valid)
    print("\ncalibration (predicted vs actual -- these should track closely)")
    for _, r in cal.iterrows():
        print(f"  {str(r['bin']):16s} n={int(r.n):5d}  "
              f"pred {r.predicted:5.1%}   actual {r.actual:5.1%}")

    if log_to_mlflow:
        _log_mlflow(model, metrics, imp, dec, cal, X)

    MODEL_DIR.mkdir(exist_ok=True)
    model.save_model(MODEL_DIR / "churn_lgbm.txt")
    pd.Series(list(X.columns)).to_csv(
        MODEL_DIR / "churn_features.csv", index=False, header=["feature"])
    print(f"\nsaved {MODEL_DIR / 'churn_lgbm.txt'}")

    return model, metrics


def _log_mlflow(model, metrics, imp, dec, cal, X):
    """Kept separate so train() can be tested without a running MLflow."""
    try:
        import mlflow
        import mlflow.lightgbm

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("churn")

        with mlflow.start_run(run_name=f"lgbm_cutoff_{CUTOFF}"):
            mlflow.log_params({**PARAMS, "cutoff_date": CUTOFF,
                               "n_features": X.shape[1], "n_rows": len(X)})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for name, frame in [("feature_importance", imp),
                                ("decile_lift", dec),
                                ("calibration", cal)]:
                path = f"{name}.csv"
                frame.to_csv(path, index=False)
                mlflow.log_artifact(path)
                os.remove(path)
            mlflow.lightgbm.log_model(model, "model")
        print(f"\nlogged to MLflow at {MLFLOW_URI}  (experiment: churn)")
    except Exception as e:
        print(f"\nMLflow logging skipped: {type(e).__name__}: {e}")
        print("  the model still trained and saved -- this is not fatal.")


def main():
    train(load_features(), log_to_mlflow=True)


if __name__ == "__main__":
    main()
