"""Model training, evaluation, leakage check, and fairness report for churn prediction."""

import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prep import clean_customers, load_raw

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


# Generated with Antigravity: split_data performs stratified 75/25 train-test splitting.
def split_data(df, features=FEATURES):
    """Split df[features] and TARGET into stratified train and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )
    return X_train, X_test, y_train, y_test


# Generated with Antigravity: build_pipeline constructs preprocessing + model Pipeline.
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Build a scikit-learn Pipeline with median imputation, scaling, one-hot encoding, and model."""
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


# Generated with Antigravity: evaluate computes rounded classification metrics and confusion matrix.
def evaluate(pipe, X_test, y_test):
    """Evaluate a fitted pipeline on test data and return metrics and confusion matrix."""
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred, pos_label=1, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, pos_label=1, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, pos_label=1, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


# Generated with Antigravity: group_report computes per-group fairness metrics sorted alphabetically.
def group_report(y_true, y_pred, groups):
    """Return a DataFrame of customer counts, churn rates, and recall per group."""
    frame = pd.DataFrame({
        "y_true": pd.Series(y_true).to_numpy(),
        "y_pred": pd.Series(y_pred).to_numpy(),
        "group": pd.Series(groups).to_numpy(),
    })

    rows = []
    for group_name in sorted(frame["group"].unique()):
        sub = frame[frame["group"] == group_name]
        customers = int(len(sub))
        actual_pct = round(float(sub["y_true"].mean() * 100), 1)
        pred_pct = round(float(sub["y_pred"].mean() * 100), 1)
        if int((sub["y_true"] == 1).sum()) == 0:
            group_recall = 0.0
        else:
            group_recall = round(
                float(recall_score(sub["y_true"], sub["y_pred"], pos_label=1, zero_division=0)),
                3,
            )
        rows.append({
            "group": group_name,
            "customers": customers,
            "actual_churn_pct": actual_pct,
            "predicted_churn_pct": pred_pct,
            "recall": group_recall,
        })

    return pd.DataFrame(rows).set_index("group")


def _format_metrics_line(name, result):
    """Format a single readable summary line for a model's evaluation metrics."""
    return (
        f"{name:18s} | acc={result['accuracy']:.3f} "
        f"prec={result['precision']:.3f} rec={result['recall']:.3f} "
        f"f1={result['f1']:.3f} | confusion={result['confusion']}"
    )


# Generated with Antigravity: main runs model training, CV, leakage check, fairness report, and JSON export.
def main():
    """Train and evaluate churn models, run leakage and fairness checks, and save out/metrics.json."""
    df = clean_customers(load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df, features=FEATURES)
    print(f"Train/test rows: {len(X_train)} / {len(X_test)}")

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }

    metrics = {}
    fitted_pipes = {}
    for name, model in models.items():
        pipe = build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL)
        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe
        metrics[name] = evaluate(pipe, X_test, y_test)
        print(_format_metrics_line(name, metrics[name]))

    # Five-fold stratified CV on training rows only for logistic_balanced.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipe = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        numeric=NUMERIC,
        categorical=CATEGORICAL,
    )
    cv_scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1")
    print(f"Balanced logistic 5-fold CV F1: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

    # Separate leakage experiment adding final_bill_raised (post-churn leakage feature).
    leakage_categorical = CATEGORICAL + ["final_bill_raised"]
    leakage_features = NUMERIC + leakage_categorical
    X_train_leak, X_test_leak, y_train_leak, y_test_leak = split_data(df, features=leakage_features)
    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=leakage_categorical,
    )
    leak_pipe.fit(X_train_leak, y_train_leak)
    metrics["leakage"] = evaluate(leak_pipe, X_test_leak, y_test_leak)
    print(_format_metrics_line("leakage (exp)", metrics["leakage"]))

    # Fairness report for logistic_balanced on test predictions by area_type.
    balanced_pred = fitted_pipes["logistic_balanced"].predict(X_test)
    fairness_df = group_report(y_test, balanced_pred, df.loc[X_test.index, "area_type"])
    print("\nFairness report (logistic_balanced by area_type):")
    print(fairness_df.to_string())

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
