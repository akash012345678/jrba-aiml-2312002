"""Data preparation and exploratory data analysis for Malligai Fibernet churn."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path):
    """Load the raw customers CSV with every value kept as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# Generated with Antigravity: _to_strict_int converts string values to whole integers or raises ValueError.
def _to_strict_int(series, column_name):
    """Convert a string Series to integer, raising a clear ValueError on malformed values."""
    numeric = pd.to_numeric(series, errors="coerce")
    invalid_mask = numeric.isna() | (numeric % 1 != 0)
    if invalid_mask.any():
        bad_values = series[invalid_mask].unique().tolist()
        raise ValueError(f"Invalid integer value(s) in column '{column_name}': {bad_values}")
    return numeric.astype(int)


# Generated with Antigravity: clean_customers applies rules R1-R8 on a copy without mutating raw.
def clean_customers(raw):
    """Clean raw customer records using rules R1-R8 and return a new DataFrame."""
    original_columns = list(raw.columns)
    df = raw.copy()

    # R1: Strip leading and trailing spaces from every value.
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    # R2: Convert plan and area_type to Title Case.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly_fee into a whole number by removing Rs and commas.
    cleaned_fee = (
        df["monthly_fee"]
        .str.replace(r"(?i)rs\.?", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = _to_strict_int(cleaned_fee, "monthly_fee")

    # R4: Convert churned Yes/No (case-insensitive) to 1/0 and drop other values.
    churn_map = {"yes": 1, "no": 0}
    df["churned"] = df["churned"].str.lower().map(churn_map)
    df = df.dropna(subset=["churned"]).copy()
    df["churned"] = df["churned"].astype(int)

    # R5: Drop duplicate customer_id rows, keeping the first.
    df = df.drop_duplicates(subset=["customer_id"], keep="first").copy()

    # R6: Convert tenure_months to integer and drop empty, zero or negative values.
    tenure_numeric = pd.to_numeric(df["tenure_months"], errors="coerce")
    df = df[tenure_numeric.notna() & (tenure_numeric > 0)].copy()
    df["tenure_months"] = tenure_numeric.loc[df.index].astype(int)

    # R7: Convert avg_speed_mbps to numeric, preserving missing values as NaN.
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: Convert outage, support call, and late payment counts to integers.
    int_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m",
    ]
    for col in int_columns:
        df[col] = _to_strict_int(df[col], col)

    return df[original_columns].reset_index(drop=True)


# Generated with Antigravity: churn_rate_by computes rounded churn percentages sorted by category.
def churn_rate_by(df, column):
    """Return churn percentage (rounded to 1 decimal) for each distinct value in column."""
    rates = (df.groupby(column)["churned"].mean() * 100).round(1)
    return rates.sort_index()


# Generated with Antigravity: save_eda_chart plots churn rate by payment_mode and support_calls_last_3m.
def save_eda_chart(df, output_path):
    """Create and save side-by-side bar charts of churn percentage."""
    chart_specs = [
        ("payment_mode", "Churn Rate by Payment Mode", "#2b6cb0"),
        ("support_calls_last_3m", "Churn Rate by Support Calls (Last 3m)", "#c53030"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (col, title, color) in zip(axes, chart_specs):
        rates = churn_rate_by(df, col)
        ax.set_title(title)
        ax.set_xlabel(col)
        ax.set_ylabel("Churn Rate (%)")
        if rates.empty:
            ax.set_ylim(0, 10)
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.bar(rates.index.astype(str), rates.values, color=color)
            ax.set_ylim(0, max(float(rates.max()) * 1.15, 10))

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# Generated with Antigravity: main orchestrates loading, cleaning, exporting, plotting, and summary output.
def main(argv=None):
    """Run data preparation and EDA, writing outputs to out/."""
    parser = argparse.ArgumentParser(description="Prepare and explore customer churn data.")
    parser.add_argument("path", nargs="?", default="data/customers.csv", help="Path to raw customers CSV.")
    args = parser.parse_args(argv)

    raw_df = load_raw(args.path)
    clean_df = clean_customers(raw_df)

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_df.to_csv(out_dir / "customers_clean.csv", index=False)
    save_eda_chart(clean_df, out_dir / "eda.png")

    churn_rate = 0.0 if clean_df.empty else clean_df["churned"].mean() * 100
    missing_speed = int(clean_df["avg_speed_mbps"].isna().sum())

    print(f"Raw rows: {len(raw_df)}")
    print(f"Clean rows: {len(clean_df)}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
