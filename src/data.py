"""Loading, auditing and cleaning of the raw care datasets."""

import pandas as pd

DATE_FORMAT = "%d-%m-%Y"
IMPUTE_COLUMNS = ("restaurant_rating", "customer_age")


def read_orders(path):
    """Read the raw orders CSV into a DataFrame without any modification."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read the raw tickets CSV into a DataFrame without any modification."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return shape, dtypes, missing counts, duplicate count and numeric statistics."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe().T,
    }


def upper_iqr_fence(series):
    """Return Q3 + 1.5 * IQR for a numeric series."""
    q1, q3 = series.quantile([0.25, 0.75])
    return q3 + 1.5 * (q3 - q1)


def clean_orders(df):
    """Return a cleaned copy of the raw orders; the input is never modified.

    Steps: drop exact duplicates (keep first), parse order_date as DD-MM-YYYY,
    impute restaurant_rating and customer_age with their medians, and flag
    orders above the upper IQR fence of order_value_inr as is_high_value_order.
    Outliers are flagged, not removed.
    """
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    for column in IMPUTE_COLUMNS:
        out[column] = out[column].fillna(out[column].median())
    out["is_high_value_order"] = out["order_value_inr"] > upper_iqr_fence(out["order_value_inr"])
    return out.reset_index(drop=True)
