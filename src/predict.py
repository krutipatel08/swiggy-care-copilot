"""Load the versioned refund-risk models and score cleaned order records.

Unknown customer_id handling: when a customer is not in data/processed/customer_segments.csv, the
segment is assigned by the fitted segmenter from the order's own customer fields (orders_last_90d,
avg_order_value_inr, customer_tenure_days). If those fields are missing, the most common segment in
customer_segments.csv is used. Unseen category values are encoded as all-zero one-hot columns.
"""

import os
from functools import lru_cache

import joblib
import pandas as pd

from src.features import ONE_HOT_COLUMNS, build_features
from src.segments import SEGMENT_FEATURES, SEGMENTER_PATH, SEGMENTS_PATH, assign_segments

RISK_THRESHOLD = 0.2
MODEL_DIR = "models"
VERSIONS = ("v1", "v2")
CHAMPION_VERSION = "v2"
REQUIRED_FIELDS = [
    "customer_id", "order_date", "order_hour", "city", "city_tier", "cuisine_category",
    "membership_level", "payment_mode", "weather", "items_count", "order_value_inr",
    "delivery_distance_km", "promised_eta_min", "actual_delivery_min", "restaurant_rating",
    "customer_age", "customer_tenure_days", "orders_last_90d", "avg_order_value_inr",
    "is_high_value_order",
]


@lru_cache(maxsize=None)
def load_model(version=CHAMPION_VERSION):
    """Load the fitted pipeline for 'v1' or 'v2'."""
    if version not in VERSIONS:
        raise ValueError(f"Unknown model version {version!r}; expected one of {VERSIONS}")
    return joblib.load(os.path.join(MODEL_DIR, f"model_{version}.pkl"))


@lru_cache(maxsize=None)
def _segmenter():
    return joblib.load(SEGMENTER_PATH)


@lru_cache(maxsize=None)
def _segment_lookup():
    table = pd.read_csv(SEGMENTS_PATH).set_index("customer_id")["customer_segment"]
    return table, table.mode().iloc[0]


def _parse_dates(dates):
    """Parse ISO dates or DD-MM-YYYY strings; datetime values pass through unchanged."""
    text = dates.astype(str)
    day_first = text.str.fullmatch(r"\d{2}-\d{2}-\d{4}")
    iso = pd.to_datetime(text.where(~day_first), format="ISO8601")
    return iso.fillna(pd.to_datetime(text.where(day_first), format="%d-%m-%Y"))


def lookup_segments(df):
    """Segment name per row, following the unknown-customer rules in the module docstring."""
    table, modal = _segment_lookup()
    segments = df["customer_id"].map(table)
    unknown = segments.isna()
    if unknown.any():
        complete = df.loc[unknown, SEGMENT_FEATURES].notna().all(axis=1)
        rows = complete[complete].index
        if len(rows):
            segments.loc[rows] = assign_segments(df.loc[rows], _segmenter())
        segments = segments.fillna(modal)
    return segments


def prepare_features(df, model):
    """Apply the Part A feature transformations and align columns to the model's training schema."""
    missing = [c for c in REQUIRED_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required order fields: {missing}")
    df = df.reset_index(drop=True)
    df["order_date"] = _parse_dates(df["order_date"])
    features = build_features(df)
    features["customer_segment"] = lookup_segments(df).to_numpy()
    prefixes = tuple(f"{column}_" for column in ONE_HOT_COLUMNS)
    for column in model.feature_names_in_:
        if column not in features.columns:
            if not column.startswith(prefixes):
                raise ValueError(f"Cannot build model feature {column!r}")
            features[column] = 0
    return features[list(model.feature_names_in_)]


def predict_one(order_dict, version=CHAMPION_VERSION):
    """Refund-risk probability for one cleaned order; refund_requested is not needed."""
    model = load_model(version)
    X = prepare_features(pd.DataFrame([order_dict]), model)
    return float(model.predict_proba(X)[0, 1])


def predict_frame(orders, version=CHAMPION_VERSION):
    """Score a DataFrame of cleaned orders in one model call; same features and model as predict_one."""
    model = load_model(version)
    proba = model.predict_proba(prepare_features(orders, model))[:, 1].astype(float)
    out = orders[[c for c in ("order_id", "customer_id") if c in orders.columns]].reset_index(drop=True).copy()
    out["refund_risk_probability"] = proba
    out["high_risk"] = (proba >= RISK_THRESHOLD).astype(int)
    return out


def predict_batch(input_csv, output_csv, version=CHAMPION_VERSION):
    """Score a CSV of cleaned orders, write order IDs, probabilities and risk flags, and return them in memory."""
    out = predict_frame(pd.read_csv(input_csv), version)
    out.to_csv(output_csv, index=False, float_format="%.17g")
    return out
