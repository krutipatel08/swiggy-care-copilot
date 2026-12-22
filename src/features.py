"""Feature engineering for cleaned orders. No scaling is applied here."""

import numpy as np
import pandas as pd

DISTANCE_BIN_EDGES = [0, 2, 4, 6, 10, np.inf]
DISTANCE_BIN_LABELS = ["0-2km", "2-4km", "4-6km", "6-10km", "10km+"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}
ONE_HOT_COLUMNS = ["city_tier", "cuisine_category", "payment_mode", "weather"]
ID_AND_TARGET = ["customer_id", "order_id", "refund_requested"]
DROPPED_COLUMNS = ["order_date", "city", "membership_level"]


def build_features(df):
    """Return the model-ready feature table built from cleaned orders.

    Expects the output of clean_orders (order_date parsed or ISO formatted).
    Adds date features, delay_min, delay_ratio, value_per_item, distance_band and an
    ordinal membership_level_code, one-hot encodes the categorical columns, and keeps
    customer_id, order_id and refund_requested when they are present, so unlabeled
    orders can be transformed at inference time. The input is not modified.
    """
    out = df.copy()
    dates = pd.to_datetime(out["order_date"])
    out["order_month"] = dates.dt.month
    out["order_dayofweek"] = dates.dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_BIN_EDGES,
                                  labels=DISTANCE_BIN_LABELS, include_lowest=True).astype(str)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER)
    out["is_high_value_order"] = out["is_high_value_order"].astype(int)

    out = pd.get_dummies(out, columns=ONE_HOT_COLUMNS, dtype=int)
    out.columns = [c.replace(" ", "_") for c in out.columns]
    out = out.drop(columns=DROPPED_COLUMNS)
    rest = [c for c in out.columns if c not in ID_AND_TARGET]
    head = [c for c in ID_AND_TARGET[:2] if c in out.columns]
    tail = [c for c in ID_AND_TARGET[2:] if c in out.columns]
    return out[head + rest + tail]
