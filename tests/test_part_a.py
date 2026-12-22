import hashlib
import os

import numpy as np
import pandas as pd
import pytest

from src.data import audit_orders, clean_orders, read_orders, read_tickets
from src.features import DISTANCE_BIN_LABELS, ONE_HOT_COLUMNS, build_features
from src.run_part_a import CLEAN_ORDERS, FEATURES, RAW_ORDERS, main

RAW_DIR = os.path.join("data", "raw")


def file_hashes():
    hashes = {}
    for name in sorted(os.listdir(RAW_DIR)):
        with open(os.path.join(RAW_DIR, name), "rb") as f:
            hashes[name] = hashlib.sha256(f.read()).hexdigest()
    return hashes


@pytest.fixture(scope="module")
def raw():
    return read_orders(RAW_ORDERS)


@pytest.fixture(scope="module")
def clean(raw):
    return clean_orders(raw)


@pytest.fixture(scope="module")
def features(clean):
    return build_features(clean)


def test_readers_return_dataframes():
    assert isinstance(read_orders(RAW_ORDERS), pd.DataFrame)
    assert isinstance(read_tickets(os.path.join(RAW_DIR, "tickets.csv")), pd.DataFrame)


def test_audit_contents(raw):
    audit = audit_orders(raw)
    assert audit["shape"] == raw.shape
    assert set(audit["dtypes"].index) == set(raw.columns)
    assert audit["missing"]["restaurant_rating"] == raw["restaurant_rating"].isna().sum()
    assert audit["duplicate_rows"] == raw.duplicated().sum()
    assert "mean" in audit["describe"].columns


def test_clean_rows_missing_and_unique(clean):
    assert len(clean) == 4000
    assert clean.isna().sum().sum() == 0
    assert clean["order_id"].is_unique
    assert pd.api.types.is_datetime64_any_dtype(clean["order_date"])


def test_clean_does_not_modify_input(raw):
    before = raw.copy(deep=True)
    clean_orders(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_dates_use_day_first_format(raw, clean):
    first = clean.iloc[0]
    source = raw.loc[raw["order_id"] == first["order_id"], "order_date"].iloc[0]
    day, month, year = map(int, source.split("-"))
    assert (first["order_date"].day, first["order_date"].month, first["order_date"].year) == (day, month, year)


def test_high_value_flag_keeps_outliers(raw, clean):
    values = raw.drop_duplicates()["order_value_inr"]
    q1, q3 = values.quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    assert clean["is_high_value_order"].sum() == (values > fence).sum()
    assert clean["order_value_inr"].max() == values.max()


def test_features_rows_missing_unique(features):
    assert len(features) == 4000
    assert features.isna().sum().sum() == 0
    assert features["order_id"].is_unique


def test_feature_calculations(clean, features):
    expected_delay = clean["actual_delivery_min"] - clean["promised_eta_min"]
    assert (features["delay_min"] == expected_delay).all()
    np.testing.assert_allclose(features["delay_ratio"], expected_delay / clean["promised_eta_min"])
    np.testing.assert_allclose(features["value_per_item"], clean["order_value_inr"] / clean["items_count"])
    assert (features["order_month"] == clean["order_date"].dt.month).all()
    assert (features["order_dayofweek"] == clean["order_date"].dt.dayofweek).all()
    assert (features["is_weekend"] == clean["order_date"].dt.dayofweek.isin([5, 6]).astype(int)).all()


def test_distance_bands_cover_all_orders(features):
    assert features["distance_band"].isin(DISTANCE_BIN_LABELS).all()


def test_membership_encoding_order(clean, features):
    codes = dict(zip(clean["membership_level"], features["membership_level_code"]))
    assert codes["Basic"] < codes["Silver"] < codes["Gold"]
    assert (codes["Basic"], codes["Silver"], codes["Gold"]) == (0, 1, 2)


def test_one_hot_columns_present(features):
    for column in ONE_HOT_COLUMNS:
        assert any(c.startswith(column + "_") for c in features.columns)
    assert {"customer_id", "order_id", "refund_requested"} <= set(features.columns)


def test_pipeline_leaves_raw_files_unchanged():
    before = file_hashes()
    main()
    assert file_hashes() == before
    assert len(pd.read_csv(CLEAN_ORDERS)) == 4000
    assert len(pd.read_csv(FEATURES)) == 4000
