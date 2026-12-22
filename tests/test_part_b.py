import os
import subprocess

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import src.tune as tune
from src.evaluate import FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST, select_threshold, threshold_costs
from src.predict import (RISK_THRESHOLD, load_model, lookup_segments, predict_batch, predict_one,
                         prepare_features)
from src.segments import (K_VALUES, SEGMENT_FEATURES, SEGMENTER_PATH, SEGMENTS_PATH, build_customer_table,
                          evaluate_k, fit_scaler, select_k)
from src.train import (ID_COLUMNS, MODEL_DATA_PATH, TARGET, column_groups, load_model_data, positive_proba,
                       split_data)

RAW_FILES = ["orders.csv", "tickets.csv", "policies.md"]


@pytest.fixture(scope="module")
def model_data():
    return load_model_data(MODEL_DATA_PATH)


@pytest.fixture(scope="module")
def split(model_data):
    return split_data(model_data)


@pytest.fixture(scope="module")
def clean_orders():
    return pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))


def test_segmentation_dataset_sizes(model_data):
    segments = pd.read_csv(SEGMENTS_PATH)
    assert len(segments) == segments["customer_id"].nunique() == 1048
    assert len(model_data) == 4000
    assert model_data["customer_segment"].notna().all()
    assert set(model_data["customer_id"]) == set(segments["customer_id"])


def test_segmenter_artifact_and_k_selection():
    segmenter = joblib.load(SEGMENTER_PATH)
    assert hasattr(segmenter["scaler"], "transform") and hasattr(segmenter["kmeans"], "predict")
    features = pd.read_csv(os.path.join("data", "processed", "orders_features.csv"))
    customers = build_customer_table(features)
    scores = evaluate_k(fit_scaler(customers).transform(customers[SEGMENT_FEATURES]))
    assert list(scores.index) == K_VALUES
    assert segmenter["k"] == select_k(scores) == segmenter["kmeans"].n_clusters


def test_split_sizes_stratification_and_reproducibility(model_data, split):
    X_train, X_test, y_train, y_test = split
    assert (len(X_train), len(X_test)) == (3200, 800)
    assert abs(y_train.mean() - y_test.mean()) < 0.005
    assert set(X_train.index).isdisjoint(X_test.index)
    again = split_data(model_data)
    pd.testing.assert_frame_equal(again[1], X_test)


def test_no_identifier_or_target_leakage(split):
    X_train, X_test, _, _ = split
    forbidden = set(ID_COLUMNS + [TARGET])
    assert forbidden.isdisjoint(X_train.columns)
    assert forbidden.isdisjoint(X_test.columns)
    for version in ("v1", "v2"):
        assert forbidden.isdisjoint(load_model(version).feature_names_in_)


def test_preprocessing_fitted_on_training_data_only(split, model_data):
    X_train, _, _, _ = split
    _, continuous, _ = column_groups(X_train)
    scaler = load_model("v1").named_steps["prep"].named_transformers_["num"]
    np.testing.assert_allclose(scaler.mean_, X_train[continuous].mean().to_numpy())
    full_mean = model_data[continuous].mean().to_numpy()
    assert not np.allclose(scaler.mean_, full_mean)


def test_tuning_receives_training_data_only(split, monkeypatch):
    X_train, X_test, y_train, _ = split
    seen = []

    class Spy:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, X, y):
            seen.append(len(X))
            return self

    monkeypatch.setattr(tune, "GridSearchCV", Spy)
    monkeypatch.setattr(tune, "RandomizedSearchCV", Spy)
    tune.tune_random_forest(X_train, y_train)
    tune.tune_xgboost(X_train, y_train)
    assert seen == [len(X_train)] * 2 != [len(X_test)] * 2


def test_search_spaces_meet_requirements():
    assert len(tune.RF_GRID) >= 2 and all(len(v) >= 3 for v in tune.RF_GRID.values())
    assert tune.XGB_N_ITER == 20


def test_models_load_and_keep_schema(split):
    X_train = split[0]
    for version in ("v1", "v2"):
        model = load_model(version)
        assert list(model.feature_names_in_) == list(X_train.columns)
        proba = positive_proba(model, split[1])
        assert ((proba >= 0) & (proba <= 1)).all()


def test_load_model_rejects_unknown_version():
    with pytest.raises(ValueError):
        load_model("v3")


def test_risk_threshold_matches_minimum_cost(split):
    _, X_test, _, y_test = split
    costs = threshold_costs(y_test, positive_proba(load_model("v2"), X_test))
    assert RISK_THRESHOLD == select_threshold(costs)
    recomputed = costs["fp"] * FALSE_POSITIVE_COST + costs["fn"] * FALSE_NEGATIVE_COST
    assert (recomputed == costs["total_cost_inr"]).all()
    assert costs.loc[RISK_THRESHOLD, "total_cost_inr"] == recomputed.min()


def order_dict(clean_orders, order_id):
    row = clean_orders[clean_orders["order_id"] == order_id].iloc[0].drop(TARGET)
    return row.to_dict()


def test_predict_one_matches_training_features(model_data, split, clean_orders):
    model = load_model("v2")
    X = model_data.set_index("order_id").drop(columns=["customer_id", TARGET])
    for order_id in ["ORD000266", "ORD000001", "ORD003999"]:
        expected = model.predict_proba(X.loc[[order_id], list(model.feature_names_in_)])[0, 1]
        got = predict_one(order_dict(clean_orders, order_id))
        assert 0 <= got <= 1
        assert got == pytest.approx(expected, abs=1e-9)


def test_predict_one_does_not_require_target_or_order_id(clean_orders):
    order = order_dict(clean_orders, "ORD000266")
    order.pop("order_id")
    assert 0 <= predict_one(order, version="v1") <= 1


def test_unknown_customer_handling_is_consistent(clean_orders):
    order = order_dict(clean_orders, "ORD000266")
    order["customer_id"] = "C9999"
    first, second = predict_one(order), predict_one(order)
    assert first == second and 0 <= first <= 1
    segment = lookup_segments(pd.DataFrame([order]))[0]
    known = pd.read_csv(SEGMENTS_PATH)["customer_segment"].unique()
    assert segment in known
    blank = {**order, **{c: np.nan for c in SEGMENT_FEATURES}}
    modal = pd.read_csv(SEGMENTS_PATH)["customer_segment"].mode().iloc[0]
    assert lookup_segments(pd.DataFrame([blank]))[0] == modal


def test_prepare_features_rejects_missing_fields(clean_orders):
    order = order_dict(clean_orders, "ORD000266")
    order.pop("weather")
    with pytest.raises(ValueError):
        prepare_features(pd.DataFrame([order]), load_model("v2"))


def test_predict_batch_matches_predict_one(tmp_path, clean_orders):
    subset = clean_orders.head(25).drop(columns=[TARGET])
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    subset.to_csv(source, index=False)
    result = predict_batch(str(source), str(target))
    saved = pd.read_csv(target)
    assert len(saved) == 25 and set(saved["high_risk"]) <= {0, 1}
    assert saved["refund_risk_probability"].between(0, 1).all()
    row = subset.iloc[3].to_dict()
    assert predict_one(row) == pytest.approx(result["refund_risk_probability"].iloc[3], abs=1e-9)
    assert (saved["high_risk"] == (saved["refund_risk_probability"] >= RISK_THRESHOLD)).all()


def test_registry_and_report_match_artifacts(split):
    _, X_test, _, y_test = split
    auc_v2 = f"{roc_auc_score(y_test, positive_proba(load_model('v2'), X_test)):.4f}"
    with open(os.path.join("models", "model_registry.md"), encoding="utf-8") as f:
        registry = f.read()
    for token in ("## v1", "## v2", "model_v1.pkl", "model_v2.pkl", "Training dataset", "Model type",
                  "Hyperparameters", "Training date", auc_v2):
        assert token in registry
    with open(os.path.join("docs", "modelling_report.md"), encoding="utf-8") as f:
        report = f.read()
    assert auc_v2 in report
    assert f"Selected threshold: {RISK_THRESHOLD}" in report


def test_raw_data_unchanged_versus_git():
    for name in RAW_FILES:
        path = os.path.join("data", "raw", name)
        try:
            committed = subprocess.run(["git", "show", f"HEAD:{path.replace(os.sep, '/')}"], capture_output=True,
                                       check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip("git history not available")
        with open(path, "rb") as f:
            assert f.read() == committed
