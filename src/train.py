"""Train/test split, model pipelines, metrics and cross-validation for refund-risk models."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.segments import MODEL_DATA_PATH

TARGET = "refund_requested"
ID_COLUMNS = ["customer_id", "order_id"]
CATEGORICAL_COLUMNS = ["distance_band", "customer_segment"]
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
MODEL_LABELS = {"logreg": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}


def load_model_data(path=MODEL_DATA_PATH):
    return pd.read_csv(path)


def split_data(df):
    """Return X_train, X_test, y_train, y_test from a stratified 80:20 split.

    Predictors exclude customer_id, order_id and the target. Row indices of the
    input are preserved so the original orders can be traced.
    """
    X = df.drop(columns=ID_COLUMNS + [TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def split_summary(y_train, y_test):
    rows = {}
    for name, y in (("train", y_train), ("test", y_test)):
        rows[name] = {"rows": len(y), "no_refund": int((y == 0).sum()), "refund": int((y == 1).sum()),
                      "refund_rate": y.mean()}
    return pd.DataFrame(rows).T


def column_groups(X_train):
    """Split predictor columns into categorical, continuous numeric and binary groups."""
    categorical = [c for c in CATEGORICAL_COLUMNS if c in X_train.columns]
    numeric = [c for c in X_train.columns if c not in categorical]
    binary = [c for c in numeric if X_train[c].nunique() <= 2]
    continuous = [c for c in numeric if c not in binary]
    return categorical, continuous, binary


def build_preprocessor(X_train, scale):
    """One-hot encode categoricals; optionally standardize continuous columns. Fitted inside the pipeline."""
    categorical, continuous, binary = column_groups(X_train)
    transformers = [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)]
    if scale:
        transformers.append(("num", StandardScaler(), continuous))
        passthrough = binary
    else:
        passthrough = continuous + binary
    transformers.append(("pass", "passthrough", passthrough))
    return ColumnTransformer(transformers)


def make_estimator(name, **params):
    if name == "logreg":
        return LogisticRegression(**{"max_iter": 1000, "random_state": RANDOM_STATE, **params})
    if name == "rf":
        return RandomForestClassifier(**{"n_estimators": 300, "oob_score": True, "n_jobs": -1,
                                         "random_state": RANDOM_STATE, **params})
    if name == "xgb":
        return XGBClassifier(**{"eval_metric": "logloss", "n_jobs": -1, "random_state": RANDOM_STATE, **params})
    raise ValueError(f"Unknown model {name}")


def make_pipeline(name, X_train, **params):
    """Preprocessing and estimator in one pipeline; only logistic regression uses scaling."""
    return Pipeline([("prep", build_preprocessor(X_train, scale=(name == "logreg"))),
                     ("clf", make_estimator(name, **params))])


def make_baseline(X_train, y_train):
    """Always-no-refund classifier."""
    return DummyClassifier(strategy="constant", constant=0).fit(X_train, y_train)


def classification_metrics(y_true, proba, threshold=0.5):
    """Accuracy, precision, recall, F1, ROC AUC and confusion counts at a probability threshold."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba),
            "average_precision": average_precision_score(y_true, proba),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def positive_proba(model, X):
    return model.predict_proba(X)[:, 1]


def cv_splitter():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def cross_validate_model(pipeline, X_train, y_train):
    """5-fold stratified CV on the training data with preprocessing refitted inside each fold."""
    scores = cross_validate(pipeline, X_train, y_train, cv=cv_splitter(), n_jobs=1, return_train_score=True,
                            scoring={"roc_auc": "roc_auc", "average_precision": "average_precision"})
    return {"cv_roc_auc_mean": scores["test_roc_auc"].mean(), "cv_roc_auc_std": scores["test_roc_auc"].std(),
            "cv_ap_mean": scores["test_average_precision"].mean(),
            "cv_ap_std": scores["test_average_precision"].std(),
            "fold_train_roc_auc_mean": scores["train_roc_auc"].mean()}


def overfitting_label(gap):
    """Classify the train-minus-CV ROC AUC gap: below 0.03 low, below 0.10 moderate, otherwise high."""
    if gap < 0.03:
        return "low"
    return "moderate" if gap < 0.10 else "high"
