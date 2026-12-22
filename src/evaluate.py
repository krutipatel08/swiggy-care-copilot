"""Threshold costs, regularization comparison, feature importance and fairness analysis."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.train import RANDOM_STATE, CATEGORICAL_COLUMNS, classification_metrics, make_pipeline, positive_proba

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
FALSE_POSITIVE_COST = 15
FALSE_NEGATIVE_COST = 120
REGULARIZATION_C = 0.1
FAIRNESS_GROUPS = {"Metro": "city_tier_Metro", "Tier-2": "city_tier_Tier-2"}


def threshold_costs(y_true, proba, thresholds=THRESHOLDS):
    """Confusion counts, precision, recall, F1 and total business cost for each threshold."""
    rows = []
    for threshold in thresholds:
        m = classification_metrics(y_true, proba, threshold)
        rows.append({"threshold": threshold, "tp": m["tp"], "tn": m["tn"], "fp": m["fp"], "fn": m["fn"],
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                     "total_cost_inr": m["fp"] * FALSE_POSITIVE_COST + m["fn"] * FALSE_NEGATIVE_COST})
    return pd.DataFrame(rows).set_index("threshold")


def select_threshold(costs):
    """Threshold with minimum total cost; the lowest threshold wins ties."""
    return float(costs["total_cost_inr"].idxmin())


def feature_names(pipeline):
    """Transformed feature names of a fitted pipeline without the transformer prefixes."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    return [name.split("__", 1)[1] for name in names]


def regularization_comparison(X_train, y_train, X_test, y_test):
    """Fit L1 and L2 logistic regression with the same C, solver and split."""
    rows, removed, models = {}, {}, {}
    for penalty in ("l1", "l2"):
        model = make_pipeline("logreg", X_train, penalty=penalty, C=REGULARIZATION_C,
                              solver="liblinear").fit(X_train, y_train)
        coef = pd.Series(model.named_steps["clf"].coef_[0], index=feature_names(model))
        metrics = classification_metrics(y_test, positive_proba(model, X_test))
        rows[penalty.upper()] = {**{k: metrics[k] for k in ("precision", "recall", "f1", "roc_auc")},
                                 "zero_coefficients": int((coef == 0).sum()), "total_coefficients": len(coef)}
        removed[penalty.upper()] = list(coef.index[coef == 0])
        models[penalty.upper()] = coef
    return pd.DataFrame(rows).T, removed, models


def original_feature(name):
    """Map a one-hot column of a categorical predictor back to its source column."""
    for column in CATEGORICAL_COLUMNS:
        if name.startswith(column + "_"):
            return column
    return name


def rf_importances(pipeline, X_test, y_test, top=10):
    """Impurity importance (summed per source column) and permutation importance on ROC AUC."""
    forest = pipeline.named_steps["clf"]
    impurity = pd.Series(forest.feature_importances_, index=feature_names(pipeline))
    impurity = impurity.groupby(original_feature).sum().sort_values(ascending=False)
    perm = permutation_importance(pipeline, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                  random_state=RANDOM_STATE, n_jobs=1)
    permutation = pd.DataFrame({"mean": perm.importances_mean, "std": perm.importances_std},
                               index=X_test.columns).sort_values("mean", ascending=False)
    ranks = pd.DataFrame({"impurity_rank": impurity.rank(ascending=False).astype(int),
                          "permutation_rank": permutation["mean"].rank(ascending=False).astype(int)})
    ranks["impurity"] = impurity
    ranks["permutation_auc_drop"] = permutation["mean"]
    union = list(impurity.index[:top]) + [c for c in permutation.index[:top] if c not in impurity.index[:top]]
    comparison = ranks.loc[union].sort_values("impurity_rank")
    spearman = ranks["impurity_rank"].corr(ranks["permutation_rank"], method="spearman")
    return {"oob_score": forest.oob_score_, "impurity_top": impurity.head(top), "permutation": permutation,
            "comparison": comparison, "spearman": spearman}


def wilson_interval(successes, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (centre - half, centre + half)


def fairness_report(y_test, proba, X_test, threshold):
    """Per-group metrics at the threshold plus absolute parity, recall and precision differences."""
    pred = (proba >= threshold).astype(int)
    rows = {}
    for group, column in FAIRNESS_GROUPS.items():
        mask = (X_test[column] == 1).to_numpy()
        y, p = y_test.to_numpy()[mask], pred[mask]
        tp = int(((p == 1) & (y == 1)).sum())
        low, high = wilson_interval(tp, int(y.sum()))
        rows[group] = {"test_samples": int(mask.sum()), "actual_positives": int(y.sum()),
                       "actual_refund_rate": y.mean(), "mean_delay_min": X_test.loc[mask, "delay_min"].mean(),
                       "predicted_positives": int(p.sum()), "predicted_positive_rate": p.mean(),
                       "recall": tp / y.sum() if y.sum() else np.nan,
                       "recall_ci_low": low, "recall_ci_high": high,
                       "precision": tp / p.sum() if p.sum() else np.nan}
    table = pd.DataFrame(rows).T
    a, b = FAIRNESS_GROUPS
    differences = {
        "demographic_parity_difference": abs(table.loc[a, "predicted_positive_rate"] - table.loc[b, "predicted_positive_rate"]),
        "recall_difference": abs(table.loc[a, "recall"] - table.loc[b, "recall"]),
        "precision_difference": abs(table.loc[a, "precision"] - table.loc[b, "precision"]),
    }
    return table, differences
