"""Hyperparameter tuning on the training set only."""

import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.train import RANDOM_STATE, cv_splitter, make_pipeline

SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision"}
REFIT_METRIC = "average_precision"
XGB_N_ITER = 20

RF_GRID = {
    "clf__max_depth": [4, 8, None],
    "clf__min_samples_leaf": [1, 5, 10],
    "clf__max_features": ["sqrt", 0.3, 0.6],
}

XGB_SPACE = {
    "clf__n_estimators": [100, 200, 300, 500],
    "clf__max_depth": [2, 3, 4, 5, 6],
    "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "clf__subsample": [0.6, 0.8, 1.0],
    "clf__colsample_bytree": [0.6, 0.8, 1.0],
    "clf__min_child_weight": [1, 3, 5],
    "clf__reg_lambda": [1, 5, 10],
}


def tune_random_forest(X_train, y_train):
    """GridSearchCV over RF_GRID with 5-fold stratified CV."""
    search = GridSearchCV(make_pipeline("rf", X_train), RF_GRID, scoring=SCORING, refit=REFIT_METRIC,
                          cv=cv_splitter(), n_jobs=1)
    return search.fit(X_train, y_train)


def tune_xgboost(X_train, y_train):
    """RandomizedSearchCV with a fixed n_iter and random_state over XGB_SPACE."""
    search = RandomizedSearchCV(make_pipeline("xgb", X_train), XGB_SPACE, n_iter=XGB_N_ITER, scoring=SCORING,
                                refit=REFIT_METRIC, cv=cv_splitter(), n_jobs=1, random_state=RANDOM_STATE)
    return search.fit(X_train, y_train)


def strip_prefix(params):
    return {key.replace("clf__", ""): value for key, value in params.items()}


def summarize_search(search):
    """Best parameters, number of candidates and best CV scores of a fitted search."""
    results = pd.DataFrame(search.cv_results_)
    best = search.best_index_
    return {"n_candidates": len(results), "n_fits": len(results) * search.cv.get_n_splits(),
            "best_params": strip_prefix(search.best_params_),
            "cv_ap_mean": results.loc[best, "mean_test_average_precision"],
            "cv_ap_std": results.loc[best, "std_test_average_precision"],
            "cv_roc_auc_mean": results.loc[best, "mean_test_roc_auc"],
            "cv_roc_auc_std": results.loc[best, "std_test_roc_auc"]}


def select_champion(summaries):
    """Name of the tuned model with the highest mean CV average precision."""
    return max(summaries, key=lambda name: summaries[name]["cv_ap_mean"])
