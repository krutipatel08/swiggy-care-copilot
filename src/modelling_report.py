"""Builds docs/modelling_report.md from the computed Part B results."""

import pandas as pd

from src.evaluate import FALSE_NEGATIVE_COST, FALSE_POSITIVE_COST, FAIRNESS_GROUPS, REGULARIZATION_C
from src.reports import to_markdown_table
from src.segments import K_VALUES, SEGMENT_FEATURES
from src.train import CV_FOLDS, MODEL_LABELS
from src.tune import REFIT_METRIC, RF_GRID, XGB_N_ITER, XGB_SPACE

FEATURE_MEANING = {
    "actual_delivery_min": "total delivery time, known only after delivery",
    "delay_min": "minutes late versus the promised ETA, known only after delivery",
    "delay_ratio": "delay relative to the promised ETA, known only after delivery",
    "promised_eta_min": "delivery time promised at checkout",
    "restaurant_rating": "restaurant quality signal",
    "delivery_distance_km": "distance from restaurant to customer",
    "order_value_inr": "basket value",
    "value_per_item": "average price per item",
    "items_count": "basket size, where more items means more chances of a missing or wrong item",
    "order_hour": "time of day, where evening peak hours are busier",
    "order_month": "month of the order",
    "order_dayofweek": "day of the week",
    "is_weekend": "weekend order flag",
    "customer_tenure_days": "how long the customer has used the service",
    "orders_last_90d": "recent order frequency",
    "avg_order_value_inr": "customer's typical spend",
    "customer_age": "customer age",
    "membership_level_code": "loyalty tier (Basic < Silver < Gold)",
    "is_high_value_order": "unusually large basket flag",
    "weather_Rain": "rainy-weather order flag",
    "weather_Clear": "clear-weather order flag",
    "city_tier_Metro": "metro-city order flag",
    "city_tier_Tier-2": "tier-2-city order flag",
    "payment_mode_Wallet": "wallet payment flag",
    "payment_mode_UPI": "UPI payment flag",
    "payment_mode_Card": "card payment flag",
    "payment_mode_Cash_on_Delivery": "cash on delivery flag",
    "distance_band": "binned delivery distance",
    "customer_segment": "behavioural customer segment",
}


def confusion_table(metrics):
    return pd.DataFrame([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
                        index=["actual: no refund", "actual: refund"],
                        columns=["predicted: no refund", "predicted: refund"])


def metric_table(rows, columns):
    table = pd.DataFrame(rows).T[columns]
    table.index = [MODEL_LABELS.get(i, i) for i in table.index]
    return table


def pct(value):
    return f"{100 * value:.1f}%"


def segmentation_section(r):
    seg = r["segmentation"]
    scores, k = seg["scores"], seg["k"]
    others = scores.drop(index=k)["silhouette"]
    profile = seg["profile"]
    inertia_drop = scores["inertia"].pct_change().dropna()
    return [
        "## B1. Customer segmentation",
        f"One row per customer: {len(seg['customers'])} distinct customers across {len(seg['orders'])} orders. "
        f"Variables: {', '.join(f'`{c}`' for c in SEGMENT_FEATURES)}, standardized with `StandardScaler`. "
        f"K-Means (`n_init=10`, `random_state=42`) was trained for K = {', '.join(map(str, K_VALUES))}.",
        to_markdown_table(scores, "k"),
        f"**Selected K = {k}.** It has the highest silhouette score ({scores.loc[k, 'silhouette']:.3f}); the next best "
        f"is {others.max():.3f} at K = {int(others.idxmax())}. Inertia falls by {pct(-inertia_drop.get(k, float('nan')))} "
        f"from K = {k - 1} to K = {k}"
        + (", the largest step in the range" if inertia_drop.idxmin() == k else "")
        + (f", and by {pct(-inertia_drop.loc[k + 1])} at the next K." if k + 1 in inertia_drop.index else "."),
        "Segment names come from the most extreme standardized centroid value of each cluster.",
        to_markdown_table(profile, "segment"),
        f"Refund rates by segment range from {pct(profile['refund_rate'].min())} to {pct(profile['refund_rate'].max())}; "
        f"the overall order-level rate is {pct(seg['orders']['refund_requested'].mean())}.",
        "Artifacts: `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`, "
        "`models/segmenter.pkl` (fitted scaler and K-Means model).",
    ]


def split_section(r):
    split = r["split"]
    return [
        "## B2. Training and test split",
        "Stratified 80:20 split on `refund_requested`, `random_state=42`. The same split is used for every model. "
        "The test set is never resampled or modified.",
        to_markdown_table(split, "set"),
        f"There are {r['n_features']} predictor columns. `customer_id`, `order_id` and the target are excluded. "
        "`customer_segment` and `distance_band` are one-hot encoded inside each pipeline. Logistic regression also "
        "standardizes continuous columns inside its pipeline. All of these steps are fitted on training data only, "
        "so cross-validation and tuning refit them within each fold. The fitted pipelines keep the column order and "
        "encodings for inference.",
    ]


def baseline_section(r):
    base, lr = r["baseline"], r["untuned"]["logreg"]
    return [
        "## B3. Baseline and logistic regression",
        f"The always-no-refund baseline has test accuracy **{base['accuracy']:.4f}**, with precision, recall and F1 "
        f"of {base['precision']:.0f}, {base['recall']:.0f} and {base['f1']:.0f}, and ROC AUC {base['roc_auc']:.2f}.",
        f"Accuracy is misleading here because only {pct(r['split'].loc['test', 'refund_rate'])} of test orders are "
        f"refund requests. Predicting \"no refund\" for everything is right on {base['accuracy'] * 100:.1f}% of orders "
        f"while catching none of the {base['fn']} refund orders. A model must therefore be judged on recall, precision, "
        "F1 and ROC AUC for the refund class.",
        "Logistic regression (standardized features, default L2, C = 1.0) on the test set at threshold 0.5:",
        to_markdown_table(pd.DataFrame({"value": {k: lr[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}}), "metric"),
        to_markdown_table(confusion_table(lr), "confusion matrix"),
        f"Accuracy is {lr['accuracy'] - base['accuracy']:+.4f} versus the baseline, but the model finds "
        f"{lr['tp']} of {lr['tp'] + lr['fn']} refund orders ({pct(lr['recall'])} recall).",
    ]


def ensemble_section(r):
    columns = ["precision", "recall", "f1", "roc_auc", "train_roc_auc"]
    table = metric_table(r["untuned"], columns)
    cv = metric_table(r["untuned"], ["cv_roc_auc_mean", "cv_roc_auc_std", "train_roc_auc", "train_cv_gap", "overfitting",
                                     "cv_ap_mean", "cv_ap_std"])
    sections = [
        "## B4. Ensemble models and cross-validation",
        "Untuned models on the hold-out test set at threshold 0.5. Random Forest uses 300 trees with `oob_score=True`; "
        "XGBoost uses library defaults with `eval_metric='logloss'`. All use `random_state=42`.",
        to_markdown_table(table, "model"),
    ]
    for name, row in r["untuned"].items():
        sections += [f"Confusion matrix, {MODEL_LABELS[name]}:", to_markdown_table(confusion_table(row), "")]
    gaps = r["untuned"]
    sections += [
        f"{CV_FOLDS}-fold stratified cross-validation on the training set only (preprocessing is inside each pipeline, "
        "so it is refitted per fold). The gap is the training ROC AUC of the model fitted on the full training set minus "
        "the mean CV ROC AUC. Gap below 0.03 is rated low, below 0.10 moderate, otherwise high.",
        to_markdown_table(cv, "model"),
        "Overfitting: " + "; ".join(
            f"{MODEL_LABELS[n]} gap {g['train_cv_gap']:.3f} ({g['overfitting']})" for n, g in gaps.items()) +
        ". Fully grown trees fit the training data almost perfectly, so a high gap is expected for Random Forest "
        "and XGBoost and the CV score is the honest estimate.",
    ]
    return sections


def space_text(space):
    return "\n".join(f"- `{k.replace('clf__', '')}`: {v}" for k, v in space.items())


def tuning_section(r):
    rf, xgb = r["tuning"]["rf"], r["tuning"]["xgb"]
    best = pd.DataFrame({
        "candidates": {MODEL_LABELS[n]: s["n_candidates"] for n, s in r["tuning"].items()},
        "total_fits": {MODEL_LABELS[n]: s["n_fits"] for n, s in r["tuning"].items()},
        "cv_average_precision": {MODEL_LABELS[n]: s["cv_ap_mean"] for n, s in r["tuning"].items()},
        "cv_ap_std": {MODEL_LABELS[n]: s["cv_ap_std"] for n, s in r["tuning"].items()},
        "cv_roc_auc": {MODEL_LABELS[n]: s["cv_roc_auc_mean"] for n, s in r["tuning"].items()},
        "cv_roc_auc_std": {MODEL_LABELS[n]: s["cv_roc_auc_std"] for n, s in r["tuning"].items()},
    })
    test = metric_table(r["tuned"], ["precision", "recall", "f1", "roc_auc", "average_precision", "train_roc_auc"])
    untuned_cv = {MODEL_LABELS[n]: v["cv_ap_mean"] for n, v in r["untuned"].items()}
    champion = MODEL_LABELS[r["champion"]]
    return [
        "## B5. Hyperparameter tuning",
        f"Both searches use {CV_FOLDS}-fold stratified CV on the training set only. Scoring uses ROC AUC and average "
        f"precision; the search is refitted on **{REFIT_METRIC}** (area under the precision-recall curve). Refunds are "
        "the minority class, and average precision measures how well the rare positives are ranked ahead of the "
        "negatives without being inflated by the many true negatives. ROC AUC is reported alongside it.",
        "Random Forest, `GridSearchCV` search space (other settings fixed: 300 trees, `oob_score=True`):",
        space_text(RF_GRID),
        f"XGBoost, `RandomizedSearchCV` with `n_iter={XGB_N_ITER}` and `random_state=42` over:",
        space_text(XGB_SPACE),
        to_markdown_table(best, "model"),
        "Best hyperparameters:",
        f"- Random Forest: `{rf['best_params']}`",
        f"- XGBoost: `{xgb['best_params']}`",
        "Test-set metrics of the tuned models (threshold 0.5):",
        to_markdown_table(test, "model"),
        "Untuned mean CV average precision for reference: "
        + ", ".join(f"{k} {v:.4f}" for k, v in untuned_cv.items()) + ".",
        f"**Champion: tuned {champion}**, chosen by the highest mean CV average precision "
        f"({r['tuning'][r['champion']]['cv_ap_mean']:.4f}) and not by test results. "
        + champion_margin_note(r) +
        f"Model v1 is the best untuned model by mean CV average precision: {MODEL_LABELS[r['v1']]}.",
    ]


def champion_margin_note(r):
    ranked = sorted(r["tuning"].items(), key=lambda item: -item[1]["cv_ap_mean"])
    (first, a), (second, b) = ranked[0], ranked[1]
    margin = a["cv_ap_mean"] - b["cv_ap_mean"]
    spread = max(a["cv_ap_std"], b["cv_ap_std"])
    note = (f"The margin over tuned {MODEL_LABELS[second]} is {margin:.4f} in mean CV average precision, "
            f"against a fold-to-fold standard deviation of about {spread:.3f}. ")
    if margin < spread:
        note += "The two models are statistically indistinguishable on this evidence; the champion follows the stated rule. "
    return note


def threshold_section(r):
    costs, threshold = r["costs"], r["threshold"]
    cost_at_default = costs.loc[0.5, "total_cost_inr"]
    return [
        "## B6. Cost-based decision threshold",
        f"Champion: tuned {MODEL_LABELS[r['champion']]}. Costs: false positive INR {FALSE_POSITIVE_COST}, "
        f"false negative INR {FALSE_NEGATIVE_COST}. Total cost = FP x {FALSE_POSITIVE_COST} + FN x {FALSE_NEGATIVE_COST}.",
        to_markdown_table(costs, "threshold"),
        f"**Selected threshold: {threshold}** (minimum total cost INR {costs.loc[threshold, 'total_cost_inr']:.0f}; "
        f"INR {cost_at_default:.0f} at 0.5). It is stored as `RISK_THRESHOLD` in `src/predict.py`.",
        "**Limitation.** The threshold was chosen on the hold-out test set, as the assessment requires. The test "
        "metrics at this threshold are therefore optimistically biased and must not be read as an independent "
        "final performance estimate. Only four thresholds were compared and the test set holds "
        f"{int(r['split'].loc['test', 'refund'])} refund orders, so the choice is also noisy. A clean design would "
        "pick the threshold on validation folds of the training data and keep the test set for a single final check.",
    ]


def regularization_section(r):
    reg, removed = r["regularization"], r["removed"]
    imp = r["importance"]
    top_imp = imp["impurity_top"].to_frame("impurity_importance")
    top_imp.index.name = "feature"
    comparison = imp["comparison"][["impurity_rank", "impurity", "permutation_rank", "permutation_auc_drop"]]
    l1_removed = removed["L1"]
    direction = r["direction"]

    def meaning(feature):
        text = FEATURE_MEANING.get(feature, feature)
        if feature in direction.index:
            value = direction[feature]
            if abs(value) < 0.05:
                return f"`{feature}` ({text}): essentially no linear association with refunds (train correlation {value:+.3f})"
            sign = "higher" if value > 0 else "lower"
            return f"`{feature}` ({text}): {sign} values go with more refunds (train correlation {value:+.3f})"
        return f"`{feature}` ({text})"

    top_perm = imp["permutation"].head(3).index.tolist()
    return [
        "## B7. Regularization and feature interpretation",
        f"L1 and L2 logistic regression use the same split, standardized features, `C = {REGULARIZATION_C}` and the "
        "`liblinear` solver (supports both penalties). Test metrics at threshold 0.5:",
        to_markdown_table(reg, "penalty"),
        f"L1 set {int(reg.loc['L1', 'zero_coefficients'])} of {int(reg.loc['L1', 'total_coefficients'])} coefficients to "
        f"zero; L2 set {int(reg.loc['L2', 'zero_coefficients'])}. Features removed by L1: "
        + (", ".join(f"`{f}`" for f in l1_removed) if l1_removed else "none") + ".",
        f"### Random Forest (tuned)",
        f"Out-of-bag score (accuracy on out-of-bag samples): **{imp['oob_score']:.4f}**.",
        "Top ten impurity-based importances (one-hot columns summed per source feature):",
        to_markdown_table(top_imp, "feature"),
        f"Permutation importance (mean drop in test ROC AUC over 10 repeats) compared with impurity rank for the "
        f"union of both top-ten lists. Spearman rank correlation between the two rankings across all features: "
        f"{imp['spearman']:.3f}.",
        to_markdown_table(comparison, "feature"),
        importance_comparison_text(imp),
        "Business interpretation of the leading features:",
        "\n".join(f"- {meaning(f)}" for f in dict.fromkeys(list(imp['impurity_top'].index[:5]) + top_perm)),
    ]


def importance_comparison_text(imp):
    top_i = set(imp["impurity_top"].index)
    top_p = set(imp["permutation"].head(len(top_i)).index)
    shared = [f for f in imp["impurity_top"].index if f in top_p]
    delay_features = [f for f in ("delay_min", "delay_ratio", "actual_delivery_min") if f in imp["impurity_top"].index]
    share = imp["impurity_top"][delay_features].sum() if delay_features else 0.0
    nonpositive = [f for f in imp["impurity_top"].index if imp["permutation"].loc[f, "mean"] <= 0]
    return (f"{len(shared)} of the ten features appear in both top-ten lists: "
            + ", ".join(f"`{f}`" for f in shared) + f". The three post-delivery timing features together hold "
            f"{pct(share)} of the impurity importance. "
            + (f"Features with zero or negative permutation importance despite a top-ten impurity rank: "
               + ", ".join(f"`{f}`" for f in nonpositive) + ". " if nonpositive else "")
            + "Impurity importance is computed from training splits and favours continuous columns with many split "
            "points, so it can reward noise. Permutation importance measures the loss in held-out ROC AUC when a "
            "column is shuffled; it is the more reliable guide when the two disagree. Because correlated timing "
            "features share credit, their individual permutation scores understate their joint effect.")


def fairness_section(r):
    table, diff = r["fairness"], r["differences"]
    a, b = FAIRNESS_GROUPS
    exceeded = [name for name, value in diff.items() if value > 0.10]
    return [
        "## B8. Fairness evaluation",
        f"Champion model at `RISK_THRESHOLD` = {r['threshold']}, evaluated separately by city tier on the hold-out test set. "
        "Recall confidence bounds are 95% Wilson intervals.",
        to_markdown_table(table, "group"),
        to_markdown_table(pd.DataFrame({"absolute_difference": diff}), "metric"),
        f"The predicted-positive rate differs by {diff['demographic_parity_difference']:.3f}, recall by "
        f"{diff['recall_difference']:.3f} and precision by {diff['precision_difference']:.3f}. The working tolerance "
        "used here is 0.10, a judgement call and not a regulatory standard. "
        + (f"All three gaps are within it."
           if not exceeded else f"Above tolerance: {', '.join(exceeded)}."),
        f"Actual refund rates in the test set are {pct(table.loc[a, 'actual_refund_rate'])} for {a} and "
        f"{pct(table.loc[b, 'actual_refund_rate'])} for {b}, while mean delay is {table.loc[a, 'mean_delay_min']:.1f} "
        f"and {table.loc[b, 'mean_delay_min']:.1f} minutes. The model scores mostly on delay, so groups that are "
        "delayed more are flagged more often even when their actual refund rates are similar. `city_tier` is itself "
        "a model input.",
        f"The {b} group has only {int(table.loc[b, 'actual_positives'])} actual refund orders against "
        f"{int(table.loc[a, 'actual_positives'])} for {a}. Recall rests on very few events, and the intervals above "
        "are wide and overlap, so the observed differences cannot be separated from sampling noise. These small "
        "counts also make precision unstable. Whether the gaps are acceptable therefore cannot be settled on this test set.",
        "Practical mitigations (none applied here, and no predictions were altered): calibrate a separate threshold "
        "per tier using cross-validated training predictions, reweight training samples so both tiers contribute "
        "equally, or drop `city_tier` and its close proxies and re-check the gaps. Any change should be validated "
        "on more Tier-2 refund cases before use.",
    ]


def versioning_section(r):
    return [
        "## B9. Model versions and prediction",
        f"- `models/model_v1.pkl`: untuned {MODEL_LABELS[r['v1']]} pipeline, selected by CV average precision.\n"
        f"- `models/model_v2.pkl`: tuned {MODEL_LABELS[r['champion']]} champion pipeline.\n"
        "Both are full fitted pipelines (preprocessing and estimator) saved with joblib and trained on the "
        "training split only. See `models/model_registry.md`. `src/predict.py` provides `load_model`, `predict_one` "
        "and `predict_batch`. The unknown-customer rule is documented in its module docstring.",
    ]


def limitations_section(r):
    return [
        "## Limitations and known simplifications",
        "- **Post-delivery features.** `actual_delivery_min`, `delay_min` and `delay_ratio` are known only after "
        "delivery. They suit the post-delivery customer-care use case, but these models do not predict refund risk "
        "before delivery and must not be described that way.",
        "- **Full-dataset statistics.** Customer segmentation, medians used for imputation and the IQR fence were "
        "computed on the complete dataset, as the assessment requests. This is a known simplification and a mild "
        "form of information sharing between train and test.",
        "- **Test-set threshold.** See B6. Test metrics at the selected threshold are not an independent estimate.",
        "- **Small positive counts.** The test set has "
        f"{int(r['split'].loc['test', 'refund'])} refund orders, so test metrics carry wide uncertainty.",
        "- **Synthetic data.** All results describe generated data, not real Swiggy behaviour.",
    ]


def build_report(r):
    sections = [["# Modelling Report: Customer Segments and Refund-Risk Model",
                 f"Generated by `python -m src.run_part_b` on {r['date']}. Every number below comes from that run."]]
    for builder in (segmentation_section, split_section, baseline_section, ensemble_section, tuning_section,
                    threshold_section, regularization_section, fairness_section, versioning_section,
                    limitations_section):
        sections.append(builder(r))
    return "\n\n".join("\n\n".join(s) for s in sections) + "\n"
