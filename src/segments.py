"""Customer segmentation: K-Means on standardized behavioural variables."""

import os

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")
MODEL_DATA_PATH = os.path.join("data", "processed", "orders_model.csv")
SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")

SEGMENT_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
K_VALUES = [2, 3, 4, 5, 6]
RANDOM_STATE = 42

TRAIT_NAMES = {
    ("orders_last_90d", 1): "Frequent orderers",
    ("orders_last_90d", -1): "Infrequent orderers",
    ("avg_order_value_inr", 1): "Big spenders",
    ("avg_order_value_inr", -1): "Budget orderers",
    ("customer_tenure_days", 1): "Long-tenure customers",
    ("customer_tenure_days", -1): "New customers",
}


def build_customer_table(features):
    """Return one row per customer_id with the segmentation variables.

    The three variables must be constant within a customer; otherwise a ValueError is raised.
    """
    spread = features.groupby("customer_id")[SEGMENT_FEATURES].nunique().max().max()
    if spread > 1:
        raise ValueError("Segmentation variables vary within a customer")
    columns = ["customer_id"] + SEGMENT_FEATURES
    return features[columns].drop_duplicates("customer_id").reset_index(drop=True)


def fit_scaler(customers):
    return StandardScaler().fit(customers[SEGMENT_FEATURES])


def evaluate_k(scaled, k_values=K_VALUES):
    """Return inertia and silhouette score for each K."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(scaled)
        rows.append({"k": k, "inertia": model.inertia_,
                     "silhouette": silhouette_score(scaled, model.labels_)})
    return pd.DataFrame(rows).set_index("k")


def select_k(scores):
    """Select K with the highest silhouette score."""
    return int(scores["silhouette"].idxmax())


def name_segments(kmeans):
    """Name each cluster after its most extreme standardized centroid coordinate.

    Duplicate names are disambiguated with the cluster label.
    """
    centers = pd.DataFrame(kmeans.cluster_centers_, columns=SEGMENT_FEATURES)
    names = {}
    for label, row in centers.iterrows():
        feature = row.abs().idxmax()
        names[label] = TRAIT_NAMES[(feature, 1 if row[feature] > 0 else -1)]
    duplicated = pd.Series(names).duplicated(keep=False)
    return {label: f"{name} (cluster {label})" if duplicated[label] else name for label, name in names.items()}


def fit_segmenter(customers, k):
    """Fit the scaler and K-Means model and return them with metadata as a dict artifact."""
    scaler = fit_scaler(customers)
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(
        scaler.transform(customers[SEGMENT_FEATURES]))
    return {"scaler": scaler, "kmeans": kmeans, "features": SEGMENT_FEATURES, "k": k,
            "segment_names": name_segments(kmeans)}


def assign_segments(df, segmenter):
    """Return segment names for rows that contain the three segmentation variables."""
    scaled = segmenter["scaler"].transform(df[segmenter["features"]])
    labels = segmenter["kmeans"].predict(scaled)
    return pd.Series(labels, index=df.index).map(segmenter["segment_names"])


def segment_profile(customers, orders):
    """Segment sizes, mean segmentation variables and order-level refund rate."""
    profile = customers.groupby("customer_segment").agg(
        customers=("customer_id", "count"),
        **{f"mean_{c}": (c, "mean") for c in SEGMENT_FEATURES})
    refund = orders.groupby("customer_segment")["refund_requested"].agg(orders="count", refund_rate="mean")
    return profile.join(refund)


def run_segmentation(features_path=FEATURES_PATH):
    """Run Task B1, save its artifacts and return the results needed for reporting."""
    features = pd.read_csv(features_path)
    customers = build_customer_table(features)
    scaler = fit_scaler(customers)
    scores = evaluate_k(scaler.transform(customers[SEGMENT_FEATURES]))
    k = select_k(scores)
    segmenter = fit_segmenter(customers, k)

    customers["customer_segment"] = assign_segments(customers, segmenter)
    orders = features.merge(customers[["customer_id", "customer_segment"]], on="customer_id", how="left",
                            validate="many_to_one")
    profile = segment_profile(customers, orders)

    os.makedirs(os.path.dirname(MODEL_DATA_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(SEGMENTER_PATH), exist_ok=True)
    customers.to_csv(SEGMENTS_PATH, index=False)
    orders.to_csv(MODEL_DATA_PATH, index=False)
    joblib.dump(segmenter, SEGMENTER_PATH)
    return {"scores": scores, "k": k, "profile": profile, "customers": customers, "orders": orders,
            "segmenter": segmenter}
