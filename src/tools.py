"""The four care-agent tools. Each returns a dict and reports problems under an 'error' key."""

import os
import re
from functools import lru_cache

import pandas as pd

from src.llm import MIN_SCORE
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import POLICIES_PATH, read_policies, retrieve, section_chunks

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
ORDER_ID_FORMAT = re.compile(r"ORD\d{6}")
COMPENSATION_POLICY = "P01"
COMPENSATION_TIERS = ((60, 100), (30, 50))
POLICY_RESULTS = 3
DETAIL_FIELDS = ["order_id", "city", "payment_mode", "promised_eta_min", "actual_delivery_min", "delay_min",
                 "order_value_inr", "membership_level"]


@lru_cache(maxsize=1)
def orders_table():
    return pd.read_csv(ORDERS_CLEAN_PATH).set_index("order_id", drop=False)


def is_valid_order_id(order_id):
    return isinstance(order_id, str) and ORDER_ID_FORMAT.fullmatch(order_id) is not None


def native(value):
    return value.item() if hasattr(value, "item") else value


def lookup_order(order_id):
    """Full cleaned order record as a dict, or an error dict."""
    if not is_valid_order_id(order_id):
        return {"error": "invalid_order_id", "order_id": order_id,
                "message": "Order IDs are ORD followed by exactly six digits."}
    table = orders_table()
    if order_id not in table.index:
        return {"error": "order_not_found", "order_id": order_id,
                "message": f"No order with ID {order_id} exists in the order records."}
    return {key: native(value) for key, value in table.loc[order_id].items()}


def get_order_details(order_id):
    """Look up an order in orders_clean.csv and return its delivery and payment details with delay_min."""
    try:
        record = lookup_order(order_id)
        if "error" in record:
            return record
        record["delay_min"] = int(record["actual_delivery_min"]) - int(record["promised_eta_min"])
        return {field: record[field] for field in DETAIL_FIELDS}
    except Exception as exc:
        return {"error": "lookup_failed", "order_id": order_id, "message": str(exc)}


def compensation_for_delay(delay_min):
    """INR credit under P01: 100 for 60+ minutes late, 50 for 30 to 59, otherwise 0."""
    for minimum, amount in COMPENSATION_TIERS:
        if delay_min >= minimum:
            return amount
    return 0


def policy_compensation_tiers(path=POLICIES_PATH):
    """(minutes, INR) tiers stated in the P01 text, largest delay first, for checking COMPENSATION_TIERS."""
    section = next(c for c in section_chunks(read_policies(path)) if c["policy_id"] == COMPENSATION_POLICY)
    pairs = re.findall(r"(\d+) minutes or more after the promised ETA.*?(\d+) INR", section["body"])
    return tuple(sorted(((int(m), int(a)) for m, a in pairs), reverse=True))


def check_delay_compensation(order_id):
    """Delay and P01 wallet-credit amount for an order, calculated from its actual delivery data."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    tier = next((minimum for minimum, _ in COMPENSATION_TIERS if delay >= minimum), None)
    return {"order_id": details["order_id"], "delay_min": delay, "compensation_inr": compensation_for_delay(delay),
            "policy_id": COMPENSATION_POLICY, "threshold_met_min": tier}


def predict_refund_risk(order_id):
    """Refund-request probability from the champion model (v2) and its flag at RISK_THRESHOLD."""
    try:
        record = lookup_order(order_id)
        if "error" in record:
            return record
        record.pop("refund_requested", None)
        probability = predict_one(record)
        return {"order_id": order_id, "risk_probability": probability, "risk_threshold": RISK_THRESHOLD,
                "risk_flag": probability >= RISK_THRESHOLD}
    except Exception as exc:
        return {"error": "prediction_failed", "order_id": order_id, "message": str(exc)}


def search_policy(query):
    """Top three policy chunks with cosine scores; 'sufficient' is True when the best score >= MIN_SCORE."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "empty_query", "message": "A policy question is required."}
    try:
        results = retrieve(query, k=POLICY_RESULTS)
    except Exception as exc:
        return {"error": "retrieval_failed", "message": str(exc)}
    top = results[0]["score"] if results else None
    return {"query": query, "min_score": MIN_SCORE, "top_score": top,
            "sufficient": top is not None and top >= MIN_SCORE,
            "results": [{"policy_id": r["policy_id"], "chunk_id": r["chunk_id"], "title": r.get("title"),
                         "body": r.get("body"), "text": r["text"], "score": r["score"]} for r in results]}


def policy_section(policy_id):
    """Original section text of one policy, looked up by ID (not by similarity)."""
    return next((c for c in section_chunks(read_policies()) if c["policy_id"] == policy_id), None)
