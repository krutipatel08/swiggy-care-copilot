"""Run Part A end to end: audit, EDA, cleaning and feature engineering.

Usage: python -m src.run_part_a
"""

import os

from src.data import clean_orders, read_orders
from src.features import build_features
from src.reports import build_audit_report, build_eda_report, build_prep_report

RAW_ORDERS = os.path.join("data", "raw", "orders.csv")
CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
FEATURES = os.path.join("data", "processed", "orders_features.csv")
DOCS = "docs"


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    raw = read_orders(RAW_ORDERS)
    write_text(os.path.join(DOCS, "data_audit.md"), build_audit_report(raw, RAW_ORDERS))
    write_text(os.path.join(DOCS, "eda_findings.md"), build_eda_report(raw.drop_duplicates()))

    clean = clean_orders(raw)
    os.makedirs(os.path.dirname(CLEAN_ORDERS), exist_ok=True)
    clean.to_csv(CLEAN_ORDERS, index=False)

    features = build_features(clean)
    features.to_csv(FEATURES, index=False)
    write_text(os.path.join(DOCS, "cleaning_and_features.md"), build_prep_report(raw, clean, features))


if __name__ == "__main__":
    main()
