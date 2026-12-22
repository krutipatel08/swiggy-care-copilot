"""Run Part A end to end: audit, EDA, cleaning and feature engineering.

Usage: python -m src.run_part_a
"""

import os

from src.data import clean_orders, read_orders
from src.reports import build_audit_report

RAW_ORDERS = os.path.join("data", "raw", "orders.csv")
DOCS = "docs"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    raw = read_orders(RAW_ORDERS)
    write(os.path.join(DOCS, "data_audit.md"), build_audit_report(raw, RAW_ORDERS))


if __name__ == "__main__":
    main()
