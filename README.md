# Swiggy Care Copilot

## Overview

A customer-care copilot for a Swiggy-style food delivery service. Answers are meant to come from the
implemented application: generated datasets, trained models, policy retrieval and conversation memory.
The data is synthetic and produced by `src/generate_data.py` with a fixed seed.

Current status: Part A (repository foundation, data audit, cleaning and feature engineering) is complete.

## Setup

Requires Python 3.9 or newer.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## How to reproduce

Run all commands from the repository root with the virtual environment active.

    python src/generate_data.py      # writes data/raw/orders.csv, tickets.csv, policies.md
    python -m src.run_part_a         # audit, EDA, cleaning, features, docs
    python -m pytest -q              # validation checks

`python -m src.run_part_a` regenerates `docs/data_audit.md`, `docs/eda_findings.md`,
`docs/cleaning_and_features.md`, `data/processed/orders_clean.csv` and `data/processed/orders_features.csv`.
Files in `data/raw/` are committed and never modified by any step after generation.

## Repository layout

    data/raw/        generated raw data (committed, read only)
    data/processed/  orders_clean.csv, orders_features.csv
    docs/            data_audit.md, eda_findings.md, cleaning_and_features.md
    src/
      generate_data.py   data generation script (unchanged original)
      data.py            read_orders, read_tickets, audit_orders, clean_orders
      features.py        build_features
      reports.py         Markdown report builders
      run_part_a.py      Part A pipeline entry point
    tests/           pytest validation for Part A
    models/          reserved for later parts
    reports/         reserved for later parts

## Versions used

| Component | Version |
|---|---|
| Python | 3.9.6 |
| pandas | 2.3.3 |
| numpy | 1.26.4 |
| pytest | 8.4.2 |

Exact pins are in `requirements.txt`.
