# Swiggy Care Copilot

## Overview

A customer-care copilot for a Swiggy-style food delivery service. Answers are meant to come from the
implemented application: generated datasets, trained models, policy retrieval and conversation memory.
The data is synthetic and produced by `src/generate_data.py` with a fixed seed.

Current status: Part A (data audit, cleaning, feature engineering) and Part B (customer segments and
refund-risk model) are complete. Results are in `docs/modelling_report.md`.

## Setup

Requires Python 3.9 or newer.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

XGBoost on macOS needs the OpenMP runtime: `brew install libomp`.

## How to reproduce

Run all commands from the repository root with the virtual environment active.

    python src/generate_data.py      # writes data/raw/orders.csv, tickets.csv, policies.md
    python -m src.run_part_a         # Part A: audit, EDA, cleaning, features, docs
    python -m src.run_part_b         # Part B: segments, models, tuning, report, model files (about 2 minutes)
    python -m pytest -q              # Part A and Part B validation checks

`python -m src.run_part_b` regenerates `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`,
`models/segmenter.pkl`, `models/model_v1.pkl`, `models/model_v2.pkl`, `models/model_registry.md`,
`docs/modelling_report.md`, and rewrites the `RISK_THRESHOLD` line in `src/predict.py`.
Files in `data/raw/` are committed and never modified after generation.

Scoring orders from Python:

    from src.predict import predict_one, predict_batch, RISK_THRESHOLD
    predict_one(order_dict)                    # cleaned order fields, no refund_requested needed
    predict_batch("in.csv", "out.csv")         # cleaned orders CSV in, probabilities and high_risk flag out

## Repository layout

    data/raw/        generated raw data (committed, read only)
    data/processed/  orders_clean, orders_features, orders_model, customer_segments
    docs/            data_audit.md, eda_findings.md, cleaning_and_features.md, modelling_report.md
    models/          segmenter.pkl, model_v1.pkl, model_v2.pkl, model_registry.md
    src/
      generate_data.py   data generation script (unchanged original)
      data.py            read_orders, read_tickets, audit_orders, clean_orders
      features.py        build_features
      reports.py         Markdown builders for Part A reports
      run_part_a.py      Part A entry point
      segments.py        customer segmentation (K-Means)
      train.py           split, pipelines, metrics, cross-validation
      tune.py            GridSearchCV and RandomizedSearchCV
      evaluate.py        threshold costs, regularization, importance, fairness
      modelling_report.py  Part B report builder
      predict.py         load_model, predict_one, predict_batch, RISK_THRESHOLD
      run_part_b.py      Part B entry point
    tests/           pytest checks for Parts A and B
    reports/         reserved for later parts

## Versions used

| Component | Version |
|---|---|
| Python | 3.9.6 |
| pandas | 2.3.3 |
| numpy | 1.26.4 |
| scikit-learn | 1.6.1 |
| xgboost | 2.1.4 (latest release that supports Python 3.9) |
| joblib | 1.5.3 |
| pytest | 8.4.2 |
| libomp (macOS, Homebrew) | required by xgboost |

Exact pins are in `requirements.txt`.
