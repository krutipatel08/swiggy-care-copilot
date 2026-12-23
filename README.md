# Swiggy Care Copilot

## Overview

A customer-care copilot for a Swiggy-style food delivery service. Answers are meant to come from the
implemented application: generated datasets, trained models, policy retrieval and conversation memory.
The data is synthetic and produced by `src/generate_data.py` with a fixed seed.

Current status: Part A (data audit, cleaning, feature engineering), Part B (customer segments and
refund-risk model) and Part C (ticket text classification) are complete. Results are in
`docs/modelling_report.md` and `docs/text_report.md`.

## Setup

Requires Python 3.9 or newer. Everything runs on CPU; no GPU, paid API or external LLM service is used.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Additional environment requirements:

- XGBoost on macOS needs the OpenMP runtime: `brew install libomp`.
- Part C downloads the free `sentence-transformers/all-MiniLM-L6-v2` model (about 90 MB) from Hugging Face
  on first use and caches it in `~/.cache/huggingface`. Later runs work offline from the cache.
- The lemmatization comparison in Part C uses NLTK WordNet data, downloaded automatically on first use
  (or run `python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"`).
- PyTorch is limited to one thread (`TORCH_THREADS` in `src/text.py`). Multi-threaded PyTorch deadlocks
  in a process where XGBoost has already used OpenMP, which happens when Parts B and C run together.

## How to reproduce

Run all commands from the repository root with the virtual environment active.

    python src/generate_data.py      # writes data/raw/orders.csv, tickets.csv, policies.md
    python -m src.run_part_a         # Part A: audit, EDA, cleaning, features, docs
    python -m src.run_part_b         # Part B: segments, models, tuning, report (about 2 minutes)
    python -m src.run_part_c         # Part C: text statistics, both ticket classifiers, report (under 1 minute)
    python -m pytest -q              # Parts A, B and C validation checks

`python -m src.run_part_b` regenerates `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`,
`models/segmenter.pkl`, `models/model_v1.pkl`, `models/model_v2.pkl`, `models/model_registry.md`,
`docs/modelling_report.md`, and rewrites the `RISK_THRESHOLD` line in `src/predict.py`.

`python -m src.run_part_c` retrains both ticket classifiers on the same stratified 80:20 split
(`random_state=42`) and regenerates `models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt` and
`docs/text_report.md`. It also rewrites the `SELECTED_CLASSIFIER` line in `src/text.py` using the rule in the report.
Seeds are fixed for Python, NumPy and PyTorch, so a rerun on the same machine reproduces the models.

Files in `data/raw/` are committed and never modified after generation.

Scoring orders and tickets from Python:

    from src.predict import predict_one, predict_batch, RISK_THRESHOLD
    predict_one(order_dict)                    # cleaned order fields, no refund_requested needed
    predict_batch("in.csv", "out.csv")         # cleaned orders CSV in, probabilities and high_risk flag out

    from src.text import classify_ticket, get_embedder
    classify_ticket("my order has not arrived and it is late")   # ("late_delivery", confidence)
    get_embedder()                             # shared sentence-embedding model for later parts

## Repository layout

    data/raw/        generated raw data (committed, read only)
    data/processed/  orders_clean, orders_features, orders_model, customer_segments
    docs/            data_audit.md, eda_findings.md, cleaning_and_features.md, modelling_report.md, text_report.md
    models/          segmenter.pkl, model_v1.pkl, model_v2.pkl, model_registry.md,
                     ticket_tfidf_v1.pkl, ticket_mlp_v1.pt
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
      text.py            clean_text, preprocess, tfidf_manual, get_embedder, classify_ticket
      ticket_models.py   ticket split, TF-IDF pipeline, PyTorch MLP training and loading
      text_report.py     Part C report builder
      run_part_c.py      Part C entry point
    tests/           pytest checks for Parts A, B and C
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
| torch | 2.8.0 (CPU) |
| sentence-transformers | 5.1.2 |
| nltk | 3.9.2 |
| pytest | 8.4.2 |
| libomp (macOS, Homebrew) | required by xgboost |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 (384 dimensions) |

Exact pins for directly imported packages are in `requirements.txt`. Transitive dependencies installed with
them include transformers 4.57.6, tokenizers 0.22.2 and huggingface_hub 0.36.2.
