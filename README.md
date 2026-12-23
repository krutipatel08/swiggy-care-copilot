# Swiggy Care Copilot

## Overview

A customer-care copilot for a Swiggy-style food delivery service. Answers are meant to come from the
implemented application: generated datasets, trained models, policy retrieval and conversation memory.
The data is synthetic and produced by `src/generate_data.py` with a fixed seed.

Current status: Part A (data audit, cleaning, feature engineering), Part B (customer segments and
refund-risk model), Part C (ticket text classification), Part D (policy retrieval and grounded answers)
and Part E (care agent with tools and memory) are complete. Results are in `docs/modelling_report.md`,
`docs/text_report.md`, `docs/rag_report.md` and `docs/agent_report.md`.

## Setup

Requires Python 3.9 or newer. Everything runs on CPU; no GPU, paid API or external LLM service is used.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Additional environment requirements:

- XGBoost on macOS needs the OpenMP runtime: `brew install libomp`.
- Parts C and D use the free `sentence-transformers/all-MiniLM-L6-v2` model (about 90 MB). It is downloaded
  from Hugging Face on first use and cached in `~/.cache/huggingface`; later runs load it offline from the cache.
  Both parts share one copy through `src.text.get_embedder()`. To fetch it ahead of time:
  `python -c "from src.text import get_embedder; get_embedder()"`.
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
    python -m src.run_part_d         # Part D: policy chunks, policy store, retrieval evaluation, report (seconds)
    python -m src.run_part_e         # Part E: 12-turn conversation, 8 scenarios, agent report (seconds)
    python -m pytest -q              # Parts A to E validation checks

`python -m src.run_part_b` regenerates `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`,
`models/segmenter.pkl`, `models/model_v1.pkl`, `models/model_v2.pkl`, `models/model_registry.md`,
`docs/modelling_report.md`, and rewrites the `RISK_THRESHOLD` line in `src/predict.py`.

`python -m src.run_part_c` retrains both ticket classifiers on the same stratified 80:20 split
(`random_state=42`) and regenerates `models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt` and
`docs/text_report.md`. It also rewrites the `SELECTED_CLASSIFIER` line in `src/text.py` using the rule in the report.
Seeds are fixed for Python, NumPy and PyTorch, so a rerun on the same machine reproduces the models.

`python -m src.run_part_d` builds the policy store from `data/raw/policies.md`: one chunk per policy section,
embedded with the shared model and saved as `data/processed/policy_store.json` (chunk records) and
`data/processed/policy_embeddings.npy` (12 x 384 vectors). Rerun it after editing the policy document; no model
retraining is needed. It also evaluates section, fixed-size and keyword retrieval and the grounded answers, and
writes `docs/rag_report.md`. The answer threshold `MIN_SCORE` is a constant in `src/llm.py`.

Files in `data/raw/` are committed and never modified after generation.

Scoring orders and tickets from Python:

    from src.predict import predict_one, predict_batch, RISK_THRESHOLD
    predict_one(order_dict)                    # cleaned order fields, no refund_requested needed
    predict_batch("in.csv", "out.csv")         # cleaned orders CSV in, probabilities and high_risk flag out

    from src.text import classify_ticket, get_embedder
    classify_ticket("my order has not arrived and it is late")   # ("late_delivery", confidence)
    get_embedder()                             # shared sentence-embedding model for later parts

    from src.rag import retrieve, cosine_sim
    from src.llm import build_prompt, mock_llm, answer
    retrieve("How long do UPI refunds take?", k=3)         # top policy chunks with cosine scores
    answer("Can I use two coupons together?")              # grounded answer ending in [P08], or the refusal

Answers come from the deterministic `mock_llm`; no external LLM API is called.

### Care agent (Part E)

`python -m src.run_part_e` uses the existing models and policy store (nothing is retrained) and writes
`docs/agent_report.md` with the full 12-turn transcript and the scenario results. To chat with the agent:

    from src.agent import run_agent
    from src.memory import Memory
    session = Memory()                                   # one per customer conversation
    run_agent("Hi, I am Aarav from Pune.", session)["answer"]
    run_agent("My order ORD000266 was very late.", session)["answer"]
    result = run_agent("Will I get any compensation for it?", session)
    result["answer"], result["trace"]                    # cited answer and perceive/reason/act/observe trace

Tools in `src/tools.py` (each returns a dict, with an `error` key on failure):

- `get_order_details(order_id)`: order record from `orders_clean.csv` with `delay_min`.
- `check_delay_compensation(order_id)`: P01 credit (INR 100 for 60+ minutes late, 50 for 30 to 59, else 0).
- `predict_refund_risk(order_id)`: champion model probability and flag at `RISK_THRESHOLD`.
- `search_policy(query)`: top three policy chunks and whether the best score reaches `MIN_SCORE`.

`Memory` in `src/memory.py` keeps the conversation buffer, key facts (customer name, city, last order ID)
and per-turn embeddings for `recall(query, k=2)`. `history_for_prompt()` returns the newest messages within
`MAX_CONTEXT_TOKENS = 150` words; key facts and vector memory are kept when older messages drop out.
Models, the order table and the policy store are loaded once per process and reused across requests.

## Repository layout

    data/raw/        generated raw data (committed, read only)
    data/processed/  orders_clean, orders_features, orders_model, customer_segments,
                     policy_store.json and policy_embeddings.npy (Part D policy store)
    docs/            data_audit.md, eda_findings.md, cleaning_and_features.md, modelling_report.md,
                     text_report.md, rag_report.md, agent_report.md
    prompts/         system_prompt.md (static prompt template)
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
      rag.py             policy chunking, policy store, cosine_sim, retrieve, keyword_retrieve
      llm.py             build_prompt, mock_llm, answer, MIN_SCORE
      rag_report.py      Part D report builder
      run_part_d.py      Part D entry point
      tools.py           get_order_details, check_delay_compensation, predict_refund_risk, search_policy
      memory.py          Memory: buffer, key facts, vector memory, context window
      agent.py           run_agent: perceive, reason, act, observe
      agent_report.py    Part E report builder
      run_part_e.py      Part E entry point
    tests/           pytest checks for Parts A to E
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
