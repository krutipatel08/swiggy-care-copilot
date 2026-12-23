# Swiggy Care Copilot

## Overview

A customer-care copilot for a Swiggy-style food delivery service, built for an assessment. Answers come
from the implemented application: generated datasets, trained models, policy retrieval and conversation memory.
All data is synthetic and produced by `src/generate_data.py` with a fixed seed, and the policies are the
assessment's generated handbook, not real Swiggy policies.

The project has six parts, all complete:

- **Part A**: data audit, cleaning and feature engineering (`docs/data_audit.md`, `docs/eda_findings.md`,
  `docs/cleaning_and_features.md`).
- **Part B**: customer segments and a refund-risk model (`docs/modelling_report.md`, `models/model_registry.md`).
- **Part C**: ticket text classification (`docs/text_report.md`).
- **Part D**: policy retrieval and grounded answers (`docs/rag_report.md`).
- **Part E**: a care agent with tools and memory (`docs/agent_report.md`).
- **Part F**: a local FastAPI service, batch versus real-time prediction and this model card (`docs/api_log.md`).

Everything runs locally on CPU. No GPU, paid API, cloud service or external LLM is used; answers are produced by
a deterministic mock LLM that restates retrieved context.

## Setup

Requires Python 3.9 (developed and verified on 3.9.6) and macOS or Linux.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    brew install libomp                  # macOS only: OpenMP runtime needed by xgboost

Free model assets, downloaded once and then cached:

    python -c "from src.text import get_embedder; get_embedder()"                    # all-MiniLM-L6-v2, about 90 MB
    python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"     # WordNet for Part C

The embedding model is cached in `~/.cache/huggingface` and the WordNet data in `~/nltk_data`; later runs work
offline. Both are also fetched automatically on first use.

PyTorch is limited to one thread (`TORCH_THREADS` in `src/text.py`). Multi-threaded PyTorch deadlocks in a
process where XGBoost has already used OpenMP, which happens in the API and the agent, where both models run.

## How to reproduce

Run every command from the repository root with the virtual environment active, in this order. All of them were
run from a fresh clone with a new virtual environment built from `requirements.txt` (see Versioning).

    python src/generate_data.py      # data/raw/orders.csv, tickets.csv, policies.md (fixed seed)
    python -m src.run_part_a         # Part A: audit, EDA, cleaning, features and their docs
    python -m src.run_part_b         # Part B: segments, models, tuning, threshold, fairness, registry (about 2 minutes)
    python -m src.run_part_c         # Part C: text statistics, both ticket classifiers, report (under 1 minute)
    python -m src.run_part_d         # Part D: policy chunks, policy store, retrieval and answer evaluation
    python -m src.run_part_e         # Part E: 12-turn conversation, 8 scenarios, agent report
    python -m pytest -q              # all tests for Parts A to F

Local API (one worker, bound to localhost):

    python -m uvicorn app:app --host 127.0.0.1 --port 8000

Interactive documentation is at http://127.0.0.1:8000/docs. With the server running, in a second terminal:

    python -m src.run_part_f         # prediction benchmark and real HTTP request log -> docs/api_log.md

What each runner writes:

- `run_part_b` regenerates `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`, the three
  Part B model files, `models/model_registry.md` and `docs/modelling_report.md`, and rewrites the
  `RISK_THRESHOLD` line in `src/predict.py`.
- `run_part_c` retrains both ticket classifiers on the stratified 80:20 split (`random_state=42`), rewrites
  `models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt` and `docs/text_report.md`, and the
  `SELECTED_CLASSIFIER` line in `src/text.py`.
- `run_part_d` rebuilds `data/processed/policy_store.json` and `policy_embeddings.npy` from `data/raw/policies.md`.
- `run_part_e` uses the existing models and store and writes `docs/agent_report.md`.
- `run_part_f` writes `data/processed/orders_risk_batch.csv` and `docs/api_log.md`. It stops if the
  logging session already exists on the server, so restart the server before rerunning it.

Seeds are fixed for Python, NumPy, scikit-learn, XGBoost and PyTorch. Files in `data/raw/` are never modified
after generation.

### Using the components from Python

    from src.predict import predict_one, predict_batch, RISK_THRESHOLD
    predict_one(order_dict)                    # cleaned order fields, no refund_requested needed
    predict_batch("in.csv", "out.csv")         # cleaned orders CSV in; order IDs, probabilities, high_risk out

    from src.text import classify_ticket
    classify_ticket("my order has not arrived and it is late")   # ("late_delivery", confidence)

    from src.rag import retrieve, cosine_sim
    from src.llm import build_prompt, mock_llm, answer
    retrieve("How long do UPI refunds take?", k=3)         # top policy chunks with cosine scores
    answer("Can I use two coupons together?")              # grounded answer ending in [P08], or the refusal

    from src.agent import run_agent
    from src.memory import Memory
    session = Memory()                                     # one per customer conversation
    run_agent("My order ORD000266 was very late.", session)["answer"]
    result = run_agent("Will I get any compensation for it?", session)
    result["answer"], result["trace"]                      # cited answer and perceive/reason/act/observe trace

Agent tools in `src/tools.py` (each returns a dict, with an `error` key on failure):

- `get_order_details(order_id)`: order record from `orders_clean.csv` with `delay_min`.
- `check_delay_compensation(order_id)`: P01 credit (INR 100 for 60+ minutes late, 50 for 30 to 59, else 0).
- `predict_refund_risk(order_id)`: champion model probability and flag at `RISK_THRESHOLD`.
- `search_policy(query)`: top three policy chunks and whether the best score reaches `MIN_SCORE`.

`Memory` in `src/memory.py` keeps the conversation buffer, key facts (customer name, city, last order ID) and
per-turn embeddings for `recall(query, k=2)`. `history_for_prompt()` returns the newest messages within
`MAX_CONTEXT_TOKENS = 150` words; key facts and vector memory survive when older messages drop out.

### API

| Endpoint | Input | Output |
|---|---|---|
| `GET /health` | none | `status`, `model_version`; HTTP 503 if any model or data artifact cannot load |
| `POST /predict-risk` | one cleaned order (same fields as `orders_clean.csv` without `refund_requested`; `order_date` as YYYY-MM-DD; `order_id` optional) | `risk_probability`, `risk_threshold`, `risk_flag`, `model_version` |
| `POST /triage` | `{"text": ...}` | `category`, `confidence` (classifier score, not a calibrated probability) |
| `POST /ask` | `{"message": ..., "session_id": ...}` | `answer`, `trace`, `session_id`, `turn` |

Invalid JSON returns 400. Missing fields, wrong types, out-of-range numbers, unknown categories, blank text and
bad session IDs return 422. Agent-level outcomes (malformed or unknown order IDs, unsupported questions) return
200 with the agent's answer and trace. Error bodies never include stack traces or file paths.

Session memory lives in the server process: sessions reset when it restarts and are not shared between workers,
so run a single worker. A production deployment would need authenticated session ownership and persistent
session storage.

## Repository layout

    app.py           FastAPI service (four endpoints)
    data/raw/        generated raw data (committed, read only)
    data/processed/  orders_clean, orders_features, orders_model, customer_segments, orders_risk_batch,
                     policy_store.json and policy_embeddings.npy
    docs/            data_audit.md, eda_findings.md, cleaning_and_features.md, modelling_report.md,
                     text_report.md, rag_report.md, agent_report.md, api_log.md, final_checklist.md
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
      predict.py         load_model, predict_one, predict_frame, predict_batch, RISK_THRESHOLD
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
      run_part_f.py      Part F benchmark and HTTP request log
    tests/           pytest checks for Parts A to F
    reports/         empty placeholder from project setup (all reports are in docs/)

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
| fastapi | 0.128.8 |
| pydantic | 2.13.5 |
| uvicorn | 0.39.0 |
| httpx | 0.28.1 |
| pytest | 8.4.2 |
| libomp (macOS, Homebrew) | required by xgboost |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 (384 dimensions) |

Exact pins for directly imported packages are in `requirements.txt`. Transitive dependencies installed with
them include transformers 4.57.6, tokenizers 0.22.2, huggingface_hub 0.36.2 and starlette 0.49.3.

## Results summary

All values are copied from the generated reports named in each row. Test-set figures use the 800-order (Part B)
or 180-ticket (Part C) hold-out sets.

**Part B: refund-risk model** (`docs/modelling_report.md`, `models/model_registry.md`)

| Model | Threshold | Precision | Recall | F1 | ROC AUC | FP | FN | Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| Tuned XGBoost (champion, v2) | 0.5 (default) | 0.9474 | 0.2118 | 0.3462 | 0.7917 | 1 | 67 | 8055 |
| Tuned XGBoost (champion, v2) | 0.2 (selected `RISK_THRESHOLD`) | 0.3540 | 0.4706 | 0.4040 | 0.7917 | 73 | 45 | **6495** (minimum) |
| Logistic regression (v1, untuned) | 0.5 | 0.9000 | 0.2118 | 0.3429 | 0.7910 | 2 | 67 | - |

Cost = FP x 15 + FN x 120. The champion was chosen by 5-fold CV average precision (0.4057 against 0.4056 for the
tuned random forest, a statistical tie). The threshold was chosen on the test set, so its test metrics are not an
independent estimate.

**Part C: ticket classification** (`docs/text_report.md`)

| Classifier | Test accuracy | Test macro-F1 |
|---|---|---|
| TF-IDF + logistic regression | 0.9500 | 0.9500 |
| Sentence embeddings + PyTorch MLP (**selected**) | 0.9778 | 0.9778 |

**Part D: policy retrieval** (`docs/rag_report.md`, 12 policy questions and 3 out-of-scope questions)

| Method | Hit@1 | Hit@3 |
|---|---|---|
| Section semantic | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-size semantic | 9/12 (75.0%) | 12/12 (100.0%) |
| Keyword baseline | 5/12 (41.7%) | 6/12 (50.0%) |

With `MIN_SCORE = 0.2`: 10 of 12 policy questions are answered from the correct policy, 0 are wrongly refused,
2 (P01 and P12) are answered from the wrong policy, and 3 of 3 out-of-scope questions get the exact refusal.

**Part E: care agent** (`docs/agent_report.md`)

- 12-turn conversation in one session: turn 3 reuses ORD000266 and reports a 104-minute delay and INR 100 with
  [P01]; turn 11 returns Aarav and ORD000266 from key facts after turns 1 to 7 had left the prompt window; turn 12
  recalls turn 6 (similarity 0.555).
- Scenarios: 8 of 8 pass.
- Context window: every turn stays within `MAX_CONTEXT_TOKENS = 150` (largest 148).

**Part F: API and prediction serving** (`docs/api_log.md`)

- 23 of 23 real HTTP requests behaved as expected, including 11 rejected invalid requests and the session A/B
  memory check.
- One run on this machine: 100 warm `predict_one` calls took 475.4 ms (4.75 ms each); `predict_batch` on 4,000
  orders took 31.1 ms including CSV input and output (0.0078 ms per order). Loading the model and segment
  artifacts took 17.9 ms. Timings vary between runs.
- Single versus batch probabilities: maximum difference 0.0 in memory across 25 compared orders (and the 100
  benchmarked orders), 1.1e-16 after writing the CSV; risk flags identical.

## Model card

**Models and versions**

- `refund-risk v2` (`models/model_v2.pkl`, champion): scikit-learn pipeline with one-hot encoding of
  `distance_band` and `customer_segment`, passthrough of the other 33 numeric and binary features, and an
  `XGBClassifier` (500 trees, max depth 3, learning rate 0.01, subsample 0.8, min child weight 3, reg_lambda 10).
  Decision threshold `RISK_THRESHOLD = 0.2`.
- `refund-risk v1` (`models/model_v1.pkl`): untuned logistic regression pipeline with standardization, kept for
  comparison and rollback.
- `segmenter` (`models/segmenter.pkl`): StandardScaler and K-Means (K = 3) on order frequency, average order value
  and tenure; names New customers, Frequent orderers and Big spenders.
- `ticket-classifier mlp v1` (`models/ticket_mlp_v1.pt`, selected): `all-MiniLM-L6-v2` sentence embeddings (384)
  into Linear(384, 128), ReLU, Dropout(0.3), Linear(128, 6); Adam, learning rate 0.001, weight decay 0.0001,
  150 epochs. `ticket-classifier tfidf v1` (`models/ticket_tfidf_v1.pkl`) is the TF-IDF and logistic regression
  alternative.
- Policy retrieval: 12 section chunks embedded with the same model, cosine similarity, `MIN_SCORE = 0.2`.

**Intended use**: helping a care agent or a demo assistant prioritise and explain post-delivery cases on this
synthetic dataset: estimating which delivered orders are likely to lead to a refund request, routing ticket text
to one of six categories, and quoting the matching assessment policy with a citation. All outputs are advisory.

**Training data**: entirely synthetic. 4,000 orders (4,080 rows with 80 injected duplicates) from 1,048
customers in 10 Indian cities, generated with seed 2604; 10.7% of orders have `refund_requested = 1`; 169 missing
restaurant ratings and 195 missing ages were imputed with medians; 8 injected order-value outliers were kept, and
410 orders above the IQR fence are flagged as `is_high_value_order` rather than removed. 900 tickets, exactly 150 per category, built from templates with noise and distractor clauses. The
policies are the 12 generated assessment policies.

**Evaluation**: stratified 80:20 splits (`random_state=42`); 5-fold stratified cross-validation and
hyperparameter search on training data only; hold-out test metrics; cost-based threshold comparison; Metro versus
Tier-2 fairness check; L1/L2, impurity and permutation importance; ticket macro-F1 and confusion matrices;
retrieval Hit@1/Hit@3; refusal tests; end-to-end agent scenarios and API tests.

**Fairness findings** at threshold 0.2 (`docs/modelling_report.md`, B8): predicted-positive rate 12.8% for Metro
and 19.3% for Tier-2 (difference 0.065), recall 0.448 and 0.556 (difference 0.108, above the 0.10 working
tolerance), precision 0.370 and 0.313 (difference 0.058). Tier-2 has only 18 refund cases in the test set and the
95% recall intervals overlap heavily, so the gap cannot be separated from noise. Tier-2 orders are on average
more delayed (18.5 against 13.9 minutes), and the model relies mainly on delay.

**Important statements**

- All data is synthetic, and the system uses assessment-generated policies.
- Refund-risk predictions rely on post-delivery features (`actual_delivery_min`, `delay_min`, `delay_ratio`).
  The model is not validated for, and must not be used for, prediction before delivery.
- Classifier confidence is a softmax score and is not calibrated; it is overconfident on short or off-topic
  messages.
- Model selection, the 0.2 threshold, the ticket-classifier choice and `MIN_SCORE` were all chosen using the
  same hold-out or evaluation questions they are reported on. The reported scores are therefore optimistic.
- Policy retrieval can return the wrong policy (2 of 12 evaluation questions) and the mock LLM cannot detect it.
- Human review is required for high-impact decisions and for every actual refund or compensation approval. The
  system does not process payments, approve refunds or issue credits.

**Limitations**: small test sets (85 refund orders, 30 tickets per category, 12 policy questions); templated
tickets with heavy overlap between training and test wording; segmentation and imputation statistics computed on
the full dataset; regex-based agent intents; in-process session memory; single seed for the MLP.

**Inappropriate uses**: automatic refund approval or rejection; deciding compensation without the policy rule and
a human; any use on real customers or real orders without retraining and validation on real data; prediction
before delivery; credit, fraud or eligibility decisions about individuals; treating classifier confidence or risk
probability as a guarantee.

This project is not production-ready. Passing tests on synthetic data does not show real-world performance.

## Monitoring and retraining

No live monitoring is running; this is a proposed plan. Baselines come from the project results, and the alert
thresholds are proposed operating values, not thresholds proven in production.

| Signal | Baseline (source) | Frequency | Proposed alert | Action |
|---|---|---|---|---|
| Refund-request rate | 10.7% of orders (427 of 4,000, `orders_clean.csv`) | Weekly | Below 8% or above 14% over a week with at least 1,000 orders | Check data pipeline and policy changes; if real, retrain v2 on recent labelled orders |
| Delivery delay distribution | Mean 14.4 min, median 12 min, 90th percentile 28 min; 8.6% of orders 30+ min late (`orders_clean.csv`) | Daily | 90th percentile above 38 min, or share 30+ min late above 15%, for 3 days | Investigate operations; recheck model calibration and compensation volumes |
| Prediction distribution | Mean probability 0.108; 13.5% flagged at 0.2 (`orders_risk_batch.csv`, all 4,000 orders, including training rows) | Daily batch | Flag rate outside 8% to 20%, or mean probability shifts by more than 0.03 | Compare feature distributions with training data; retrain or re-select the threshold on new validation data |
| Ticket classification macro-F1 | 0.9778 on the 180-ticket test set (`docs/text_report.md`) | Monthly, on at least 180 newly labelled tickets | Below 0.90, or any category F1 below 0.85 | Review errors, add labelled tickets, retrain the MLP |
| Ticket category distribution | 1/6 of tickets per category (`tickets.csv`) | Weekly | Any category above 30% or below 8% of tickets | Check for new complaint types or an outage before retraining |
| Policy retrieval accuracy | Hit@1 10/12, Hit@3 11/12 (`docs/rag_report.md`) | After every policy change, and monthly | Hit@1 below 75% on a labelled question set | Fix chunks or wording, rebuild the store, re-check `MIN_SCORE` |
| Out-of-scope refusal rate | 3 of 3 refused (`docs/rag_report.md`) | Monthly, on at least 30 labelled out-of-scope questions | Refusal below 90%, or false refusals of policy questions above 10% | Re-select `MIN_SCORE` on a held-out question set |
| Fairness (Metro versus Tier-2) | Recall difference 0.108, parity difference 0.065 (`docs/modelling_report.md`) | Monthly, once each group has at least 50 refund cases | Recall or parity difference above 0.15 | Investigate the delay mix; consider per-group thresholds or reweighting, with human review |

Retraining needs newly labelled outcomes and must repeat the Part B process: the same split rules, training-only
CV and tuning, the cost analysis on a separate validation set and the fairness check, followed by a new registry
entry. Changing `data/raw/policies.md` (for example the P01 thresholds) does not need model retraining: rerun
`python -m src.run_part_d` to rebuild the retrieval store, check the retrieval and refusal results, and update
`COMPENSATION_TIERS` in `src/tools.py` (a test compares it with the P01 text).

## Versioning

**Tracked in Git**: all source code, `app.py`, tests, `prompts/system_prompt.md`, `requirements.txt`, the README
and every report in `docs/`, `models/model_registry.md`, the generated raw data, the processed datasets and the
trained model files. The assessment requires the data and models to be committed, and they are small (largest
file about 0.6 MB). `.gitignore` excludes virtual environments, Python caches, credentials, logs and temporary files.

**Large artifacts in a future project**: datasets and model files would move to DVC (or an equivalent such as
Git LFS or a model registry) with remote object storage. Git would keep the small `.dvc` pointer files, the
pipeline definition (`dvc.yaml` stages mirroring the `run_part_*` runners) and the parameters, so each commit
still identifies exact data and model versions. DVC is not a dependency of this assessment.

**What a model version must record**: the training data version (file hash or DVC revision), the feature schema
and transformations (column order, encodings, distance bins, membership codes), hyperparameters and seeds, the
library versions, the split and evaluation method, and the evaluation metrics. Without all of these a stored
model cannot be reproduced, compared fairly with a new one, or safely rolled back, because the same weights
behave differently with another feature order or encoding. `models/model_registry.md` records the file,
training data, model type, hyperparameters, ROC AUC, F1 and training date for v1 and v2, and the fitted pipeline
inside each `.pkl` keeps the exact feature names and order.

**Reproducing a specific model**: check out the commit that produced it, create the environment from that
commit's `requirements.txt`, install libomp on macOS, and run `python src/generate_data.py`,
`python -m src.run_part_a` and then the runner for the model (`run_part_b` for v1, v2 and the segmenter,
`run_part_c` for the ticket classifiers). Compare the regenerated report and registry metrics with the committed
ones. This was done from a fresh clone with a new virtual environment: every runner, the API log and the test
suite ran successfully, raw data, `model_v1.pkl`, `model_v2.pkl` and both ticket classifiers were byte-identical,
and the reports differed only in their generation date and measured timings. `segmenter.pkl` differed only by
floating-point rounding in the K-Means centroids (at most 2.2e-16) with identical cluster labels and segment
names, so the protected-file test compares that file by content. In general, compare metrics and predictions
rather than binary file hashes.

## Responsible AI checklist

| # | Item | Status | Evidence | Reference | Remaining limitation |
|---|---|---|---|---|---|
| 1 | Data representativeness | Not Met | Data is synthetic from one generator and seed; Metro orders are 79.6% and Tier-2 20.4%; tickets are templated and perfectly balanced | `src/generate_data.py`, `docs/data_audit.md`, `docs/text_report.md` | Synthetic data does not establish real-world representativeness; real data is needed |
| 2 | Missing data and outlier handling | Met | 80 duplicates removed; 169 ratings and 195 ages imputed with medians and justified; IQR outliers counted and 410 high-value orders flagged, none deleted | `src/data.py`, `docs/cleaning_and_features.md`, `docs/eda_findings.md` | Imputation and IQR statistics use the full dataset, not only training data |
| 3 | Bias evaluation across groups | Met | Metro versus Tier-2 predicted-positive rate, recall and precision with Wilson intervals at the selected threshold; recall gap 0.108 reported as above tolerance | `docs/modelling_report.md` (B8) | Only one grouping evaluated; 18 Tier-2 refund cases; no mitigation applied |
| 4 | Cross-validation stability | Met | 5-fold stratified CV mean and standard deviation for all models and searches (champion CV ROC AUC 0.7731, std 0.0301); training-only CV for the ticket text options | `docs/modelling_report.md` (B4, B5), `docs/text_report.md` | Threshold and classifier selection used the hold-out set; the MLP used one seed |
| 5 | Explainability | Met | L1 coefficients, impurity and permutation importance with business interpretation; agent traces record each thought, tool call and observation; answers cite policy IDs | `docs/modelling_report.md` (B7), `docs/agent_report.md`, `/ask` trace | No per-prediction explanation (for example SHAP) for the risk model |
| 6 | Privacy | Not Met | Data contains only synthetic IDs and no real personal data; session memory stays in process and is not written to disk | `app.py`, `src/memory.py` | No authentication, access control, retention limits or consent handling; customer messages are held in memory per session |
| 7 | Human oversight for high-risk decisions | Not Met | Outputs are advisory: the agent states that risk is a prediction, not eligibility or an approved refund, and never issues credits; P12 human review is quoted | `src/agent.py`, `docs/agent_report.md` | No review queue, approval workflow or override logging is implemented |
| 8 | Continuous monitoring | Not Met | A monitoring plan with baselines, frequencies and proposed alert thresholds is documented | README "Monitoring and retraining" | Planned only; no live monitoring, alerting or drift detection is running |
