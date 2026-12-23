# Final Assessment Checklist

Status of every Part A to F requirement against the actual repository at the final commit. "Passed" means the
requirement is implemented and was verified by the named test or report; documented limitations are listed in
the result column instead of being hidden. No marks or grades are claimed.

Verification run: `python -m pytest -q` passed 225 tests (Part A 12, B 17, C 29, D 51, E 74, F 42). A fresh clone with
a new virtual environment built from `requirements.txt` ran every runner, the API log and the test suite
successfully (see README, Versioning).

## Part A: foundation, audit, cleaning, features

| Task | Requirement | Status | Supporting file | Verification result |
|---|---|---|---|---|
| A1 | README with overview, setup, reproduce, layout, versions; pinned requirements | Passed | `README.md`, `requirements.txt` | All headings present (`test_readme_headings_and_results_match_reports`); 13 pinned packages installed cleanly in a new environment |
| A2 | `read_orders`, `read_tickets`, `audit_orders`; audit saved as Markdown | Passed | `src/data.py`, `docs/data_audit.md` | 4,080 x 21, 80 duplicate rows, 169 missing ratings, 195 missing ages (`test_audit_contents`) |
| A3 | Five-number summaries, skew, IQR outliers, correlations, refund rates by group | Passed | `docs/eda_findings.md` | `order_value_inr` most skewed (12.59); `actual_delivery_min` strongest correlation (0.332) |
| A4 | `clean_orders`: dedupe, DD-MM-YYYY dates, imputation, high-value flag, no in-place change | Passed | `src/data.py`, `data/processed/orders_clean.csv`, `docs/cleaning_and_features.md` | 4,000 rows, 0 missing, unique IDs, input unchanged (`test_clean_*`) |
| A5 | `build_features`: date, delay, ratio, value per item, distance bands, ordinal membership, one-hot, no scaling | Passed | `src/features.py`, `data/processed/orders_features.csv` | Calculations, band coverage, Basic < Silver < Gold verified (`test_feature_calculations`, `test_membership_encoding_order`) |
| A6 | Validation tests; raw hashes unchanged | Passed | `tests/test_part_a.py` | 12 passed |

## Part B: segments and refund-risk model

| Task | Requirement | Status | Supporting file | Verification result |
|---|---|---|---|---|
| B1 | K-Means K = 2 to 6, inertia and silhouette, named segments, profile, join | Passed | `src/segments.py`, `models/segmenter.pkl`, `docs/modelling_report.md` | 1,048 customers, 4,000 joined orders, K = 3 (silhouette 0.700) |
| B2 | Stratified 80:20 split, no ID or target leakage, train-only preprocessing | Passed | `src/train.py` | 3,200 / 800 rows; leakage and scaler-mean tests pass |
| B3 | Always-no-refund baseline and logistic regression metrics | Passed | `docs/modelling_report.md` | Baseline accuracy 0.8938; logistic regression ROC AUC 0.791 |
| B4 | Random forest (OOB) and XGBoost, 5-fold CV, overfitting gap | Passed | `docs/modelling_report.md` | CV ROC AUC 0.766 / 0.736 / 0.712; RF OOB 0.9031 (tuned) |
| B5 | GridSearchCV and RandomizedSearchCV on training data; champion by CV | Passed | `src/tune.py` | 27 and 20 candidates; champion tuned XGBoost (CV AP 0.4057, a tie with RF 0.4056, documented) |
| B6 | Thresholds 0.2 to 0.5 with FP 15 / FN 120 costs; `RISK_THRESHOLD` | Passed | `src/predict.py` | 0.2 selected (INR 6495); test-set selection limitation documented |
| B7 | L1 vs L2, zero coefficients, impurity and permutation importance | Passed | `docs/modelling_report.md` | L1 zeroes 32 of 41 coefficients |
| B8 | Metro vs Tier-2 fairness at `RISK_THRESHOLD` | Passed | `docs/modelling_report.md` | Parity 0.065, recall 0.108 (above the 0.10 working tolerance, reported), precision 0.058 |
| B9 | `model_v1.pkl`, `model_v2.pkl`, registry, `load_model`, `predict_one`, `predict_batch` | Passed | `models/`, `src/predict.py` | Both versions load; probabilities in [0, 1]; registry entries complete |

## Part C: ticket text classification

| Task | Requirement | Status | Supporting file | Verification result |
|---|---|---|---|---|
| C1 | CPU PyTorch, sentence-transformers, pinned | Passed | `requirements.txt` | torch 2.8.0, sentence-transformers 5.1.2 |
| C2 | `clean_text`, `preprocess`, stemming vs lemmatization examples | Passed | `src/text.py`, `docs/text_report.md` | All 900 tickets cleaned; Porter stemming selected with training-only CV |
| C3 | BoW and TF-IDF statistics, manual TF-IDF | Passed | `docs/text_report.md` | 900 x 170, 96.09% zeros; `tfidf_manual` = 0.3885 matches the worked arithmetic |
| C4 | Class distribution | Passed | `docs/text_report.md` | 150 per category, 900 total |
| C5 | TF-IDF + logistic regression, macro-F1 >= 0.85 | Passed | `models/ticket_tfidf_v1.pkl` | Macro-F1 0.9500; vectorizer fitted on training tickets only |
| C6 | Embeddings + PyTorch MLP, 384 dims, >= 100 epochs, loss log | Passed | `models/ticket_mlp_v1.pt` | Macro-F1 0.9778; 15 loss entries over 150 epochs |
| C7 | Comparison, misclassification analysis, selection | Passed | `docs/text_report.md` | MLP selected; 11 distinct errors analysed (8 shown); hold-out selection limitation documented |
| C8 | `classify_ticket` reusable, safe on empty input | Passed | `src/text.py` | Example returns late_delivery; empty input returns ("unknown", 0.0) |
| C9-C10 | Report and tests | Passed | `tests/test_part_c.py` | 29 passed |

## Part D: policy retrieval and grounded answers

| Task | Requirement | Status | Supporting file | Verification result |
|---|---|---|---|---|
| D1-D2 | Section and 200-character chunking with policy overlap | Passed | `src/rag.py` | 12 section chunks (P01 to P12), 15 fixed chunks |
| D3 | 384-dim embeddings; manual cosine vs sklearn | Passed | `docs/rag_report.md` | 214 pairs, max difference 1.122e-07 |
| D4 | Local JSON + NumPy store, `retrieve` | Passed | `data/processed/policy_store.json`, `policy_embeddings.npy` | Sorted top-k, empty query and invalid k handled |
| D5 | Keyword baseline | Passed | `src/rag.py` | Deterministic ties, no embeddings |
| D6 | Hit@1 / Hit@3 for three methods on the 12 questions | Passed | `docs/rag_report.md` | Section 10/12 and 11/12; fixed 9/12 and 12/12; keyword 5/12 and 6/12 |
| D7-D8 | Five-section prompt, two examples, deterministic mock LLM | Passed | `src/llm.py`, `prompts/system_prompt.md` | Section and tag tests pass |
| D9-D10 | `answer`, single `MIN_SCORE`, refusal evaluation | Passed | `docs/rag_report.md` | `MIN_SCORE` 0.2; 10/12 correct, 0 wrongly refused, 2 wrong-policy answers (P01, P12, reported); 3/3 exact refusals |
| D11-D14 | RAG vs fine-tuning, report, tests, importable functions | Passed | `tests/test_part_d.py` | 51 passed |

## Part E: care agent with tools and memory

| Task | Requirement | Status | Supporting file | Verification result |
|---|---|---|---|---|
| E2 | Four tools returning dicts with error keys | Passed | `src/tools.py` | Validation, lookup, 29/30/59/60-minute boundaries, risk flag, policy search tests pass |
| E3 | `Memory`: buffer, key facts, vector recall, 150-token window | Passed | `src/memory.py` | Window never exceeds 150; facts and vectors survive truncation |
| E4-E5 | Perceive, reason, act, observe; routing; validation | Passed | `src/agent.py` | Empty and malformed input call no tools; unknown ID calls only `get_order_details` |
| E6 | 12-turn conversation | Passed | `docs/agent_report.md` | Turn 3: 104 min, INR 100, P01; turn 11: Aarav and ORD000266; turn 12: turn 6 recalled (0.555) |
| E7 | Eight scenarios | Passed | `docs/agent_report.md` | 8 of 8 |
| E8-E11 | Single vs multi-agent, report, tests, imports | Passed | `tests/test_part_e.py` | 74 passed |

## Part F: API serving, batch vs real time, model card

| Task | Requirement | Status | Supporting file | Verification result |
|---|---|---|---|---|
| F1 | FastAPI, Uvicorn, Pydantic, HTTPX pinned without upgrades | Passed | `requirements.txt` | fastapi 0.128.8, uvicorn 0.39.0, pydantic 2.13.5, httpx 0.28.1; dry run showed no upgrades |
| F2 | Reuse modules; P12 cited only where supported; prediction vs eligibility | Passed | `src/agent.py` | Flagged orders quote the P12 human-review sentence; unflagged orders state that it does not apply |
| F3 | Exactly four endpoints with Pydantic schemas | Passed | `app.py` | `test_app_has_exactly_four_business_endpoints` |
| F4 | Cached artifacts, error codes, no internals in errors | Passed | `app.py` | 400 invalid JSON, 422 validation, 503 missing artifacts, generic 500 without paths |
| F5 | Local server and `/docs` | Passed | `docs/api_log.md` | Started with `python -m uvicorn app:app --host 127.0.0.1 --port 8000`; `/docs` returned 200 |
| F6 | Real HTTP log with invalid requests and session memory | Passed | `docs/api_log.md` | 23 of 23 as expected; session B did not see session A |
| F7 | `predict_one` and `predict_batch` share one pipeline | Passed | `src/predict.py` | `predict_batch` uses `predict_frame`; returns the in-memory DataFrame |
| F8 | Benchmark and consistency | Passed | `docs/api_log.md`, `data/processed/orders_risk_batch.csv` | 100 calls 4.75 ms each; batch 4,000 in 31.1 ms; max in-memory difference 0.0; CSV 1.1e-16 |
| F9 | README mandatory headings and results summary | Passed | `README.md` | Headings and key numbers checked against reports by a test |
| F10 | Model card | Passed | `README.md` | Required statements included |
| F11 | Monitoring and retraining plan | Passed | `README.md` | 8 signals with baselines, frequency, proposed alerts and actions; marked as proposed |
| F12 | Versioning | Passed | `README.md` | Git scope, DVC option, model lineage and reproduction steps |
| F13 | Responsible AI checklist | Passed | `README.md` | 4 Met, 4 Not Met, each with evidence and limitation |
| F14 | API and integration tests | Passed | `tests/test_part_f.py` | 42 passed |
| F15 | Repository audit | Passed | this file | All required files exist and are tracked; generator and raw data unchanged since their first commit; model binaries only changed by the commits that created them; all commits on `main` (count in the final report); no history rewrites; no secrets, absolute paths, virtual environments or caches tracked |
| F16 | Final checklist | Passed | `docs/final_checklist.md` | This document |
| F17 | Commits on main, not pushed | Pending | git log | Local commits are ready; pushing waits for the owner's approval |

## Documented limitations carried forward

- All data and policies are synthetic; nothing here shows real-world performance.
- The refund-risk model uses post-delivery features and is not valid before delivery.
- Model, threshold, classifier and `MIN_SCORE` selections were evaluated on the data used to choose them.
- Retrieval answers 2 of 12 policy questions from the wrong policy.
- The Tier-2 recall gap (0.108) is above the working tolerance but rests on 18 refund cases.
- Session memory is in process, single worker, without authentication.
- Responsible AI items 1, 6, 7 and 8 are Not Met.
