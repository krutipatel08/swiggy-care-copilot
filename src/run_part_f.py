"""Part F: prediction benchmark and real HTTP request log written to docs/api_log.md.

Start the API first, in another terminal, from the repository root:
    python -m uvicorn app:app --host 127.0.0.1 --port 8000
Then run:
    python -m src.run_part_f [--base-url http://127.0.0.1:8000]
"""

import argparse
import json
import os
import platform
import time

import httpx
import numpy as np
import pandas as pd

import src.predict as predict
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_frame, predict_one

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
BATCH_OUTPUT_PATH = os.path.join("data", "processed", "orders_risk_batch.csv")
REPORT_PATH = os.path.join("docs", "api_log.md")
SERVER_COMMAND = "python -m uvicorn app:app --host 127.0.0.1 --port 8000"
SINGLE_CALLS = 100
COMPARISON_ORDERS = 25
MEMORY_TOLERANCE = 1e-9
CSV_TOLERANCE = 1e-6


def order_records(orders):
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            for row in orders.drop(columns=["refund_requested"]).to_dict(orient="records")]


def clear_prediction_caches():
    for cached in (predict.load_model, predict._segmenter, predict._segment_lookup):
        cached.cache_clear()


def benchmark():
    """Cold load, warm single predictions, in-memory batch, consistency checks and the batch CSV."""
    orders = pd.read_csv(ORDERS_CLEAN_PATH)
    records = order_records(orders)
    clear_prediction_caches()
    start = time.perf_counter()
    load_model("v2"), predict._segmenter(), predict._segment_lookup()
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predict_one(records[0])
    first_call_seconds = time.perf_counter() - start

    start = time.perf_counter()
    single = [predict_one(r) for r in records[:SINGLE_CALLS]]
    single_seconds = time.perf_counter() - start

    start = time.perf_counter()
    frame = predict_frame(orders)
    frame_seconds = time.perf_counter() - start

    step = len(orders) // COMPARISON_ORDERS
    picks = list(range(0, len(orders), step))[:COMPARISON_ORDERS]
    rows = []
    for i in picks:
        individual = predict_one(records[i])
        batch = float(frame.loc[i, "refund_risk_probability"])
        rows.append({"order_id": records[i]["order_id"], "individual_probability": individual,
                     "batch_probability": batch, "absolute_difference": abs(individual - batch),
                     "individual_flag": individual >= RISK_THRESHOLD, "batch_flag": bool(frame.loc[i, "high_risk"])})
    comparison = pd.DataFrame(rows)
    hundred_diff = max(abs(a - b) for a, b in zip(single, frame["refund_risk_probability"][:SINGLE_CALLS]))

    start = time.perf_counter()
    batch_out = predict_batch(ORDERS_CLEAN_PATH, BATCH_OUTPUT_PATH)
    batch_seconds = time.perf_counter() - start
    written = pd.read_csv(BATCH_OUTPUT_PATH)
    csv_diff = float(np.max(np.abs(written["refund_risk_probability"].to_numpy()
                                   - batch_out["refund_risk_probability"].to_numpy())))
    return {
        "rows": len(orders), "load_seconds": load_seconds, "first_call_seconds": first_call_seconds,
        "single_calls": SINGLE_CALLS, "single_seconds": single_seconds, "frame_seconds": frame_seconds,
        "batch_seconds": batch_seconds, "batch_rows": len(written), "comparison": comparison,
        "max_memory_diff": float(comparison["absolute_difference"].max()), "hundred_diff": float(hundred_diff),
        "flags_match": bool((comparison["individual_flag"] == comparison["batch_flag"]).all()),
        "csv_diff": csv_diff, "order_ids_preserved": written["order_id"].tolist() == orders["order_id"].tolist(),
        "flagged_share": float(written["high_risk"].mean()),
        "mean_probability": float(written["refund_risk_probability"].mean()),
    }


def sample_order(order_id):
    orders = pd.read_csv(ORDERS_CLEAN_PATH).set_index("order_id", drop=False)
    return order_records(orders.loc[[order_id]].reset_index(drop=True))[0]


def build_requests():
    known = sample_order("ORD000266")
    unknown = dict(sample_order("ORD000002"), customer_id="C9999")
    missing = {k: v for k, v in known.items() if k != "actual_delivery_min"}

    def risk_ok(body, status):
        return status == 200 and 0 <= body["risk_probability"] <= 1 and body["risk_threshold"] == RISK_THRESHOLD \
            and body["risk_flag"] == (body["risk_probability"] >= RISK_THRESHOLD)

    def rejected(code):
        return lambda body, status: status == code and "error" in body

    def answer_has(*parts, citation=None):
        def check(body, status):
            return status == 200 and all(p in body["answer"] for p in parts) and (
                citation is None or body["answer"].endswith(f"[{citation}]"))
        return check

    return [
        ("GET", "/health", None, "200 with status ok and model_version v2",
         lambda b, s: s == 200 and b == {"status": "ok", "model_version": "v2"}),
        ("POST", "/predict-risk", known, "200; probability in [0, 1]; flag = probability >= 0.2", risk_ok),
        ("POST", "/predict-risk", unknown, "200 for an unknown customer ID (segment assigned by the segmenter)", risk_ok),
        ("POST", "/predict-risk", dict(known, order_value_inr=-50), "422: negative order value", rejected(422)),
        ("POST", "/predict-risk", dict(known, payment_mode="Bitcoin"), "422: unknown payment_mode", rejected(422)),
        ("POST", "/predict-risk", dict(known, items_count="three"), "422: wrong type", rejected(422)),
        ("POST", "/predict-risk", missing, "422: missing actual_delivery_min", rejected(422)),
        ("POST", "/predict-risk", "{not json", "400: invalid JSON", rejected(400)),
        ("POST", "/triage", {"text": "my order has not arrived and it is late"}, "200 late_delivery, confidence in [0, 1]",
         lambda b, s: s == 200 and b["category"] == "late_delivery" and 0 <= b["confidence"] <= 1),
        ("POST", "/triage", {"text": "I want to change my registered mobile number"}, "200 app_or_account",
         lambda b, s: s == 200 and b["category"] == "app_or_account"),
        ("POST", "/triage", {"text": "the and of"}, "200 unknown with confidence 0 (no content words)",
         lambda b, s: s == 200 and b == {"category": "unknown", "confidence": 0.0}),
        ("POST", "/triage", {"text": "   "}, "422: whitespace-only text", rejected(422)),
        ("POST", "/triage", {}, "422: missing text", rejected(422)),
        ("POST", "/ask", {"message": "Hi, I am Aarav from Pune.", "session_id": "session-A"},
         "Session A turn 1: name and city noted [MEMORY]", answer_has("Aarav", "Pune", citation="MEMORY")),
        ("POST", "/ask", {"message": "My order ORD000266 was very late.", "session_id": "session-A"},
         "Session A turn 2: 104 minutes late, INR 100 [P01]", answer_has("104 minutes late", "INR 100", citation="P01")),
        ("POST", "/ask", {"message": "Will I get any compensation for it?", "session_id": "session-A"},
         "Session A turn 3: remembered ORD000266, INR 100 [P01]", answer_has("ORD000266", "INR 100", citation="P01")),
        ("POST", "/ask", {"message": "What is my name and order ID?", "session_id": "session-A"},
         "Session A turn 4: Aarav and ORD000266 [MEMORY]", answer_has("Aarav", "ORD000266", citation="MEMORY")),
        ("POST", "/ask", {"message": "What is my name?", "session_id": "session-B"},
         "Session B: no name known, nothing from session A", lambda b, s: s == 200 and "Aarav" not in b["answer"]
         and "not told me your name" in b["answer"]),
        ("POST", "/ask", {"message": "Where is ORD00026?", "session_id": "session-C"},
         "200 agent rejection of malformed ID, no tools", lambda b, s: s == 200 and "not a valid order ID" in b["answer"]
         and not [t for t in b["trace"] if t["stage"] == "act"]),
        ("POST", "/ask", {"message": "ORD999999 never reached me.", "session_id": "session-C"},
         "200 order not found after one get_order_details call",
         lambda b, s: s == 200 and "could not find order ORD999999" in b["answer"]
         and [t["action"] for t in b["trace"] if t["stage"] == "act"] == ["get_order_details"]),
        ("POST", "/ask", {"message": "What is the capital of Australia?", "session_id": "session-C"},
         "200 exact refusal", lambda b, s: s == 200 and b["answer"] == "No policy found for this question."),
        ("POST", "/ask", {"message": "  ", "session_id": "session-C"}, "422: whitespace-only message", rejected(422)),
        ("POST", "/ask", {"message": "hello", "session_id": "bad id!"}, "422: invalid session_id", rejected(422)),
    ]


def send(client, method, path, payload):
    start = time.perf_counter()
    if method == "GET":
        response = client.get(path)
    elif isinstance(payload, str):
        response = client.post(path, content=payload.encode(), headers={"content-type": "application/json"})
    else:
        response = client.post(path, json=payload)
    elapsed = 1000 * (time.perf_counter() - start)
    return response.status_code, response.json(), elapsed


def run_requests(base_url):
    with httpx.Client(base_url=base_url, timeout=120) as client:
        docs = client.get("/docs")
        openapi = client.get("/openapi.json").json()
        log = []
        for method, path, payload, expected, check in build_requests():
            status, body, elapsed = send(client, method, path, payload)
            log.append({"method": method, "path": path, "request": payload, "status": status, "response": body,
                        "ms": elapsed, "expected": expected, "passed": bool(check(body, status))})
    first_ask = next(e for e in log if e["path"] == "/ask")
    if first_ask["response"].get("turn") != 1:
        raise SystemExit("Session A already existed on the server. Restart the server and run again.")
    return {"log": log, "docs_status": docs.status_code, "docs_is_html": "swagger" in docs.text.lower(),
            "paths": sorted(openapi["paths"])}


def fmt(value):
    return json.dumps(value, indent=2, ensure_ascii=False) if not isinstance(value, str) else value


def build_log(http, bench, base_url):
    log = http["log"]
    summary = ["| # | Method | Endpoint | Expected | HTTP status | Time (ms) | Outcome |", "|---|---|---|---|---|---|---|"]
    for i, e in enumerate(log, start=1):
        summary.append(f"| {i} | {e['method']} | `{e['path']}` | {e['expected']} | {e['status']} | {e['ms']:.1f} | "
                       f"{'as expected' if e['passed'] else 'NOT as expected'} |")
    blocks = []
    for i, e in enumerate(log, start=1):
        request = "(no body)" if e["request"] is None else fmt(e["request"])
        blocks.append(f"### {i}. {e['method']} {e['path']}\n\nExpected: {e['expected']}. Actual: HTTP {e['status']} in "
                      f"{e['ms']:.1f} ms, {'as expected' if e['passed'] else 'NOT as expected'}.\n\nRequest:\n\n"
                      f"```json\n{request}\n```\n\nResponse:\n\n```json\n{fmt(e['response'])}\n```")
    passed = sum(e["passed"] for e in log)
    c = bench["comparison"].copy()
    c["absolute_difference"] = c["absolute_difference"].map(lambda v: f"{v:.3e}")
    for col in ("individual_probability", "batch_probability"):
        c[col] = c[col].map(lambda v: f"{v:.10f}")
    comparison = "| " + " | ".join(c.columns) + " |\n|" + "---|" * len(c.columns) + "\n" + "\n".join(
        "| " + " | ".join(str(v) for v in row) + " |" for row in c.itertuples(index=False))
    session_a = [e for e in log if e["path"] == "/ask" and e["request"]["session_id"] == "session-A"]
    session_b = next(e for e in log if e["path"] == "/ask" and e["request"]["session_id"] == "session-B")
    return "\n\n".join([
        "# API Request Log and Prediction Benchmark",
        f"Generated by `python -m src.run_part_f` against a running local server ({base_url}). Every request below was "
        "sent over HTTP with `httpx`, and the responses and timings are recorded exactly as returned.",
        "## Server",
        f"Started from the repository root with:\n\n```\n{SERVER_COMMAND}\n```\n\nOne Uvicorn worker on Python "
        f"{platform.python_version()} ({platform.system()} {platform.machine()}). Session memory lives in that process: "
        "sessions reset when it restarts and would not be shared between several workers. A production deployment "
        "would need authenticated session ownership and persistent session storage.",
        f"`GET /docs` returned HTTP {http['docs_status']} with the Swagger UI page ({http['docs_is_html']}). The OpenAPI "
        f"schema lists these business paths: {', '.join(f'`{p}`' for p in http['paths'])}.",
        "## Summary",
        "\n".join(summary),
        f"{passed} of {len(log)} requests behaved as expected.",
        "## Session memory",
        "Session A: " + " -> ".join(f"\"{e['request']['message']}\" (turn {e['response']['turn']})" for e in session_a)
        + f". Final answer: \"{session_a[-1]['response']['answer']}\". Session B asked \"What is my name?\" and received "
        f"\"{session_b['response']['answer']}\", so it did not see session A's facts.",
        "## Requests and responses",
        *blocks,
        "## Single versus batch prediction",
        f"Data: `{ORDERS_CLEAN_PATH}` ({bench['rows']} cleaned orders). Both paths call `prepare_features` and the same "
        "cached `model_v2.pkl` pipeline; `predict_batch` writes its result through `predict_frame`.",
        "| Measurement | Value |\n|---|---|\n"
        f"| Model and segment artifacts load (cold, once per process) | {1000 * bench['load_seconds']:.1f} ms |\n"
        f"| First `predict_one` call after loading | {1000 * bench['first_call_seconds']:.1f} ms |\n"
        f"| Warm `predict_one` calls | {bench['single_calls']} |\n"
        f"| Total warm time for {bench['single_calls']} calls | {1000 * bench['single_seconds']:.1f} ms |\n"
        f"| Average per `predict_one` call | {1000 * bench['single_seconds'] / bench['single_calls']:.2f} ms |\n"
        f"| In-memory `predict_frame` for {bench['rows']} orders | {1000 * bench['frame_seconds']:.1f} ms |\n"
        f"| `predict_batch` for {bench['rows']} orders (read CSV, predict, write CSV) | {1000 * bench['batch_seconds']:.1f} ms |\n"
        f"| Average per order in `predict_batch` | {1000 * bench['batch_seconds'] / bench['rows']:.4f} ms |\n"
        f"| Output rows in `{BATCH_OUTPUT_PATH}` | {bench['batch_rows']} |\n"
        f"| Order IDs preserved in input order | {bench['order_ids_preserved']} |",
        f"Batch scoring is about {bench['single_seconds'] / bench['single_calls'] / (bench['batch_seconds'] / bench['rows']):.0f}"
        " times faster per order than warm single calls, because one call shares the pandas feature work and the "
        "model call across all rows. Timings come from one run on this machine and vary between runs.",
        f"### Consistency ({len(bench['comparison'])} orders, compared in memory before the CSV was written)",
        comparison,
        f"Maximum in-memory difference: {bench['max_memory_diff']:.3e} (required at most {MEMORY_TOLERANCE:g}). "
        f"Across the {bench['single_calls']} benchmarked orders the maximum difference is {bench['hundred_diff']:.3e}. "
        f"Risk flags match: {bench['flags_match']}. Written CSV versus in-memory maximum difference: "
        f"{bench['csv_diff']:.3e} (required at most {CSV_TOLERANCE:g}). Values were not rounded. "
        f"{100 * bench['flagged_share']:.2f}% of orders are flagged at RISK_THRESHOLD = {RISK_THRESHOLD}; mean "
        f"probability {bench['mean_probability']:.4f}.",
        "### When to use each",
        "- **Real time (`/predict-risk`, `/triage`, `/ask`)**: a new customer care request, evaluating one order while "
        "the customer is waiting, and immediate ticket triage. Latency per request matters and the model stays loaded "
        "in the server.\n"
        "- **Batch (`predict_batch`)**: periodic scoring of large order sets, a daily risk-prioritised review list for "
        "the care team, and operational monitoring of the probability distribution and flag rate over time.",
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    bench = benchmark()
    if bench["max_memory_diff"] > MEMORY_TOLERANCE or bench["csv_diff"] > CSV_TOLERANCE:
        raise SystemExit("Single and batch predictions differ beyond tolerance")
    http = run_requests(args.base_url)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(build_log(http, bench, args.base_url))
    return http, bench


if __name__ == "__main__":
    main()
