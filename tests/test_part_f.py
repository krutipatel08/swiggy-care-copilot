import os
import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as app_module
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_frame, predict_one
from src.run_part_f import order_records

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")


@pytest.fixture(scope="module")
def client():
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(scope="module")
def orders():
    return pd.read_csv(ORDERS_CLEAN_PATH)


@pytest.fixture(scope="module")
def order(orders):
    return order_records(orders[orders["order_id"] == "ORD000266"])[0]


def test_app_has_exactly_four_business_endpoints():
    routes = {(m, r.path) for r in app_module.app.routes if hasattr(r, "methods") and r.path in
              {"/health", "/predict-risk", "/triage", "/ask"} for m in r.methods}
    assert routes == {("GET", "/health"), ("POST", "/predict-risk"), ("POST", "/triage"), ("POST", "/ask")}
    business = [r.path for r in app_module.app.routes if hasattr(r, "methods") and not r.path.startswith(
        ("/docs", "/openapi", "/redoc"))]
    assert sorted(business) == ["/ask", "/health", "/predict-risk", "/triage"]


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200 and response.json() == {"status": "ok", "model_version": "v2"}


def test_health_reports_missing_artifacts(client, monkeypatch):
    def broken():
        raise FileNotFoundError("/secret/path/model_v2.pkl")
    monkeypatch.setitem(app_module.ARTIFACT_LOADERS, "refund_model", broken)
    response = client.get("/health")
    assert response.status_code == 503 and response.json()["status"] == "unavailable"
    assert "/secret/path" not in response.text


def test_predict_risk_valid(client, order):
    response = client.post("/predict-risk", json=order)
    body = response.json()
    assert response.status_code == 200 and set(body) == {"risk_probability", "risk_threshold", "risk_flag",
                                                         "model_version"}
    assert 0 <= body["risk_probability"] <= 1 and body["risk_threshold"] == RISK_THRESHOLD == 0.2
    assert body["risk_flag"] is (body["risk_probability"] >= RISK_THRESHOLD)
    assert body["risk_probability"] == pytest.approx(predict_one(order), abs=1e-12)


def test_predict_risk_without_order_id_and_unknown_customer(client, order):
    payload = {k: v for k, v in order.items() if k != "order_id"}
    payload["customer_id"] = "C9999"
    response = client.post("/predict-risk", json=payload)
    assert response.status_code == 200
    assert response.json()["risk_probability"] == pytest.approx(predict_one(payload), abs=1e-12)


@pytest.mark.parametrize("change", [
    {"order_value_inr": -50}, {"order_value_inr": "abc"}, {"items_count": 2.5}, {"items_count": "three"},
    {"order_hour": 24}, {"payment_mode": "Bitcoin"}, {"city_tier": "Tier-3"}, {"restaurant_rating": 7},
    {"order_date": "08-05-2026"}, {"is_high_value_order": "maybe"}, {"refund_requested": 1}, {"order_id": "ORD26"},
])
def test_predict_risk_rejects_invalid_values(client, order, change):
    response = client.post("/predict-risk", json={**order, **change})
    assert response.status_code == 422 and response.json()["error"] == "validation_error"


def test_predict_risk_rejects_missing_field_and_bad_json(client, order):
    missing = {k: v for k, v in order.items() if k != "actual_delivery_min"}
    response = client.post("/predict-risk", json=missing)
    assert response.status_code == 422
    assert response.json()["detail"][0]["field"] == "actual_delivery_min"
    bad = client.post("/predict-risk", content=b"{oops", headers={"content-type": "application/json"})
    assert bad.status_code == 400 and bad.json()["error"] == "invalid_json"


def test_predict_risk_missing_model_returns_503(client, order, monkeypatch):
    def broken(record):
        raise FileNotFoundError("/Users/someone/models/model_v2.pkl")
    monkeypatch.setattr(app_module, "predict_one", broken)
    response = client.post("/predict-risk", json=order)
    assert response.status_code == 503 and "/Users" not in response.text


def test_unexpected_errors_hide_internals(client, order, monkeypatch):
    def broken(record):
        raise RuntimeError("Traceback in /Users/someone/project/src/predict.py")
    monkeypatch.setattr(app_module, "predict_one", broken)
    response = client.post("/predict-risk", json=order)
    assert response.status_code == 500 and response.json() == {"error": "internal_error",
                                                               "detail": "The request could not be processed."}


def test_triage_valid(client):
    response = client.post("/triage", json={"text": "my order has not arrived and it is late"})
    body = response.json()
    assert response.status_code == 200 and body["category"] == "late_delivery" and 0 <= body["confidence"] <= 1
    unknown = client.post("/triage", json={"text": "the and of"}).json()
    assert unknown == {"category": "unknown", "confidence": 0.0}


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   \n"}, {}, {"text": 5}, {"message": "late"}])
def test_triage_invalid(client, payload):
    assert client.post("/triage", json=payload).status_code == 422


def test_ask_valid_and_schema(client):
    response = client.post("/ask", json={"message": "How long does a card refund take?", "session_id": "t-schema"})
    body = response.json()
    assert response.status_code == 200 and set(body) == {"answer", "trace", "session_id", "turn"}
    assert body["answer"].endswith("[P02]") and body["turn"] == 1
    assert [t["stage"] for t in body["trace"]] == ["perceive", "reason", "act", "observe"]
    assert all({"thought", "action", "action_input", "observation"} <= set(t) for t in body["trace"])


@pytest.mark.parametrize("payload", [{"message": "", "session_id": "s"}, {"message": "  ", "session_id": "s"},
                                     {"message": "hi"}, {"session_id": "s"}, {"message": "hi", "session_id": ""},
                                     {"message": "hi", "session_id": "has space"}, {"message": 3, "session_id": "s"}])
def test_ask_invalid(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_session_persistence_and_isolation(client):
    def ask(message, session_id):
        return client.post("/ask", json={"message": message, "session_id": session_id}).json()

    ask("Hi, I am Aarav from Pune.", "t-session-a")
    ask("My order ORD000266 was very late.", "t-session-a")
    third = ask("Will I get any compensation for it?", "t-session-a")
    assert "ORD000266" in third["answer"] and "INR 100" in third["answer"] and third["turn"] == 3
    fourth = ask("What is my name and order ID?", "t-session-a")
    assert "Aarav" in fourth["answer"] and "ORD000266" in fourth["answer"]
    other = ask("What is my name?", "t-session-b")
    assert "Aarav" not in other["answer"] and other["turn"] == 1
    assert "t-session-a" in app_module.app.state.sessions and "t-session-b" in app_module.app.state.sessions


def test_ask_order_id_handling_and_unsupported(client):
    def ask(message):
        return client.post("/ask", json={"message": message, "session_id": "t-orders"}).json()

    malformed = ask("Where is ORD00026?")
    assert "not a valid order ID" in malformed["answer"]
    assert not [t for t in malformed["trace"] if t["stage"] == "act"]
    missing = ask("ORD999999 never reached me.")
    assert [t["action"] for t in missing["trace"] if t["stage"] == "act"] == ["get_order_details"]
    assert ask("What is the capital of Australia?")["answer"] == "No policy found for this question."


def test_models_are_cached(client, order):
    before = load_model.cache_info().misses
    for _ in range(3):
        client.post("/predict-risk", json=order)
        client.post("/triage", json={"text": "refund not received"})
    assert load_model.cache_info().misses == before
    from src.text import _load_classifier, get_embedder
    assert get_embedder.cache_info().misses <= 1 and _load_classifier.cache_info().currsize >= 1


def test_batch_prediction_output(tmp_path, orders):
    output = tmp_path / "batch.csv"
    result = predict_batch(ORDERS_CLEAN_PATH, str(output))
    written = pd.read_csv(output)
    assert len(result) == len(written) == 4000
    assert written["order_id"].tolist() == orders["order_id"].tolist()
    assert set(written.columns) == {"order_id", "customer_id", "refund_risk_probability", "high_risk"}
    assert written["refund_risk_probability"].between(0, 1).all()
    assert (written["high_risk"] == (written["refund_risk_probability"] >= RISK_THRESHOLD)).all()
    assert (written["refund_risk_probability"] - result["refund_risk_probability"]).abs().max() <= 1e-6


def test_single_and_batch_predictions_match(orders):
    frame = predict_frame(orders)
    records = order_records(orders)
    picks = list(range(0, 4000, 160))
    assert len(picks) >= 20
    for i in picks:
        single = predict_one(records[i])
        assert abs(single - frame.loc[i, "refund_risk_probability"]) <= 1e-9
        assert (single >= RISK_THRESHOLD) == bool(frame.loc[i, "high_risk"])


def test_api_log_and_batch_file_exist():
    with open(os.path.join("docs", "api_log.md"), encoding="utf-8") as f:
        log = f.read()
    assert "python -m uvicorn app:app --host 127.0.0.1 --port 8000" in log
    assert "23 of 23 requests behaved as expected." in log and "NOT as expected" not in log
    assert len(pd.read_csv(os.path.join("data", "processed", "orders_risk_batch.csv"))) == 4000


def test_xgboost_and_pytorch_in_one_app_process():
    code = ("from fastapi.testclient import TestClient\n"
            "from app import app\n"
            "import pandas as pd\n"
            "from src.run_part_f import order_records\n"
            "o = order_records(pd.read_csv('data/processed/orders_clean.csv').head(1))[0]\n"
            "with TestClient(app) as c:\n"
            "    r = c.post('/predict-risk', json=o).json()\n"
            "    t = c.post('/triage', json={'text': 'refund not received'}).json()\n"
            "    a = c.post('/ask', json={'message': 'Can I use two coupons together?', 'session_id': 'x'}).json()\n"
            "print(0 <= r['risk_probability'] <= 1, t['category'], a['answer'][-5:])\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240,
                          env={**os.environ, "PYTHONPATH": "."})
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().startswith("True") and done.stdout.strip().endswith("[P08]")
