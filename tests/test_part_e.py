import os
import subprocess
import sys

import pytest

import src.agent as agent
from src.agent import run_agent
from src.llm import MIN_SCORE, REFUSAL
from src.memory import MAX_CONTEXT_TOKENS, Memory, count_tokens, extract_facts
from src.predict import RISK_THRESHOLD
from src.run_part_e import CONVERSATION, SCENARIOS, evaluate_scenario, run_conversation
from src.tools import (COMPENSATION_TIERS, check_delay_compensation, compensation_for_delay, get_order_details,
                       policy_compensation_tiers, predict_refund_risk, search_policy)

TOOLS = [get_order_details, check_delay_compensation, predict_refund_risk, search_policy]
PROTECTED_FILES = ["data/raw/orders.csv", "data/raw/tickets.csv", "data/raw/policies.md", "models/model_v1.pkl",
                   "models/model_v2.pkl", "models/segmenter.pkl", "models/ticket_tfidf_v1.pkl",
                   "models/ticket_mlp_v1.pt", "data/processed/policy_store.json",
                   "data/processed/policy_embeddings.npy"]


@pytest.fixture(scope="module")
def conversation():
    return run_conversation()


def tool_spy(monkeypatch):
    calls = []
    for name, function in list(agent.TOOLS.items()):
        def wrapper(argument, _name=name, _function=function):
            calls.append(_name)
            return _function(argument)
        monkeypatch.setitem(agent.TOOLS, name, wrapper)
    return calls


def test_tools_have_docstrings_and_return_dicts():
    for tool in TOOLS:
        assert tool.__doc__ and tool.__doc__.strip()
        assert isinstance(tool("ORD000266" if tool is not search_policy else "refund timeline"), dict)


@pytest.mark.parametrize("bad", ["", "ORD00026", "ord000266", "ORD0002660", "ORD-000266", None, 266, ["ORD000266"]])
def test_order_id_validation(bad):
    for tool in TOOLS[:3]:
        result = tool(bad)
        assert result["error"] == "invalid_order_id"


def test_order_lookup_matches_clean_data():
    import pandas as pd
    row = pd.read_csv("data/processed/orders_clean.csv").set_index("order_id").loc["ORD000266"]
    details = get_order_details("ORD000266")
    assert set(details) == {"order_id", "city", "payment_mode", "promised_eta_min", "actual_delivery_min",
                            "delay_min", "order_value_inr", "membership_level"}
    assert details["city"] == row["city"] == "Bengaluru"
    assert details["delay_min"] == row["actual_delivery_min"] - row["promised_eta_min"] == 104
    assert get_order_details("ORD999999")["error"] == "order_not_found"


@pytest.mark.parametrize("delay,amount", [(-5, 0), (0, 0), (29, 0), (30, 50), (59, 50), (60, 100), (104, 100)])
def test_compensation_boundaries(delay, amount):
    assert compensation_for_delay(delay) == amount


def test_compensation_tiers_match_policy_document():
    assert policy_compensation_tiers() == COMPENSATION_TIERS == ((60, 100), (30, 50))


@pytest.mark.parametrize("order_id,delay,amount", [("ORD000266", 104, 100), ("ORD000047", 58, 50),
                                                   ("ORD000009", 30, 50), ("ORD000001", 29, 0),
                                                   ("ORD000002", 8, 0)])
def test_check_delay_compensation(order_id, delay, amount):
    result = check_delay_compensation(order_id)
    assert (result["delay_min"], result["compensation_inr"], result["policy_id"]) == (delay, amount, "P01")


def test_refund_risk_probability_and_flag():
    from src.predict import predict_one
    import pandas as pd
    for order_id in ("ORD000266", "ORD000002", "ORD000047"):
        result = predict_refund_risk(order_id)
        assert 0.0 <= result["risk_probability"] <= 1.0
        assert result["risk_threshold"] == RISK_THRESHOLD
        assert result["risk_flag"] is (result["risk_probability"] >= RISK_THRESHOLD)
        row = pd.read_csv("data/processed/orders_clean.csv").set_index("order_id", drop=False).loc[order_id]
        assert result["risk_probability"] == pytest.approx(predict_one(row.drop("refund_requested").to_dict()))
    assert predict_refund_risk("ORD999999")["error"] == "order_not_found"


def test_search_policy_results():
    result = search_policy("How long does a card refund take?")
    assert len(result["results"]) == 3 and result["results"][0]["policy_id"] == "P02"
    scores = [r["score"] for r in result["results"]]
    assert scores == sorted(scores, reverse=True) and result["min_score"] == MIN_SCORE
    assert result["sufficient"] is True and "card refunds take 5 to 7 business days" in result["results"][0]["text"]
    assert search_policy("What is the capital of Australia?")["sufficient"] is False
    assert search_policy("  ")["error"] == "empty_query"


def test_agent_four_stages_and_trace_keys():
    result = run_agent("Order ORD000047 arrived late.", Memory())
    stages = [t["stage"] for t in result["trace"]]
    assert stages == ["perceive", "reason", "act", "act", "observe"]
    for entry in result["trace"]:
        assert {"thought", "action", "action_input", "observation"} <= set(entry)
        assert isinstance(entry["thought"], str) and entry["thought"]
    assert [t["action"] for t in result["trace"] if t["stage"] == "act"] == ["get_order_details",
                                                                            "check_delay_compensation"]


def test_routing_is_deterministic():
    first = [run_agent(m, Memory()) for m in ("ORD000266 was delivered so late, what do I get?",
                                               "How long does a card refund take?")]
    second = [run_agent(m, Memory()) for m in ("ORD000266 was delivered so late, what do I get?",
                                                "How long does a card refund take?")]
    for a, b in zip(first, second):
        assert (a["answer"], a["route"], a["tools_called"]) == (b["answer"], b["route"], b["tools_called"])


@pytest.mark.parametrize("message", ["", "   \n\t"])
def test_empty_input_calls_no_tools(message, monkeypatch):
    calls = tool_spy(monkeypatch)
    result = run_agent(message, Memory())
    assert result["route"] == "empty" and calls == [] and result["answer"] == agent.EMPTY_RESPONSE


@pytest.mark.parametrize("message", ["Where is ORD00026?", "ord000266 is late", "ORD1234567 was late",
                                     "Check ORD-000266 please"])
def test_malformed_id_calls_no_tools(message, monkeypatch):
    calls = tool_spy(monkeypatch)
    result = run_agent(message, Memory())
    assert result["route"] == "malformed_order_id" and calls == []
    assert "not a valid order ID" in result["answer"]


def test_word_order_is_not_a_malformed_id():
    assert agent.perceive("my order was late", Memory())["malformed_ids"] == []


def test_nonexistent_id_stops_after_lookup(monkeypatch):
    calls = tool_spy(monkeypatch)
    session = Memory()
    result = run_agent("ORD999999 never reached me, what compensation do I get?", session)
    assert calls == ["get_order_details"]
    assert result["answer"].startswith("Sorry") and "ORD999999" in result["answer"]
    assert session.fact("last_order_id") is None


def test_valid_order_and_risk_routes():
    risk = run_agent("What is the refund risk for ORD000266?", Memory())
    assert risk["tools_called"] == ["get_order_details", "predict_refund_risk"]
    assert "not policy eligibility or an approved refund" in risk["answer"] and risk["citation"] == "P12"
    assert "reviewed by a human" in risk["answer"]
    low = run_agent("What is the refund risk for ORD000001?", Memory())
    assert predict_refund_risk("ORD000001")["risk_flag"] is False
    assert "does not apply" in low["answer"] and "reviewed by a human before" not in low["answer"]
    details = run_agent("ORD000266", Memory())
    assert details["tools_called"] == ["get_order_details"]


def test_missing_order_for_compensation_request(monkeypatch):
    calls = tool_spy(monkeypatch)
    result = run_agent("Will I get any compensation for it?", Memory())
    assert result["route"] == "missing_order_id" and calls == []


def test_unsupported_policy_question():
    result = run_agent("How do I invest in mutual funds?", Memory())
    assert result["tools_called"] == ["search_policy"] and result["answer"] == REFUSAL


def test_policy_answers_cite_policy():
    for message, policy in (("Can I use two promo codes next time?", "P08"),
                            ("Is Cash on Delivery allowed for a 2500 rupee order?", "P06")):
        result = run_agent(message, Memory())
        assert result["citation"] == policy and len(result["answer"].split()) <= 80


def test_memory_buffer_and_facts():
    session = Memory()
    run_agent("Hi, I am Riya Sharma from Delhi.", session)
    run_agent("My order ORD000047 arrived late.", session)
    assert [(m["turn"], m["role"]) for m in session.buffer] == [(1, "user"), (1, "AI"), (2, "user"), (2, "AI")]
    assert session.buffer[0]["text"] == "Hi, I am Riya Sharma from Delhi."
    assert session.facts == {"customer_name": "Riya Sharma", "customer_city": "Delhi", "last_order_id": "ORD000047"}


@pytest.mark.parametrize("text,expected", [
    ("My name is Kabir", {"customer_name": "Kabir"}),
    ("I'm from Chennai and hungry", {"customer_city": "Chennai"}),
    ("I am Meera from Jaipur", {"customer_name": "Meera", "customer_city": "Jaipur"}),
    ("I am waiting for ORD000002", {"last_order_id": "ORD000002"}),
    ("I am very upset", {}),
    ("refund from my bank", {}),
])
def test_extract_facts_is_generic(text, expected):
    assert extract_facts(text) == expected


def test_key_fact_question_variants():
    session = Memory()
    run_agent("Hi, I am Aarav from Pune.", session)
    run_agent("My order ORD000266 was very late.", session)
    for message in ("What is my name and order ID?", "Remind me which order I complained about",
                    "What was my order number?"):
        result = run_agent(message, session)
        assert result["route"] == "key_fact" and "ORD000266" in result["answer"]
    explicit = run_agent("My order ID is ORD000047 and it was late", Memory())
    assert explicit["route"] == "order_compensation"


def test_missing_fact_handling():
    session = Memory()
    assert session.fact("customer_name") is None
    result = run_agent("What is my name and which city am I from?", session)
    assert result["route"] == "key_fact" and "not told me your name" in result["answer"]
    assert result["citation"] == "MEMORY"


def test_vector_memory_and_recall():
    session = Memory()
    for text in ("How do I change my registered mobile number?", "Can I use two promo codes?",
                 "The app freezes on the cart page."):
        session.add_user(text)
        session.add_ai("ok")
    assert all(v["embedding"].shape == (384,) for v in session.vectors)
    recalled = session.recall("update my phone number", k=2)
    assert len(recalled) == 2 and recalled[0]["turn"] == 1
    assert recalled[0]["similarity"] >= recalled[1]["similarity"]
    assert len(session.recall("anything", k=1)) == 1
    session.add_user("update my phone number")
    assert all(r["text"] != "update my phone number" for r in session.recall("update my phone number", k=5))
    assert session.recall("", k=2) == []


def test_context_window_limits_and_persistence():
    session = Memory()
    session.add_user("Hi, I am Aarav from Pune and my order is ORD000266")
    session.add_ai("noted")
    for i in range(12):
        session.add_user(f"question number {i} " + "word " * 20)
        session.add_ai("answer " * 15)
    history = session.history_for_prompt()
    assert sum(count_tokens(h["content"]) for h in history) <= MAX_CONTEXT_TOKENS == 150
    assert session.prompt_tokens() <= 150
    assert 1 in session.excluded_turns() and history[0]["turn"] > 1
    assert [h["turn"] for h in history] == sorted(h["turn"] for h in history)
    assert session.facts["customer_name"] == "Aarav" and session.facts["last_order_id"] == "ORD000266"
    assert session.vectors[0]["turn"] == 1 and len(session.vectors) == 13
    assert session.recall("where am I from and what is my order", k=1)[0]["turn"] == 1


def test_sessions_are_isolated():
    first, second = Memory(), Memory()
    run_agent("Hi, I am Aarav from Pune.", first)
    run_agent("My order ORD000266 was very late.", first)
    result = run_agent("Will I get any compensation for it?", second)
    assert second.facts == {} and result["route"] == "missing_order_id"
    assert first.fact("customer_name") == "Aarav" and second.fact("customer_name") is None


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["message"] for s in SCENARIOS])
def test_required_scenarios(scenario):
    assert evaluate_scenario(scenario)["passed"]


def test_twelve_turn_conversation(conversation):
    turns, session = conversation
    assert len(turns) == 12 and session.turn == 12
    assert all(t["buffer_tokens"] <= 150 for t in turns)
    assert [t["message"] for t in turns] == CONVERSATION
    t3 = turns[2]["result"]
    assert t3["tools_called"] == ["get_order_details", "check_delay_compensation"]
    assert "104 minutes late" in t3["answer"] and "INR 100" in t3["answer"] and t3["citation"] == "P01"
    t11 = turns[10]["result"]
    assert "Aarav" in t11["answer"] and "ORD000266" in t11["answer"] and t11["citation"] == "MEMORY"
    assert {1, 2} <= set(turns[9]["excluded_turns"])
    t12 = turns[11]["result"]
    assert t12["recalled"][0]["turn"] == 6 and t12["recalled"][0]["text"] == CONVERSATION[5]
    assert "turn 6" in t12["answer"] and f"{t12['recalled'][0]['similarity']:.2f}" in t12["answer"]
    assert session.fact("customer_city") == "Pune"
    assert get_order_details(session.fact("last_order_id"))["city"] == "Bengaluru"


def test_answers_never_claim_issued_refunds(conversation):
    turns, _ = conversation
    for t in turns:
        assert "refund has been issued" not in t["result"]["answer"].lower()
        assert "refunded" not in t["result"]["answer"].lower()


def test_agent_report_matches_execution(conversation):
    turns, _ = conversation
    with open(os.path.join("docs", "agent_report.md"), encoding="utf-8") as f:
        report = f.read()
    for t in turns:
        assert t["result"]["answer"].replace("|", "\\|") in report
    assert "Passed: 8 of 8." in report


def test_xgboost_and_pytorch_in_one_process():
    code = ("from src.tools import predict_refund_risk\n"
            "r = predict_refund_risk('ORD000266')\n"
            "from src.agent import run_agent\n"
            "from src.memory import Memory\n"
            "a = run_agent('How long does a card refund take?', Memory())\n"
            "print(round(r['risk_probability'], 4), a['citation'])\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180,
                          env={**os.environ, "PYTHONPATH": "."})
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().endswith("P02")


def test_models_are_cached_between_requests():
    from src.predict import load_model
    from src.rag import default_store
    from src.tools import orders_table
    run_agent("What is the refund risk for ORD000266?", Memory())
    run_agent("What is the refund risk for ORD000047?", Memory())
    assert load_model.cache_info().currsize >= 1 and orders_table.cache_info().misses == 1
    assert default_store.cache_info().misses == 1


def same_segmenter(current_bytes, committed_bytes):
    """Retraining reproduces K-Means centroids only up to floating-point rounding, so compare content."""
    import io
    import joblib
    import numpy as np
    current, committed = joblib.load(io.BytesIO(current_bytes)), joblib.load(io.BytesIO(committed_bytes))
    return (current["segment_names"] == committed["segment_names"] and current["k"] == committed["k"]
            and np.array_equal(current["kmeans"].labels_, committed["kmeans"].labels_)
            and np.allclose(current["kmeans"].cluster_centers_, committed["kmeans"].cluster_centers_, rtol=0, atol=1e-12)
            and np.array_equal(current["scaler"].mean_, committed["scaler"].mean_)
            and np.array_equal(current["scaler"].scale_, committed["scaler"].scale_))


@pytest.mark.parametrize("path", PROTECTED_FILES)
def test_protected_files_unchanged_versus_git(path):
    try:
        committed = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history not available")
    with open(path, "rb") as f:
        current = f.read()
    if path == "models/segmenter.pkl" and current != committed:
        assert same_segmenter(current, committed)
    else:
        assert current == committed
