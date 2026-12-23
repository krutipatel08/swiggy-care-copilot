"""Builds docs/agent_report.md from the executed conversation and scenarios."""

import pandas as pd

from src.agent import EMPTY_RESPONSE
from src.llm import MIN_SCORE
from src.memory import MAX_CONTEXT_TOKENS
from src.predict import RISK_THRESHOLD
from src.reports import to_markdown_table
from src.text import SELECTED_CLASSIFIER
from src.tools import COMPENSATION_TIERS, policy_compensation_tiers


def escape(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def summarize_observation(tool, observation):
    if not isinstance(observation, dict):
        if isinstance(observation, list):
            return "; ".join(f"turn {r['turn']} ({r['similarity']:.3f})" for r in observation)
        return str(observation)
    if "error" in observation:
        return f"error={observation['error']}"
    if tool == "search_policy":
        top = ", ".join("{} ({:.3f})".format(r["policy_id"], r["score"]) for r in observation["results"])
        return f"top {top}; sufficient={observation['sufficient']}"
    if tool == "get_order_details":
        return (f"{observation['city']}, {observation['payment_mode']}, promised {observation['promised_eta_min']} "
                f"min, actual {observation['actual_delivery_min']} min, delay {observation['delay_min']} min, "
                f"{observation['order_value_inr']} INR, {observation['membership_level']}")
    if tool == "check_delay_compensation":
        return (f"delay {observation['delay_min']} min, compensation INR {observation['compensation_inr']}, "
                f"{observation['policy_id']}")
    if tool == "predict_refund_risk":
        return (f"probability {observation['risk_probability']:.3f}, threshold {observation['risk_threshold']}, "
                f"flag {observation['risk_flag']}")
    return str(observation)


def architecture_section():
    return [
        "## 1. Agent architecture",
        "One deterministic agent (`src/agent.py`) with four plain-Python tools (`src/tools.py`) and one `Memory` "
        "object per session (`src/memory.py`). It reuses existing parts without retraining: the Part C ticket "
        f"classifier (`classify_ticket`, selected classifier `{SELECTED_CLASSIFIER}`), the Part B champion model through "
        f"`predict_one` and `RISK_THRESHOLD` ({RISK_THRESHOLD}), the Part D store through `retrieve` and `MIN_SCORE` "
        f"({MIN_SCORE}), and `build_prompt` and `mock_llm` for every grounded answer. Models, the order table and the "
        "policy store are cached per process, so a web server can call `run_agent` per request without reloading them. "
        "No agent framework or external LLM is used.",
        "```\nmessage -> perceive -> reason (route) -> act (tools / memory) -> observe (build_prompt + mock_llm) "
        "-> answer\n                                                                        -> Memory.add_user / add_ai\n```",
    ]


def workflow_section():
    return [
        "## 2. Four-stage workflow",
        "1. **Perceive** (`perceive`): reads the raw message; finds valid order IDs (`ORD` plus six digits) and "
        "malformed candidates (`ORD` followed by a digit that do not match exactly); runs `classify_ticket`; detects "
        "compensation, delay, status, risk, earlier-conversation and key-fact intents with fixed regular expressions; "
        "extracts any self-introduction facts; notes the remembered order ID.\n"
        "2. **Reason** (`reason`): applies the routing table below in priority order and returns the route, the "
        "order ID to use and a short thought.\n"
        "3. **Act** (`act`): runs the planned tools in order and stops after the first order-tool error, so a "
        "not-found lookup is never followed by another tool. Memory recall runs here for earlier-conversation questions.\n"
        "4. **Observe** (`observe`): converts tool results or memory into tagged context items with the most relevant "
        "first, calls `build_prompt(message, chunks, history)` and `mock_llm`, and returns the cited answer. "
        "Validation and error routes answer with fixed polite text and no LLM call.",
        "`run_agent(message, session)` returns `answer` and `trace`, where each trace entry has `stage`, `thought`, "
        "`action`, `action_input` and `observation`, plus `route`, `tools_called`, ticket category and confidence, "
        "`citation` and `recalled`. After answering, the user message and the response are added to memory; a "
        "not-found order ID is not stored as the remembered order.",
    ]


def tools_section():
    tiers = policy_compensation_tiers()
    return [
        "## 3. Tools and return structures",
        "| Tool | Input | Returns | Errors |\n|---|---|---|---|\n"
        "| `get_order_details` | order_id | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, "
        "delay_min (= actual - promised), order_value_inr, membership_level from `orders_clean.csv` | "
        "`invalid_order_id`, `order_not_found`, `lookup_failed` |\n"
        "| `check_delay_compensation` | order_id | order_id, delay_min, compensation_inr, policy_id (P01), "
        "threshold_met_min | errors from `get_order_details` |\n"
        "| `predict_refund_risk` | order_id | order_id, risk_probability, risk_threshold, risk_flag "
        "(probability >= threshold) from `model_v2.pkl` via `predict_one` | `invalid_order_id`, "
        "`order_not_found`, `prediction_failed` |\n"
        "| `search_policy` | query | query, top three results (policy_id, chunk_id, title, body, text, score), "
        "top_score, min_score, sufficient (top_score >= MIN_SCORE) | `empty_query`, `retrieval_failed` |",
        f"Compensation tiers in code: {COMPENSATION_TIERS} as (minimum delay, INR). Tiers parsed from the P01 text of "
        f"`data/raw/policies.md`: {tiers}. " + ("They match." if tiers == COMPENSATION_TIERS else "They differ.")
        + " Delays below 30 minutes, including early deliveries, earn INR 0. All tools catch exceptions and return "
        "an `error` key instead of raising.",
    ]


def routing_section():
    rows = [
        ("1", "empty", "message is empty or whitespace", "none", "A"),
        ("2", "malformed_order_id", "an `ORD`+digit token that is not exactly ORD plus six digits", "none", "B"),
        ("3", "earlier_conversation", "\"did I / I asked / said / mentioned\"", "`Memory.recall` (k=2)", "I"),
        ("4", "key_fact", "asks for my name, which order or order ID, or my city, and contains no explicit order ID", "key-fact memory", "H"),
        ("5", "introduction", "states name or city, no order ID, no question mark", "none (facts stored)", "-"),
        ("6", "order_risk", "explicit or remembered order ID and \"risk\"", "get_order_details, predict_refund_risk", "C, F"),
        ("7", "order_compensation", "explicit ID with compensation, delay or status wording, or classifier "
         "late_delivery; or remembered ID with compensation wording or delay wording that refers back (it, my order)",
         "get_order_details, check_delay_compensation", "C, D, E"),
        ("8", "order_details", "explicit ID with no other order intent", "get_order_details", "C"),
        ("9", "missing_order_id", "order-specific request, no ID in message or memory", "none", "-"),
        ("10", "policy_search", "anything else", "search_policy", "G"),
    ]
    table = "| Priority | Route | Condition | Tools / memory | Requirement |\n|---|---|---|---|---|\n" + "\n".join(
        f"| {a} | `{b}` | {c} | {d} | {e} |" for a, b, c, d, e in rows)
    return [
        "## 4. Routing rules",
        table,
        "Any order route stops after `get_order_details` if it returns an error. The ticket classifier is a routing "
        "input only: it can turn an explicit-ID message without other wording into a compensation check, but "
        "validation, explicit order IDs and memory intent always take precedence. Its confidence is not a "
        "calibrated probability and is never used as a threshold. In the transcript the classifier labels the "
        "self-introduction as late_delivery, and rule 5 overrides it.",
        "Compensation answers are built from the calculated tool results, with the real P01 section added second, "
        "rather than from the semantic policy ranking. Risk answers state that the probability is a prediction and "
        "not an approved refund, and cite P12 (human review of high-risk orders).",
    ]


def validation_section(scenarios):
    by_kind = {s["kind"]: s for s in scenarios}
    return [
        "## 5. Input validation",
        f"- Empty or whitespace input: \"{escape(EMPTY_RESPONSE)}\", no tools.\n"
        f"- Malformed ID (`Where is ORD00026?`): \"{escape(by_kind['malformed']['result']['answer'])}\", no tools. "
        "IDs are never corrected or padded.\n"
        f"- Valid but unknown ID (`ORD999999`): exactly one `get_order_details` call, then "
        f"\"{escape(by_kind['not_found']['result']['answer'])}\"\n"
        "- Order request with no ID anywhere: asks for the ID, no tools.\n"
        "- Missing key facts: the answer says the fact has not been shared instead of guessing.\n"
        "- Policy question below `MIN_SCORE`: the exact Part D refusal `No policy found for this question.`",
    ]


def memory_section(session):
    return [
        "## 6. Conversation buffer",
        "`Memory.buffer` stores every message as `{turn, role, text}` with role `user` or `AI`, in order. A turn is one "
        "user message and its response, so both share a turn number.",
        "## 7. Persistent key-fact memory",
        "`extract_facts` reads user messages with generic patterns: a capitalised name after \"my name is\", \"I am\", "
        "\"I'm\" or \"this is\"; a capitalised city after \"I am/I'm ... from\", \"I live in\" or \"based in\"; and the "
        "last `ORD` plus six digits ID. Facts are stored in `Memory.facts` under `customer_name`, `customer_city` and "
        "`last_order_id`, read with `Memory.fact(key)` (None when missing), and are never removed by context truncation. "
        "They describe the person in the chat and are stored separately from order records: in the transcript the "
        f"facts say city {session.fact('customer_city')} while order {session.fact('last_order_id')} was delivered in "
        "the city shown by `get_order_details`. Neither source overwrites the other.",
        "## 8. Vector memory",
        f"Every non-empty user message is embedded with the shared `all-MiniLM-L6-v2` model and stored with its text and "
        f"turn number ({len(session.vectors)} entries of {session.vectors[0]['embedding'].shape[0]} dimensions after the "
        "conversation). `recall(query, k=2)` embeds the query, computes `cosine_sim` against every earlier user turn and "
        "returns the k highest as `{turn, text, similarity}`. The agent recalls before storing the current message, and "
        "`recall` also skips the latest entry when it equals the query, so a message never recalls itself.",
        "## 9. Context-token limit",
        f"`MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}`, with tokens approximated as whitespace-separated words of each "
        "message text. `history_for_prompt()` walks back from the newest message and keeps whole messages while the total "
        "stays within the limit, then returns them oldest first. Older messages are excluded from the prompt (listed by "
        "`excluded()` and `excluded_turns()`) but stay in the buffer, and key facts and vector memory are untouched. "
        "The prompt adds a `[MEMORY] role:` label per line, which is not counted.",
    ]


def transcript_section(turns):
    rows, details = [], []
    for t in turns:
        r = t["result"]
        tools = ", ".join(a for a, _, _ in t["tool_calls"] if a != "memory.recall") or "none"
        recalled = "; ".join(f"turn {x['turn']} ({x['similarity']:.3f})" for x in r["recalled"]) or "-"
        rows.append({"turn": t["turn"], "route": r["route"],
                     "ticket (confidence)": f"{r['ticket_category']} ({r['ticket_confidence']:.2f})",
                     "tools": tools, "buffer_tokens": t["buffer_tokens"],
                     "excluded_turns": ", ".join(map(str, t["excluded_turns"])) or "none", "recalled": recalled})
        observations = "\n".join(f"  - `{a}({escape(i)})` -> "
                                 f"{escape(summarize_observation(a, o))}" for a, i, o in t["tool_calls"]) or "  - none"
        facts = ", ".join(f"{k}={v}" for k, v in t["facts"].items()) or "none"
        details.append(f"**Turn {t['turn']}**\n\n- User: {escape(t['message'])}\n- Agent: {escape(r['answer'])}\n"
                       f"- Ticket category: {r['ticket_category']} (confidence {r['ticket_confidence']:.4f}); route "
                       f"`{r['route']}`; thought: {escape(r['trace'][1]['thought'])}\n- Tool calls and observations:\n"
                       f"{observations}\n- Buffer tokens after the turn: {t['buffer_tokens']} of {MAX_CONTEXT_TOKENS}; "
                       f"excluded turns: {', '.join(map(str, t['excluded_turns'])) or 'none'}\n- Key facts: {facts}"
                       + (f"\n- Recalled: {recalled}" if r["recalled"] else ""))
    t3, t11, t12 = turns[2], turns[10], turns[11]
    comp = next(o for a, _, o in t3["tool_calls"] if a == "check_delay_compensation")
    best = t12["result"]["recalled"][0]
    checks = [
        f"- Turn 3 used remembered order {t3['tool_calls'][0][1]} and reported a {comp['delay_min']}-minute delay and "
        f"INR {comp['compensation_inr']} with citation {t3['result']['citation']}.",
        f"- Turn 11 answered from key facts while turns {', '.join(map(str, turns[9]['excluded_turns']))} were already "
        f"outside the prompt-visible buffer: \"{escape(t11['result']['answer'])}\"",
        f"- Turn 12 recalled turn {best['turn']} (\"{escape(best['text'])}\") with cosine similarity "
        f"{best['similarity']:.3f}; the runner-up was " + (
            f"turn {t12['result']['recalled'][1]['turn']} ({t12['result']['recalled'][1]['similarity']:.3f})."
            if len(t12["result"]["recalled"]) > 1 else "none."),
    ]
    return [
        "## 10. Twelve-turn conversation transcript",
        "One `Memory` session, messages sent in order through `run_agent`. Buffer tokens and excluded turns are "
        "measured after each turn is stored.",
        to_markdown_table(pd.DataFrame(rows).set_index("turn"), "turn"),
        *details,
        "Required outcomes:",
        "\n".join(checks),
    ]


def scenario_section(scenarios):
    rows = []
    for s in scenarios:
        r = s["result"]
        rows.append({"#": len(rows) + 1, "message": escape(s["message"]), "expected": s["expected"],
                     "actual answer": escape(r["answer"]), "tools called": ", ".join(s["tools"]) or "none",
                     "delay": s["delay_actual"] if s["delay_actual"] is not None else "-",
                     "compensation": f"INR {s['compensation_actual']}" if s["compensation_actual"] is not None else "-",
                     "citation": r["citation"] or "none", "result": "Pass" if s["passed"] else "Fail"})
    passed = sum(s["passed"] for s in scenarios)
    return [
        "## 11. Scenario evaluation",
        "Each scenario uses a fresh `Memory`. Delays and amounts come from `orders_clean.csv` through the tools.",
        to_markdown_table(pd.DataFrame(rows).set_index("#"), "#"),
        f"Passed: {passed} of {len(scenarios)}.",
    ]


def design_section():
    return [
        "## 12. Single agent versus multiple agents",
        "The scope is four tools, one memory object and ten routes, so a single agent keeps all state in one place "
        "and every decision in one function. Deterministic routing means the same message and session always take the "
        "same path, so a wrong answer can be traced to one rule, one tool output or one retrieved chunk from the trace, "
        "and each rule has a unit test. Specialist agents become useful when the work grows past what fixed rules can "
        "cover: for example an order agent for lookups, delays, compensation and risk; a policy agent for retrieval and "
        "multi-policy answers; a memory agent for profile and history; and an escalation agent that opens tickets and "
        "hands off to humans. A coordinator would then pass the customer message, the session's key facts and recent "
        "history, the verified order ID and order record, tool results with their policy IDs, and a confidence or "
        "refusal signal between them. That adds latency and new failure points, so it is not implemented here.",
    ]


def limitations_section():
    return [
        "## 13. Known limitations",
        "- Intent detection uses fixed regular expressions. Paraphrases outside them fall through to policy search.\n"
        "- The mock LLM restates the first context item; it cannot combine facts or answer two questions in one message "
        "beyond what the context sentence already states.\n"
        "- Name and city extraction needs capitalised words after common phrases; lowercase names are missed and "
        "unusual phrasings may store a wrong fact.\n"
        "- Policy answers inherit the Part D retrieval errors and the `MIN_SCORE` limitation.\n"
        "- The ticket classifier is overconfident on short or off-topic messages (the greeting scores late_delivery), "
        "which is why it never decides a route alone.\n"
        "- Memory lives in process; it is lost on restart and is not shared between server workers.\n"
        "- Scenario expectations were fixed before running, but the routes were developed with these messages in view.",
    ]


def build_agent_report(turns, session, scenarios):
    blocks = [["# Care Agent with Tools and Memory",
               "Generated by `python -m src.run_part_e`. Every transcript line and table value comes from that run."],
              architecture_section(), workflow_section(), tools_section(), routing_section(),
              validation_section(scenarios), memory_section(session), transcript_section(turns),
              scenario_section(scenarios), design_section(), limitations_section()]
    return "\n\n".join("\n\n".join(b) for b in blocks) + "\n"
