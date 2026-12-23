"""Single care agent with a perceive, reason, act and observe loop over the four tools and session memory.

Routing is deterministic and evaluated in this order (first match wins):
    empty -> malformed_order_id -> earlier_conversation -> key_fact -> introduction ->
    order lookup (explicit ID, or remembered ID for compensation/delay/risk requests) -> missing_order_id ->
    policy_search.
The ticket classifier result is recorded and used only to treat an explicit order message as a delay
complaint; its confidence is not a calibrated probability.
"""

import re

from src.llm import REFUSAL, build_prompt, mock_llm
from src.memory import Memory, extract_facts
from src.text import classify_ticket
from src.tools import (COMPENSATION_POLICY, check_delay_compensation, get_order_details, policy_section,
                       predict_refund_risk, search_policy)

VALID_ORDER = re.compile(r"\bORD\d{6}\b")
ORDER_CANDIDATE = re.compile(r"(?<![A-Za-z0-9])ORD[-#_]?\d[A-Za-z0-9]*", re.I)
COMPENSATION_INTENT = re.compile(r"\b(compensat\w*|credit\w*|what do i get|anything for|entitled)\b", re.I)
DELAY_INTENT = re.compile(r"\b(late|delay\w*|wait\w*|never reached|not (?:yet )?(?:arrived|reached)|"
                          r"took (?:so |too )?long)\b", re.I)
STATUS_INTENT = re.compile(r"\b(status|where is|track\w*)\b", re.I)
RISK_INTENT = re.compile(r"\b(refund risk|risk)\b", re.I)
EARLIER_INTENT = re.compile(r"\b(did i|have i|i)\s+(ask|asked|say|said|mention|mentioned|tell|told)\b", re.I)
NAME_QUESTION = re.compile(r"\b(my name|who am i)\b", re.I)
ORDER_QUESTION = re.compile(r"\b(which|what) order\b|\border (?:id|number)\b", re.I)
CITY_QUESTION = re.compile(r"\b(my city|where am i from|where do i live|which city am i)\b", re.I)
REFERS_BACK = re.compile(r"\b(it|that order|this order|the order|my order|same order)\b", re.I)

EMPTY_RESPONSE = "Please type your question or share your order ID so I can help."
MALFORMED_RESPONSE = ("{candidate} is not a valid order ID. Order IDs are ORD followed by exactly six digits. "
                      "Please check the ID and send it again.")
NOT_FOUND_RESPONSE = "Sorry, I could not find order {order_id} in our records. Please check the order ID and try again."
TOOL_ERROR_RESPONSE = "Sorry, I could not retrieve the details for order {order_id} right now. Please try again later."
MISSING_ORDER_RESPONSE = ("Please share your order ID (ORD followed by six digits) so I can check the actual "
                          "delivery details.")
RECALL_K = 2


def perceive(message, session):
    """Findings from the raw message: order IDs, malformed IDs, ticket class, intents and remembered order."""
    text = message if isinstance(message, str) else ""
    valid = VALID_ORDER.findall(text)
    malformed = [c for c in ORDER_CANDIDATE.findall(text) if not VALID_ORDER.fullmatch(c)]
    category, confidence = classify_ticket(text)
    return {
        "empty": not text.strip(), "order_ids": valid, "malformed_ids": malformed,
        "ticket_category": category, "ticket_confidence": round(confidence, 4),
        "compensation": bool(COMPENSATION_INTENT.search(text)), "delay": bool(DELAY_INTENT.search(text)),
        "status": bool(STATUS_INTENT.search(text)), "risk": bool(RISK_INTENT.search(text)),
        "earlier_conversation": bool(EARLIER_INTENT.search(text)),
        "fact_questions": [name for name, pattern in (("customer_name", NAME_QUESTION),
                                                     ("last_order_id", ORDER_QUESTION),
                                                     ("customer_city", CITY_QUESTION)) if pattern.search(text)],
        "stated_facts": {k: v for k, v in extract_facts(text).items() if k != "last_order_id"},
        "question": "?" in text,
        "refers_back": bool(REFERS_BACK.search(text)),
        "remembered_order_id": session.fact("last_order_id"),
    }


def reason(p):
    """Route name, order ID to use and a short factual thought, from fixed rules in priority order."""
    if p["empty"]:
        return "empty", None, "Message is empty, so ask for input and call no tools."
    if p["malformed_ids"]:
        return "malformed_order_id", None, (f"{p['malformed_ids'][0]} does not match ORD plus six digits, so reject "
                                            "it without calling tools.")
    if p["earlier_conversation"]:
        return "earlier_conversation", None, "Message asks about an earlier message, so use vector memory recall."
    if p["fact_questions"] and not p["order_ids"]:
        return "key_fact", None, f"Message asks for remembered facts ({', '.join(p['fact_questions'])}), so use key-fact memory."
    if p["stated_facts"] and not p["order_ids"] and not p["question"]:
        return "introduction", None, "Message only introduces the customer, so store the facts and acknowledge them."
    order_intent = p["compensation"] or p["delay"] or p["status"] or p["risk"]
    kind = "risk" if p["risk"] else ("compensation" if order_intent or p["ticket_category"] == "late_delivery"
                                     else "details")
    if p["order_ids"]:
        return f"order_{kind}", p["order_ids"][-1], (f"Explicit order ID {p['order_ids'][-1]} found; look it up first "
                                                     f"and then handle a {kind} request.")
    if order_intent and (p["refers_back"] or p["compensation"] or p["risk"]):
        if p["remembered_order_id"]:
            return f"order_{kind}", p["remembered_order_id"], (f"No ID in message; use remembered order "
                                                               f"{p['remembered_order_id']} for the {kind} request.")
        return "missing_order_id", None, "Order-specific request without any known order ID, so ask for it."
    return "policy_search", None, "General question without order or memory intent, so search the policies."


def plan_tools(route, order_id):
    if not route.startswith("order_"):
        return [("search_policy", None)] if route == "policy_search" else []
    tools = [("get_order_details", order_id)]
    if route == "order_compensation":
        tools.append(("check_delay_compensation", order_id))
    elif route == "order_risk":
        tools.append(("predict_refund_risk", order_id))
    return tools


TOOLS = {"get_order_details": get_order_details, "check_delay_compensation": check_delay_compensation,
         "predict_refund_risk": predict_refund_risk, "search_policy": search_policy}


def act(route, order_id, message):
    """Run the planned tools in order and stop after the first tool error."""
    calls = []
    for name, argument in plan_tools(route, order_id):
        argument = message if name == "search_policy" else argument
        observation = TOOLS[name](argument)
        calls.append({"tool": name, "input": argument, "output": observation})
        if "error" in observation and name != "search_policy":
            break
    return calls


def policy_context(policy_id):
    section = policy_section(policy_id)
    return {"source": policy_id, "title": section["title"], "body": section["body"], "text": section["text"]}


def order_sentence(details):
    late = details["delay_min"]
    timing = (f"{late} minutes late" if late > 0 else ("on time" if late == 0 else f"{-late} minutes early"))
    return (f"Order {details['order_id']} ({details['city']}, {details['payment_mode']}, {details['order_value_inr']} "
            f"INR) was promised in {details['promised_eta_min']} minutes and delivered in "
            f"{details['actual_delivery_min']} minutes, {timing}.")


def compensation_context(details, comp):
    if comp["compensation_inr"] > 0:
        rule = (f"Under {comp['policy_id']} a delay of {comp['threshold_met_min']} minutes or more qualifies for a "
                f"{comp['compensation_inr']} INR wallet credit, so the policy compensation is INR "
                f"{comp['compensation_inr']}. {comp['policy_id']} states that credits are added automatically within "
                "24 hours; this assistant does not issue credits itself.")
    else:
        rule = (f"Under {comp['policy_id']} credits start at a delay of 30 minutes, so the policy compensation is "
                "INR 0.")
    return {"source": comp["policy_id"], "title": "Late Delivery Compensation",
            "body": f"{order_sentence(details)} {rule}", "text": ""}


def risk_context(details, risk):
    """Risk answer context; P12 is cited only for its statement about orders flagged as high refund risk."""
    position = "at or above" if risk["risk_flag"] else "below"
    if risk["risk_flag"]:
        rule = "P12 states that orders flagged as high refund risk are reviewed by a human before any automatic rejection."
    else:
        rule = "The order is not flagged, so the P12 human-review rule for flagged orders does not apply."
    body = (f"Order {details['order_id']} was {details['delay_min']} minutes late. The refund-risk model estimates a "
            f"{risk['risk_probability']:.2f} probability of a refund request, {position} its {risk['risk_threshold']} "
            "threshold. This is a model prediction, not policy eligibility or an approved refund. " + rule)
    return {"source": "P12", "title": "Escalation", "body": body, "text": ""}


def details_context(details):
    body = f"{order_sentence(details)} Under P01 compensation applies only to delays of 30 minutes or more."
    return {"source": COMPENSATION_POLICY, "title": "Late Delivery Compensation", "body": body, "text": ""}


FACT_LABELS = {"customer_name": "name", "last_order_id": "most recently mentioned order ID",
               "customer_city": "city"}


def fact_context(session, keys):
    sentences = []
    for key in keys:
        value = session.fact(key)
        label = FACT_LABELS[key]
        sentences.append(f"Your {label} is {value}." if value else f"You have not told me your {label} yet.")
    return {"source": "MEMORY", "text": " ".join(sentences)}


def observe(route, perception, calls, message, session):
    """Turn tool results or memory into context, then answer with build_prompt and mock_llm."""
    history = session.history_for_prompt()
    if route == "empty":
        return EMPTY_RESPONSE, None, {}
    if route == "malformed_order_id":
        return MALFORMED_RESPONSE.format(candidate=perception["malformed_ids"][0]), None, {}
    if route == "missing_order_id":
        return MISSING_ORDER_RESPONSE, None, {}
    extra = {}
    if route.startswith("order_"):
        outputs = {c["tool"]: c["output"] for c in calls}
        details = outputs["get_order_details"]
        if details.get("error") == "order_not_found":
            return NOT_FOUND_RESPONSE.format(order_id=details["order_id"]), None, {}
        failed = next((c["output"] for c in calls if "error" in c["output"]), None)
        if failed:
            return TOOL_ERROR_RESPONSE.format(order_id=details.get("order_id")), None, {}
        if route == "order_compensation":
            first = compensation_context(details, outputs["check_delay_compensation"])
        elif route == "order_risk":
            first = risk_context(details, outputs["predict_refund_risk"])
        else:
            first = details_context(details)
        chunks = [first, policy_context(first["source"])]
    elif route == "policy_search":
        result = calls[0]["output"]
        if "error" in result or not result["sufficient"]:
            prompt = build_prompt(message, [], [])
            return mock_llm(prompt), prompt, {}
        chunks = [{"source": r["policy_id"], "title": r["title"], "body": r["body"], "text": r["text"]}
                  for r in result["results"]]
    elif route == "key_fact":
        chunks = [fact_context(session, perception["fact_questions"])]
    elif route == "introduction":
        stated = perception["stated_facts"]
        chunks = [{"source": "MEMORY", "text": "Thanks, I have noted " + " and ".join(
            f"your {FACT_LABELS[k]} as {v}" for k, v in stated.items()) + "."}]
    else:
        recalled = session.recall(message, k=RECALL_K)
        extra["recalled"] = recalled
        if not recalled:
            chunks = [{"source": "MEMORY", "text": "There are no earlier messages in this conversation to recall."}]
        else:
            best = recalled[0]
            chunks = [{"source": "MEMORY", "text": f"In turn {best['turn']} you asked: \"{best['text']}\" "
                                                   f"(similarity {best['similarity']:.2f})."}]
            chunks += [{"source": "MEMORY", "text": f"Turn {r['turn']}: {r['text']}"} for r in recalled[1:]]
    prompt = build_prompt(message, chunks, history)
    return mock_llm(prompt), prompt, extra


def run_agent(message, session=None):
    """Answer one message using session memory; returns answer, trace and per-turn diagnostics."""
    session = session if session is not None else Memory()
    perception = perceive(message, session)
    trace = [{"stage": "perceive", "thought": "Read the message, find order IDs, classify it and detect intents.",
              "action": "perceive", "action_input": message, "observation": perception}]
    route, order_id, thought = reason(perception)
    trace.append({"stage": "reason", "thought": thought, "action": "route",
                  "action_input": {"order_id": order_id}, "observation": {"route": route,
                                                                           "planned_tools": [t for t, _ in plan_tools(route, order_id)]}})
    calls = act(route, order_id, message)
    for call in calls:
        trace.append({"stage": "act", "thought": f"Run {call['tool']} for the {route} route.",
                      "action": call["tool"], "action_input": call["input"], "observation": call["output"]})
    if route == "earlier_conversation":
        trace.append({"stage": "act", "thought": "Recall the most similar earlier user turns.",
                      "action": "memory.recall", "action_input": {"query": message, "k": RECALL_K},
                      "observation": None})
    answer, prompt, extra = observe(route, perception, calls, message, session)
    if "recalled" in extra:
        trace[-1]["observation"] = extra["recalled"]
    trace.append({"stage": "observe", "thought": "Build grounded context and answer with the mock LLM."
                  if prompt else "Respond directly without an LLM call.",
                  "action": "build_prompt+mock_llm" if prompt else "respond", "action_input": route,
                  "observation": answer})

    lookup = next((c["output"] for c in calls if c["tool"] == "get_order_details"), None)
    remember = not (isinstance(message, str) and lookup is not None and "error" in lookup)
    session.add_user(message if isinstance(message, str) else "", remember_order=remember)
    session.add_ai(answer)
    return {"answer": answer, "trace": trace, "route": route, "tools_called": [c["tool"] for c in calls],
            "ticket_category": perception["ticket_category"], "ticket_confidence": perception["ticket_confidence"],
            "citation": citation_of(answer), "refused": answer == REFUSAL, "recalled": extra.get("recalled", []),
            "prompt": prompt, "session": session}


def citation_of(answer):
    match = re.search(r"\[(P\d{2}|MEMORY)\]\s*$", answer)
    return match.group(1) if match else None

