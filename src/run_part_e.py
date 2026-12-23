"""Run Part E: the 12-turn conversation, the eight scenarios and docs/agent_report.md.

Usage: python -m src.run_part_e
"""

import os

from src.agent import run_agent
from src.agent_report import build_agent_report
from src.memory import Memory
from src.tools import policy_section

REPORT_PATH = os.path.join("docs", "agent_report.md")

CONVERSATION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also, what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    {"message": "ORD000266 was delivered so late, what do I get?", "kind": "compensation", "delay": 104,
     "compensation": 100, "policy": "P01"},
    {"message": "Order ORD000047 arrived late.", "kind": "compensation", "delay": 58, "compensation": 50,
     "policy": "P01"},
    {"message": "ORD000009 reached after a long wait.", "kind": "compensation", "delay": 30, "compensation": 50,
     "policy": "P01"},
    {"message": "ORD000001 was a bit late.", "kind": "compensation", "delay": 29, "compensation": 0,
     "policy": "P01"},
    {"message": "ORD000002 was fine, just checking the status.", "kind": "compensation", "delay": 8,
     "compensation": 0, "policy": "P01"},
    {"message": "ORD999999 never reached me.", "kind": "not_found"},
    {"message": "Where is ORD00026?", "kind": "malformed"},
    {"message": "How long does a card refund take?", "kind": "policy", "policy": "P02"},
]


def tool_output(result, tool):
    return next((c["observation"] for c in result["trace"] if c["action"] == tool), None)


def run_conversation():
    session = Memory()
    turns = []
    for message in CONVERSATION:
        result = run_agent(message, session)
        turns.append({"turn": session.turn, "message": message, "result": result,
                      "tool_calls": [(t["action"], t["action_input"], t["observation"]) for t in result["trace"]
                                     if t["stage"] == "act"],
                      "buffer_tokens": session.prompt_tokens(), "excluded_turns": session.excluded_turns(),
                      "facts": dict(session.facts)})
    return turns, session


def expected_text(s):
    if s["kind"] == "compensation":
        return f"Delay {s['delay']} min, INR {s['compensation']}, cite {s['policy']}"
    if s["kind"] == "not_found":
        return "Order not found; only get_order_details; polite response"
    if s["kind"] == "malformed":
        return "Malformed ID rejected; no tool calls"
    return f"search_policy only; cite {s['policy']}; text from the policy"


def evaluate_scenario(s):
    result = run_agent(s["message"], Memory())
    comp = tool_output(result, "check_delay_compensation") or {}
    details = tool_output(result, "get_order_details") or {}
    answer, tools = result["answer"], result["tools_called"]
    if s["kind"] == "compensation":
        passed = (tools == ["get_order_details", "check_delay_compensation"] and comp.get("delay_min") == s["delay"]
                  and comp.get("compensation_inr") == s["compensation"] and result["citation"] == s["policy"]
                  and f"INR {s['compensation']}" in answer and f"{s['delay']} minutes late" in answer)
    elif s["kind"] == "not_found":
        passed = (tools == ["get_order_details"] and details.get("error") == "order_not_found"
                  and result["citation"] is None and answer.startswith("Sorry"))
    elif s["kind"] == "malformed":
        passed = tools == [] and result["route"] == "malformed_order_id"
    else:
        statement = answer.rsplit(" [", 1)[0]
        passed = (tools == ["search_policy"] and result["citation"] == s["policy"]
                  and statement in " ".join(policy_section(s["policy"])["body"].split()))
    return {**s, "expected": expected_text(s), "result": result, "tools": tools,
            "delay_actual": comp.get("delay_min"), "compensation_actual": comp.get("compensation_inr"),
            "passed": passed}


def main():
    turns, session = run_conversation()
    scenarios = [evaluate_scenario(s) for s in SCENARIOS]
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(build_agent_report(turns, session, scenarios))
    return turns, session, scenarios


if __name__ == "__main__":
    main()
