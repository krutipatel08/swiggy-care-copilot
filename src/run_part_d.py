"""Run Part D end to end: chunking, policy store, retrieval evaluation, grounded answers and report.

Usage: python -m src.run_part_d
"""

import hashlib
import os

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.llm import MIN_SCORE, REFUSAL, answer_details, build_prompt
from src.rag import (POLICIES_PATH, build_store, cosine_sim, fixed_chunks, keyword_retrieve, keyword_tokens,
                     read_policies, retrieve, save_store, section_chunks)
from src.rag_report import build_rag_report
from src.text import embed_texts

REPORT_PATH = os.path.join("docs", "rag_report.md")
RANDOM_STATE = 42
RANDOM_PAIRS = 20

POLICY_QUESTIONS = [
    ("P01", "My food reached after an hour, do I get anything for the wait?"),
    ("P02", "How long until the money is back in my bank account after cancelling?"),
    ("P03", "They forgot to include my raita."),
    ("P04", "The biryani was stone cold and soggy when it arrived."),
    ("P05", "Amount debited from my UPI but the order did not go through."),
    ("P06", "Can I pay by cash for a 3000 rupee order?"),
    ("P07", "I changed my mind right after placing the order, any charge?"),
    ("P08", "Can I use two coupons together?"),
    ("P09", "I got a new SIM and need to update my registered number."),
    ("P10", "The app freezes whenever I open the cart."),
    ("P11", "Do Gold members pay delivery fee on small orders?"),
    ("P12", "Nobody solved my issue for three days, who do I talk to?"),
]
OUT_OF_SCOPE_QUESTIONS = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees.",
    "How do I invest in mutual funds?",
]


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def is_hit(results, expected, k):
    return any(expected in r["policy_ids"] for r in results[:k])


def cosine_validation(section_store, fixed_store, query_vectors):
    """Compare cosine_sim with sklearn on embedding pairs, random pairs and zero-vector pairs."""
    rng = np.random.default_rng(RANDOM_STATE)
    pairs = [(q, p) for q in query_vectors for p in section_store["embeddings"]]
    pairs += [(a, b) for a, b in zip(fixed_store["embeddings"][:-1], fixed_store["embeddings"][1:])]
    pairs += [(rng.normal(size=384), rng.normal(size=384)) for _ in range(RANDOM_PAIRS)]
    differences = [abs(cosine_sim(a, b) - cosine_similarity([a], [b])[0, 0]) for a, b in pairs]
    zero = np.zeros(384)
    zero_cases = [cosine_sim(zero, section_store["embeddings"][0]), cosine_sim(zero, zero)]
    return {"pairs": len(pairs), "max_abs_difference": float(max(differences)),
            "mean_abs_difference": float(np.mean(differences)), "zero_vector_results": zero_cases}


def evaluate_retrieval(section_store, fixed_store):
    rows = []
    for expected, question in POLICY_QUESTIONS:
        methods = {"section": retrieve(question, 3, section_store), "fixed": retrieve(question, 3, fixed_store),
                   "keyword": keyword_retrieve(question, 3, section_store["chunks"])}
        rows.append({"expected": expected, "question": question, "results": methods,
                     "hit1": {m: is_hit(r, expected, 1) for m, r in methods.items()},
                     "hit3": {m: is_hit(r, expected, 3) for m, r in methods.items()},
                     "expected_semantic_rank": expected_rank(question, expected, section_store),
                     "query_keywords": keyword_tokens(question)})
    return rows


def expected_rank(question, expected, store):
    ranked = retrieve(question, len(store["chunks"]), store)
    for r in ranked:
        if expected in r["policy_ids"]:
            return r["rank"], r["score"]
    return None, None


def evaluate_answers(store):
    rows = []
    for expected, question in POLICY_QUESTIONS:
        d = answer_details(question, store=store)
        rows.append({**d, "expected": expected, "in_scope": True,
                     "correct": not d["refused"] and d["citation"] == expected})
    for question in OUT_OF_SCOPE_QUESTIONS:
        d = answer_details(question, store=store)
        rows.append({**d, "expected": "refusal", "in_scope": False, "correct": d["answer"] == REFUSAL})
    return rows


def main():
    raw_hash = file_hash(POLICIES_PATH)
    document = read_policies()
    sections, fixed = section_chunks(document), fixed_chunks(document)
    section_store, fixed_store = build_store(sections), build_store(fixed)
    save_store(section_store)

    retrieval = evaluate_retrieval(section_store, fixed_store)
    answers = evaluate_answers(section_store)
    query_vectors = embed_texts([q for _, q in POLICY_QUESTIONS] + OUT_OF_SCOPE_QUESTIONS)
    results = {
        "document": document, "sections": sections, "fixed": fixed, "section_store": section_store,
        "fixed_store": fixed_store, "cosine": cosine_validation(section_store, fixed_store, query_vectors),
        "retrieval": retrieval, "answers": answers, "min_score": MIN_SCORE,
        "example_prompt": build_prompt(POLICY_QUESTIONS[5][1], retrieve(POLICY_QUESTIONS[5][1], 1, section_store),
                                       ["user: Hi, I am Aarav from Pune."]),
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(build_rag_report(results))
    if file_hash(POLICIES_PATH) != raw_hash:
        raise RuntimeError("policies.md was modified")
    return results


if __name__ == "__main__":
    main()
