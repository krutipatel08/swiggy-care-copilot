import inspect
import os
import re
import subprocess
import sys

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

import src.llm as llm
from src.llm import (EMPTY_QUERY_MESSAGE, MIN_SCORE, REFUSAL, SECTIONS, answer, answer_details, build_prompt,
                     context_items, mock_llm, prompt_sections)
from src.rag import (FIXED_CHUNK_SIZE, build_store, cosine_sim, default_store, fixed_chunks, keyword_retrieve,
                     load_store, read_policies, retrieve, section_chunks)
from src.run_part_d import OUT_OF_SCOPE_QUESTIONS, POLICY_QUESTIONS
from src.text import get_embedder

POLICY_IDS = [f"P{i:02d}" for i in range(1, 13)]


@pytest.fixture(scope="module")
def document():
    return read_policies()


@pytest.fixture(scope="module")
def sections(document):
    return section_chunks(document)


@pytest.fixture(scope="module")
def fixed(document):
    return fixed_chunks(document)


@pytest.fixture(scope="module")
def store():
    return default_store()


def test_exactly_twelve_section_chunks(sections, document):
    assert len(sections) == 12
    assert [c["policy_id"] for c in sections] == POLICY_IDS
    assert len({c["chunk_id"] for c in sections}) == 12
    for chunk in sections:
        assert chunk["text"] == document[chunk["start"]:chunk["end"]]
        assert chunk["text"].startswith(f"## {chunk['policy_id']} - ")
        assert chunk["body"] in document and len(chunk["body"]) > 50


def test_fixed_chunks_preserve_text_and_size(fixed, document):
    assert all(len(c["text"]) <= FIXED_CHUNK_SIZE for c in fixed)
    assert all(len(c["text"]) == FIXED_CHUNK_SIZE for c in fixed[:-1])
    assert "".join(c["text"] for c in fixed) == document
    assert fixed[-1]["end"] == len(document)
    assert len(fixed) == -(-len(document) // FIXED_CHUNK_SIZE)


def test_fixed_chunk_policy_overlap(fixed, sections, document):
    for chunk in fixed:
        expected = []
        for i, section in enumerate(sections):
            end = sections[i + 1]["start"] if i + 1 < len(sections) else len(document)
            if any(section["start"] <= p < end and not document[p].isspace()
                   for p in range(chunk["start"], chunk["end"])):
                expected.append(section["policy_id"])
        assert chunk["policy_ids"] == expected
    assert set(p for c in fixed for p in c["policy_ids"]) == set(POLICY_IDS)


def test_store_has_384_dim_embeddings_and_original_text(store, sections):
    assert store["embeddings"].shape == (12, 384)
    for record, section in zip(store["chunks"], sections):
        assert record["text"] == section["text"] and record["policy_id"] == section["policy_id"]
        assert record["embedding"].shape == (384,)
        np.testing.assert_array_equal(record["embedding"], store["embeddings"][record["embedding_row"]])


def test_saved_store_matches_fresh_embeddings(store, sections):
    fresh = build_store(sections)
    np.testing.assert_allclose(fresh["embeddings"], store["embeddings"], atol=1e-5)
    reloaded = load_store()
    assert [c["chunk_id"] for c in reloaded["chunks"]] == [c["chunk_id"] for c in store["chunks"]]


def test_cosine_matches_sklearn_on_many_pairs(store):
    rng = np.random.default_rng(0)
    pairs = [(rng.normal(size=384), rng.normal(size=384)) for _ in range(20)]
    pairs += [(store["embeddings"][i], store["embeddings"][j]) for i in range(12) for j in range(12)]
    differences = [abs(cosine_sim(a, b) - cosine_similarity([a], [b])[0, 0]) for a, b in pairs]
    assert len(pairs) >= 20
    assert max(differences) <= 1e-6


def test_cosine_edge_cases():
    assert cosine_sim([0, 0, 0], [1, 2, 3]) == 0.0
    assert cosine_sim([0, 0], [0, 0]) == 0.0
    assert cosine_sim([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_sim([1, 0], [-1, 0]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cosine_sim([1, 2], [1, 2, 3])


def test_retrieve_sorted_and_top_k(store):
    results = retrieve("my refund has not arrived in my bank", k=5, store=store)
    scores = [r["score"] for r in results]
    assert len(results) == 5 and scores == sorted(scores, reverse=True)
    assert [r["rank"] for r in results] == [1, 2, 3, 4, 5]
    assert {"chunk_id", "text", "score", "policy_id"} <= set(results[0])
    assert len(retrieve("refund", k=1, store=store)) == 1
    assert len(retrieve("refund", k=50, store=store)) == 12
    assert retrieve("refund", store=store)[0]["chunk_id"] == retrieve("refund", k=1, store=store)[0]["chunk_id"]


@pytest.mark.parametrize("bad_k", [0, -1, 1.5, "3", None, True])
def test_retrieve_rejects_invalid_k(bad_k, store):
    with pytest.raises(ValueError):
        retrieve("refund", k=bad_k, store=store)


@pytest.mark.parametrize("query", ["", "   ", None, 7])
def test_retrieve_handles_empty_queries(query, store):
    assert retrieve(query, store=store) == []
    assert keyword_retrieve(query, chunks=store["chunks"]) == []


def test_keyword_retrieval(sections):
    results = keyword_retrieve("Gold members free delivery", k=3, chunks=sections)
    assert results[0]["policy_id"] == "P11"
    assert [r["score"] for r in results] == sorted((r["score"] for r in results), reverse=True)
    assert all(r["score"] > 0 for r in results)
    assert keyword_retrieve("the and of", chunks=sections) == []
    assert keyword_retrieve("xyzzy plugh", chunks=sections) == []


def test_keyword_ties_are_deterministic(sections):
    first = keyword_retrieve("order", k=12, chunks=sections)
    second = keyword_retrieve("ORDER!", k=12, chunks=sections)
    assert [r["chunk_id"] for r in first] == [r["chunk_id"] for r in second]
    tied = [r for r in first if r["score"] == first[0]["score"]]
    assert [r["policy_id"] for r in tied] == sorted(r["policy_id"] for r in tied)


def test_keyword_baseline_does_not_embed(sections, monkeypatch):
    import src.rag as rag
    monkeypatch.setattr(rag, "embed_texts", lambda *_: pytest.fail("keyword retrieval used embeddings"))
    assert keyword_retrieve("cash on delivery", chunks=sections)


def test_prompt_has_five_sections_and_examples(store):
    chunks = retrieve("Can I pay by cash?", k=2, store=store)
    prompt = build_prompt("Can I pay by cash?", chunks, ["user: Hi, I am Aarav from Pune."])
    headings = re.findall(r"^## (\w+)\s*$", prompt, flags=re.M)
    assert headings == SECTIONS == ["Goal", "Context", "Constraint", "Format", "Example"]
    sections = prompt_sections(prompt)
    assert "Example 1" in sections["Example"] and "Example 2" in sections["Example"]
    assert re.search(r"\[P\d{2}\]", sections["Example"]) and REFUSAL in sections["Example"]
    for phrase in ("only from the provided context", "Cite", "Never invent", REFUSAL, "80 words"):
        assert phrase in sections["Constraint"]
    with open(os.path.join("prompts", "system_prompt.md"), encoding="utf-8") as f:
        static = f.read()
    assert static.split("## Constraint")[1] in prompt


def test_prompt_context_tags(store):
    chunks = retrieve("Can I pay by cash?", k=2, store=store)
    memory = [{"source": "MEMORY", "text": "Customer name is Aarav."}]
    prompt = build_prompt("q", memory + chunks, [{"role": "user", "content": "My order ORD000266 was late"}])
    items = context_items(prompt)
    assert [s for s, _ in items] == ["MEMORY", chunks[0]["policy_id"], chunks[1]["policy_id"], "MEMORY"]
    with pytest.raises(ValueError):
        build_prompt("q", [{"source": "X1", "text": "bad"}], [])
    assert "NO_POLICY_CONTEXT" in prompt_sections(build_prompt("q", [], []))["Context"]


def test_mock_llm_is_deterministic_and_grounded(store):
    chunks = retrieve("Do Gold members get free delivery?", k=3, store=store)
    prompt = build_prompt("Do Gold members get free delivery?", chunks, [])
    first, second = mock_llm(prompt), mock_llm(prompt)
    assert first == second
    assert first.endswith(f"[{chunks[0]['policy_id']}]")
    body = first.rsplit(" [", 1)[0]
    assert body in chunks[0]["text"].replace("\n", " ")
    assert len(first.split()) <= 80


def test_mock_llm_memory_and_refusal():
    prompt = build_prompt("What is my name?", [{"source": "MEMORY", "text": "The customer's name is Aarav."}], [])
    assert mock_llm(prompt) == "The customer's name is Aarav. [MEMORY]"
    assert mock_llm(build_prompt("anything", [], [])) == REFUSAL
    long_memory = {"source": "MEMORY", "text": " ".join(["word"] * 200)}
    assert len(mock_llm(build_prompt("q", [long_memory], [])).split()) <= 80


def test_mock_llm_uses_no_network(monkeypatch, store):
    import socket
    monkeypatch.setattr(socket, "socket", lambda *a, **k: pytest.fail("network used"))
    assert mock_llm(build_prompt("q", retrieve("refund", k=1, store=store), []))


@pytest.mark.parametrize("expected,question", POLICY_QUESTIONS)
def test_answers_are_grounded_with_citations(expected, question, store):
    details = answer_details(question, store=store)
    assert not details["refused"]
    assert re.search(r"\[P\d{2}\]$", details["answer"])
    assert details["citation"] == details["top_policy"]
    assert len(details["answer"].split()) <= 80
    assert details["answer"].rsplit(" [", 1)[0] in " ".join(details["retrieved"][0]["text"].split())


def test_answer_matches_expected_policy_for_most_questions(store):
    correct = sum(answer_details(q, store=store)["citation"] == p for p, q in POLICY_QUESTIONS)
    assert correct >= 10


@pytest.mark.parametrize("question", OUT_OF_SCOPE_QUESTIONS)
def test_out_of_scope_questions_are_refused_exactly(question):
    assert answer(question) == "No policy found for this question."


@pytest.mark.parametrize("query", ["", "   ", None])
def test_answer_handles_empty_query(query):
    assert answer(query) == EMPTY_QUERY_MESSAGE
    assert answer_details(query)["retrieved"] == []


def test_min_score_is_the_single_threshold(monkeypatch):
    calls = []

    def fake_retrieve(query, k=3, store=None):
        calls.append(query)
        return [{"rank": 1, "chunk_id": "section-P06", "policy_id": "P06", "policy_ids": ["P06"],
                 "title": "Cash on Delivery Rules", "body": "Cash on Delivery is available only up to 2000 INR.",
                 "text": "## P06 - Cash on Delivery Rules\n\nCash on Delivery is available only up to 2000 INR.",
                 "score": score}]

    monkeypatch.setattr(llm, "retrieve", fake_retrieve)
    for score, refused in ((MIN_SCORE - 1e-6, True), (MIN_SCORE, False), (MIN_SCORE + 0.3, False)):
        assert (answer(f"query at {score}") == REFUSAL) is refused
    source = inspect.getsource(llm)
    assert len(re.findall(r"^MIN_SCORE = ", source, flags=re.M)) == 1
    assert not any(q in source for _, q in POLICY_QUESTIONS)
    assert not any(q in source for q in OUT_OF_SCOPE_QUESTIONS)


def test_min_score_separates_observed_scores(store):
    in_scope = [retrieve(q, 1, store)[0]["score"] for _, q in POLICY_QUESTIONS]
    out_scope = [retrieve(q, 1, store)[0]["score"] for q in OUT_OF_SCOPE_QUESTIONS]
    assert max(out_scope) < MIN_SCORE <= min(in_scope)


def test_shared_embedding_model_is_reused(store):
    retrieve("refund", store=store)
    from src.text import classify_ticket
    classify_ticket("my refund is late", classifier="mlp")
    assert get_embedder() is get_embedder()
    assert get_embedder.cache_info().misses == 1


def test_report_matches_execution(store):
    with open(os.path.join("docs", "rag_report.md"), encoding="utf-8") as f:
        report = f.read()
    hits = sum(retrieve(q, 1, store)[0]["policy_id"] == p for p, q in POLICY_QUESTIONS)
    assert f"| Section semantic | {hits}/12" in report
    assert f"`MIN_SCORE = {MIN_SCORE}`" in report
    for question in OUT_OF_SCOPE_QUESTIONS:
        assert f"| {question} | refusal |" in report


def test_xgboost_and_embeddings_work_in_one_process():
    code = (
        "import pandas as pd\n"
        "from src.predict import load_model\n"
        "m = load_model('v2')\n"
        "X = pd.read_csv('data/processed/orders_model.csv').drop(columns=['customer_id','order_id','refund_requested'])\n"
        "p = m.predict_proba(X.head(200))[:, 1]\n"
        "from src.llm import answer\n"
        "from src.rag import retrieve\n"
        "assert retrieve('refund timeline for UPI', 1)[0]['policy_id'] == 'P02'\n"
        "print(round(float(p.mean()), 4), answer('Can I use two coupons together?'))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180,
                          env={**os.environ, "PYTHONPATH": "."})
    assert done.returncode == 0, done.stderr[-2000:]
    assert "[P08]" in done.stdout


def test_policies_unchanged_versus_git():
    path = "data/raw/policies.md"
    try:
        committed = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history not available")
    with open(path, "rb") as f:
        assert f.read() == committed
