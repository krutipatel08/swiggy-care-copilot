"""Builds docs/rag_report.md from the computed Part D results."""

import pandas as pd

from src.llm import MAX_WORDS, NO_CONTEXT_MARKER, REFUSAL, SECTIONS
from src.rag import (FIXED_CHUNK_SIZE, STORE_EMBEDDINGS_PATH, STORE_JSON_PATH, keyword_tokens, matched_keywords)
from src.reports import to_markdown_table
from src.text import EMBEDDING_DIM, EMBEDDING_MODEL

METHODS = {"section": "Section semantic", "fixed": "Fixed-size semantic", "keyword": "Keyword baseline"}
BROKEN_EXAMPLES = 3


def escape(text):
    return str(text).replace("|", "\\|").replace("\n", "\\n")


def pct(count, total):
    return f"{100 * count / total:.1f}%"


def short_results(results, kind):
    if not results:
        return "none"
    parts = []
    for r in results:
        label = "+".join(r["policy_ids"]) if r["policy_ids"] else "none"
        score = f"{r['score']:.0f}" if kind == "keyword" else f"{r['score']:.3f}"
        parts.append(f"{label} ({score})")
    return "; ".join(parts)


def mark(value):
    return "yes" if value else "no"


def overview_section(r):
    sections = r["sections"]
    table = pd.DataFrame([{"policy_id": c["policy_id"], "title": c["title"], "characters": len(c["text"]),
                           "words": len(c["body"].split())} for c in sections]).set_index("policy_id")
    return [
        "## 1. Policy dataset overview",
        f"`data/raw/policies.md` is a synthetic handbook of {len(r['document'])} characters with "
        f"{len(sections)} policy sections, each a `## Pxx - Title` heading followed by one paragraph. "
        "It is read only; the run checks its hash before and after.",
        to_markdown_table(table, "policy_id"),
    ]


def broken_boundaries(document, fixed):
    examples = []
    for chunk in fixed:
        start, end = chunk["start"], chunk["end"]
        cut_start = start > 0 and document[start - 1].isalnum() and document[start].isalnum()
        cut_end = end < len(document) and document[end - 1].isalnum() and document[end].isalnum()
        if cut_start or cut_end:
            examples.append((chunk, cut_start, cut_end))
        if len(examples) == BROKEN_EXAMPLES:
            break
    return examples


def word_at(document, position):
    left = position
    while left > 0 and document[left - 1].isalnum():
        left -= 1
    right = position
    while right < len(document) and document[right].isalnum():
        right += 1
    return document[left:right]


def chunking_section(r):
    document, sections, fixed = r["document"], r["sections"], r["fixed"]
    lengths = [len(c["text"]) for c in fixed]
    multi = sum(len(c["policy_ids"]) > 1 for c in fixed)
    counts = pd.DataFrame({"chunks": {"Section-based": len(sections), "Fixed-size (200 chars)": len(fixed)},
                           "min_chars": {"Section-based": min(len(c["text"]) for c in sections),
                                         "Fixed-size (200 chars)": min(lengths)},
                           "max_chars": {"Section-based": max(len(c["text"]) for c in sections),
                                         "Fixed-size (200 chars)": max(lengths)}})
    overlap = pd.DataFrame([{"chunk_id": c["chunk_id"], "start": c["start"], "end": c["end"],
                             "characters": len(c["text"]), "overlapping_policies": ", ".join(c["policy_ids"]) or "none"}
                            for c in fixed]).set_index("chunk_id")
    blocks = []
    for chunk, cut_start, cut_end in broken_boundaries(document, fixed):
        notes = []
        if cut_start:
            notes.append(f"starts inside the word `{word_at(document, chunk['start'])}` "
                         f"(chunk begins with `{chunk['text'].split()[0]}`)")
        if cut_end:
            notes.append(f"ends inside the word `{word_at(document, chunk['end'] - 1)}` "
                         f"(chunk ends with `{chunk['text'].split()[-1]}`)")
        blocks.append(f"**{chunk['chunk_id']}** (characters {chunk['start']} to {chunk['end']}, policies "
                      f"{', '.join(chunk['policy_ids'])}): {'; '.join(notes)}.\n\n```\n{chunk['text']}\n```")
    return [
        "## 2. Chunking strategies",
        "- **Section-based** (`section_chunks`): one chunk per `## Pxx - Title` heading. The chunk text is the exact "
        "source slice from the heading to the end of the paragraph, so the policy ID and wording are kept.\n"
        f"- **Fixed-size** (`fixed_chunks`): consecutive {FIXED_CHUNK_SIZE}-character slices of the whole file with "
        "no overlap. The text is not altered, the last chunk keeps its remaining characters, and each chunk stores "
        "its start and end offsets and every policy section it overlaps (ignoring whitespace-only overlap).",
        "## 3. Chunk counts and examples",
        to_markdown_table(counts, "method"),
        f"Joining the {len(fixed)} fixed-size chunks in order reproduces the file exactly. {multi} of them overlap two "
        "policy sections.",
        to_markdown_table(overlap, "chunk_id"),
        "Three actual fixed-size chunks with broken boundaries:",
        *blocks,
        "**Effect on meaning.** A fixed-size chunk often holds the end of one rule and the start of another, so its "
        "embedding mixes two topics and its text can lose the condition or the number that makes the rule usable "
        "(a threshold separated from its amount, or a heading separated from its body). Split words also become "
        "meaningless fragments to the embedding model.",
        "| Method | Advantages | Limitations |\n|---|---|---|\n"
        "| Section-based | One complete rule per chunk; the policy ID is a natural citation; no split sentences | "
        "Depends on consistent headings; long sections would produce long chunks |\n"
        "| Fixed-size | Needs no document structure; chunk sizes are uniform and predictable | Cuts words and "
        "sentences; mixes topics; citations need extra overlap tracking; retrieval can return a fragment without "
        "the key condition |",
    ]


def embedding_section(r):
    s, f, c = r["section_store"]["embeddings"], r["fixed_store"]["embeddings"], r["cosine"]
    return [
        "## 4. Embedding dimensions",
        f"Both stores use the shared `{EMBEDDING_MODEL}` model from `src.text.get_embedder()` (loaded once per "
        "process, PyTorch limited to one thread). Policies and queries go through the same `embed_texts` call "
        f"(light cleaning, then encoding without extra normalization). Section embeddings: {s.shape}; fixed-size "
        f"embeddings: {f.shape}. Every vector has {EMBEDDING_DIM} dimensions.",
        "## 5. Cosine similarity validation",
        "`cosine_sim(a, b)` computes `dot(a, b) / (norm(a) * norm(b))` in float64 and returns 0.0 when either vector "
        "has zero norm. It was compared with `sklearn.metrics.pairwise.cosine_similarity` on "
        f"{c['pairs']} pairs: every question embedding against every section embedding, neighbouring fixed-size "
        "embeddings, and 20 random Gaussian vector pairs.",
        to_markdown_table(pd.DataFrame({"value": {"pairs compared": c["pairs"],
                                                  "max absolute difference": f"{c['max_abs_difference']:.3e}",
                                                  "mean absolute difference": f"{c['mean_abs_difference']:.3e}",
                                                  "required maximum": "1e-06"}}), "metric"),
        f"Zero-vector inputs return {c['zero_vector_results'][0]} and {c['zero_vector_results'][1]} instead of "
        "dividing by zero.",
    ]


def store_section(r):
    sample = {k: v for k, v in r["section_store"]["chunks"][0].items() if k != "embedding"}
    sample["text"] = sample["text"][:60] + "..."
    sample["body"] = sample["body"][:40] + "..."
    return [
        "## 6. Retrieval store structure",
        f"The section-based store is saved as `{STORE_JSON_PATH}` (model name, dimension and one record per chunk) "
        f"and `{STORE_EMBEDDINGS_PATH}` (a float32 array of shape {r['section_store']['embeddings'].shape}). Each "
        "record holds `chunk_id`, `policy_id`, the original `text` (plus `title` and `body`), character offsets and "
        "`embedding_row`, the row of its vector in the NumPy file. `load_store()` attaches each vector to its record "
        "as `embedding` and checks the shape and model name. The fixed-size store is built in memory for evaluation only.",
        f"Example record (text shortened here):\n\n```\n{sample}\n```",
        "`retrieve(query, k=3, store=None)` embeds the query, computes `cosine_sim` against every stored chunk, sorts "
        "by descending score (ties keep store order) and returns the top k with `rank`, `chunk_id`, `policy_id`, "
        "`policy_ids`, `text` and `score`. Empty or non-string queries return an empty list; a k that is not a "
        "positive integer raises `ValueError`; k above the store size returns every chunk. Without `store` it uses "
        "the saved section store, loaded once per process, so Parts E and F can call it directly. No vector "
        "database or hosted service is used.",
    ]


def keyword_section():
    return [
        "## 7. Keyword retrieval baseline",
        "`keyword_retrieve(query, k=3)` lowercases the query and each section chunk, keeps alphanumeric tokens, "
        "removes scikit-learn's English stop words, and scores each chunk by the number of distinct query words it "
        "contains. Results are sorted by descending score, ties by policy order, and chunks scoring zero are not "
        "returned. No stemming and no embeddings are used.",
    ]


def evaluation_section(r):
    rows = []
    for row in r["retrieval"]:
        res = row["results"]
        rows.append({"expected": row["expected"], "question": escape(row["question"]),
                     **{f"{m} top-3 (score)": short_results(res[m], m) for m in METHODS},
                     **{f"{m} hit@1": mark(row["hit1"][m]) for m in METHODS},
                     **{f"{m} hit@3": mark(row["hit3"][m]) for m in METHODS}})
    table = pd.DataFrame(rows).set_index("expected")
    total = len(r["retrieval"])
    summary = pd.DataFrame({
        METHODS[m]: {"Hit@1": f"{sum(x['hit1'][m] for x in r['retrieval'])}/{total} "
                              f"({pct(sum(x['hit1'][m] for x in r['retrieval']), total)})",
                     "Hit@3": f"{sum(x['hit3'][m] for x in r['retrieval'])}/{total} "
                              f"({pct(sum(x['hit3'][m] for x in r['retrieval']), total)})"}
        for m in METHODS}).T
    return [
        "## 8. Evaluation of the 12 policy questions",
        "Top-3 results per method, the first being the top-1 result. Semantic scores are cosine similarities; keyword "
        "scores are matched-word counts. A fixed-size result counts as correct when the chunk overlaps the expected "
        "policy section, and its label lists every policy it overlaps.",
        to_markdown_table(table, "expected"),
        "## 9. Hit@1 and Hit@3 comparison",
        to_markdown_table(summary, "method"),
    ]


def policy_text(r, policy_id):
    return next(c["text"] for c in r["sections"] if c["policy_id"] == policy_id)


def error_section(r):
    lines = []
    for row in r["retrieval"]:
        expected, question = row["expected"], row["question"]
        words = row["query_keywords"]
        expected_words = matched_keywords(question, policy_text(r, expected))
        missing = [w for w in words if w not in expected_words]
        semantic_ok = row["hit1"]["section"]
        if not row["hit1"]["keyword"] and semantic_ok:
            top = row["results"]["keyword"][0] if row["results"]["keyword"] else None
            wrong = (f" The keyword top-1 was {top['policy_id']}, matching "
                     f"{', '.join(matched_keywords(question, top['text']))}." if top else " No chunk shared any word.")
            lines.append(f"- **{expected}, keyword miss, semantic hit.** Query words {', '.join(words)}; words also in "
                         f"{expected}: {', '.join(expected_words) or 'none'}. The query uses "
                         f"{', '.join(missing) or 'no other words'}, which the policy does not.{wrong} The embedding "
                         "still links the paraphrase to the right policy.")
        for method in ("section", "fixed"):
            if row["hit1"][method]:
                continue
            top = row["results"][method][0]
            rank, score = row["expected_semantic_rank"]
            detail = (f"top-1 was {'+'.join(top['policy_ids']) or 'none'} ({top['score']:.3f})")
            shared = matched_keywords(question, top["text"])
            reason = (f" The top chunk shares the words {', '.join(shared)} with the question, which pulls its "
                      "embedding closer." if shared else
                      " The top chunk shares no exact words, so the match is on general topic only.")
            if method == "section":
                reason += (f" {expected} ranked {rank} with {score:.3f}. Its wording does not contain "
                           f"{', '.join(missing) or 'the query terms'}, so the paraphrase gap is too wide for this "
                           "small embedding model.")
            else:
                reason += (" The fixed-size chunk that holds the key sentence is mixed with a neighbouring policy "
                           "or cut, which dilutes its embedding.")
            lines.append(f"- **{expected}, {METHODS[method].lower()} miss at rank 1** ({'hit' if row['hit3'][method] else 'miss'} "
                         f"at rank 3): {detail}.{reason}")
    return ["## 10. Retrieval error analysis",
            "Explanations below are derived from the exact word overlap between each question and the retrieved "
            "text; they are likely causes, not proof.",
            "\n".join(lines) if lines else "No retrieval errors."]


def prompt_section(r):
    return [
        "## 11. Prompt structure",
        "`build_prompt(query, chunks, history)` fills the static template `prompts/system_prompt.md` and returns one "
        f"string with exactly five sections: {', '.join(SECTIONS)}. Context lists each retrieved chunk on its own line "
        "prefixed with its source tag (`[P01]` to `[P12]`), then conversation history lines tagged `[MEMORY]`, then "
        "the customer question. Context items with `source='MEMORY'` are also accepted for Part E. With no chunks "
        f"and no history, Context holds `{NO_CONTEXT_MARKER}`. Constraint requires answers only from context, a "
        f"source citation, no invented details, the exact refusal and at most {MAX_WORDS} words. Example has two "
        "worked examples: a supported question with a [P06] citation and an unsupported question with the refusal.",
        f"Example prompt built in this run (top-1 chunk for the P06 question plus one memory line):\n\n```\n"
        f"{r['example_prompt']}\n```",
    ]


def mock_section():
    return [
        "## 12. Mock LLM implementation",
        "`mock_llm(prompt)` is plain Python. It reads only the Context section of the prompt, takes the first line "
        "that starts with a `[Pxx]` or `[MEMORY]` tag, drops the policy title prefix, keeps whole sentences up to "
        f"{MAX_WORDS - 1} words and appends the same tag as the citation. With no tagged context line it returns "
        f"exactly `{REFUSAL}`. It is deterministic and uses no external knowledge or network service. It restates "
        "the policy rather than reasoning over the question, so the answer is correct only when retrieval found the "
        "right policy.",
    ]


def threshold_section(r):
    answers = r["answers"]
    in_scope = [a["top_score"] for a in answers if a["in_scope"]]
    out_scope = [a["top_score"] for a in answers if not a["in_scope"]]
    correct_top = [a["top_score"] for a in answers if a["in_scope"] and a["top_policy"] == a["expected"]]
    wrong_top = [a["top_score"] for a in answers if a["in_scope"] and a["top_policy"] != a["expected"]]
    evidence = pd.DataFrame({
        "questions": {"In-scope, top-1 correct": len(correct_top), "In-scope, top-1 wrong": len(wrong_top),
                      "Out-of-scope": len(out_scope)},
        "min_top1_score": {"In-scope, top-1 correct": min(correct_top) if correct_top else None,
                           "In-scope, top-1 wrong": min(wrong_top) if wrong_top else None,
                           "Out-of-scope": min(out_scope)},
        "max_top1_score": {"In-scope, top-1 correct": max(correct_top) if correct_top else None,
                           "In-scope, top-1 wrong": max(wrong_top) if wrong_top else None,
                           "Out-of-scope": max(out_scope)},
    })
    low, high = max(out_scope), min(in_scope)
    return [
        "## 13. MIN_SCORE justification",
        f"`MIN_SCORE = {r['min_score']}` in `src/llm.py`, one constant for every query. `answer()` refuses when the "
        "top-1 cosine similarity is below it.",
        to_markdown_table(evidence, "group"),
        f"The highest out-of-scope top-1 score is {low:.3f} and the lowest in-scope top-1 score is {high:.3f}. "
        + (f"{r['min_score']} lies inside this gap, leaving {r['min_score'] - low:.3f} of margin above the out-of-scope "
           f"maximum and {high - r['min_score']:.3f} below the in-scope minimum; it is a round value near the middle "
           "of the gap rather than at either edge." if low < r["min_score"] <= high else
           "The threshold does not separate the two groups on these questions.")
        + " A threshold cannot fix wrong top-1 policies: those questions score in the same range as correct ones.",
    ]


def answers_section(r):
    answers = r["answers"]
    rows = [{"query": escape(a["query"]), "expected": a["expected"], "top1_policy": a["top_policy"],
             "top1_cosine": f"{a['top_score']:.3f}", "answer": escape(a["answer"]),
             "citation": a["citation"] or "none", "result": "correct" if a["correct"] else "incorrect"}
            for a in answers]
    in_scope = [a for a in answers if a["in_scope"]]
    out_scope = [a for a in answers if not a["in_scope"]]
    correct_in = sum(a["correct"] for a in in_scope)
    refused_in = sum(a["refused"] for a in in_scope)
    wrong_citation = [a for a in in_scope if not a["refused"] and not a["correct"]]
    refused_out = sum(a["answer"] == REFUSAL for a in out_scope)
    summary = pd.DataFrame({"count": {
        "In-scope answered with the correct policy": f"{correct_in}/{len(in_scope)}",
        "In-scope incorrectly refused": f"{refused_in}/{len(in_scope)}",
        "In-scope answered from the wrong policy": f"{len(wrong_citation)}/{len(in_scope)}",
        "Out-of-scope correctly refused (exact text)": f"{refused_out}/{len(out_scope)}"}})
    notes = [f"- {a['expected']}: the answer cites {a['citation']} because retrieval ranked {a['top_policy']} first. "
             "The text is grounded in a real policy but does not answer the question, which is a retrieval error "
             "that the mock LLM cannot detect." for a in wrong_citation]
    return [
        "## 14. Hallucination and refusal evaluation",
        "All 15 questions go through `answer_details()` with the saved section store and the same `MIN_SCORE`. "
        "An in-scope answer is correct when it is not refused and cites the expected policy; an out-of-scope answer "
        f"is correct only when it is exactly `{REFUSAL}`.",
        to_markdown_table(pd.DataFrame(rows).set_index("query"), "query"),
        to_markdown_table(summary, "outcome"),
        "Every answer text is copied from a retrieved policy, so no answer contains invented policy details." +
        ("" if not notes else " The wrong-policy answers are listed below."),
        "\n".join(notes),
        "**Limitation.** `MIN_SCORE` was chosen by looking at scores of these same 15 questions and then evaluated on "
        "them, so the refusal results are optimistic. A held-out set of in-scope and out-of-scope questions is needed "
        "to measure the real refusal and false-refusal rates.",
    ]


def rag_vs_finetune_section():
    return [
        "## 15. RAG versus fine-tuning",
        "Care policies change often (compensation amounts, refund windows, COD limits), and retrieval reads them at "
        "answer time. If the late-delivery threshold in P01 changes from 30 to 45 minutes, editing `policies.md` and "
        "running `python -m src.run_part_d` re-embeds the 12 sections in seconds, and the next answer quotes the new "
        "rule. No model weights change, so there is no retraining, labelled data or regression risk for unrelated "
        "behaviour. Answers stay grounded because each one is copied from a retrieved section and carries its policy "
        "ID, which makes it auditable and lets the system refuse when nothing relevant is found. A fine-tuned model "
        "would store the rules in its weights, could keep quoting an outdated threshold, and cannot cite a source. "
        "Trained models remain the right tool when the output is a learned pattern rather than a stated rule: the "
        "Part C ticket classifier learns how customers phrase each complaint type, and the Part B refund-risk model "
        "learns from delay, rating and history, neither of which a document lookup can provide.",
    ]


def limitations_section(r):
    return [
        "## 16. Known limitations",
        "- Only 12 short policies and 12 evaluation questions; one question changes Hit@1 by 8.3 points.\n"
        "- `MIN_SCORE` was selected and evaluated on the same questions (section 14).\n"
        "- The mock LLM restates the first retrieved policy. It cannot combine policies, apply a rule to the "
        "customer's numbers or notice that the retrieved policy is wrong.\n"
        "- `all-MiniLM-L6-v2` is small; paraphrases far from the policy wording (for example days versus hours) can "
        "rank the wrong section first.\n"
        "- Keyword retrieval has no stemming or synonyms, so word-form differences count as misses.\n"
        "- Section chunking relies on the `## Pxx - Title` heading format; a new heading style would need parser changes.\n"
        "- The policies are synthetic assessment content, not real Swiggy policies.",
    ]


def build_rag_report(r):
    sections = [["# Policy Retrieval and Grounded Answers (RAG) Report",
                 "Generated by `python -m src.run_part_d`. Every number below comes from that run."]]
    for builder in (overview_section, chunking_section, embedding_section, store_section):
        sections.append(builder(r))
    sections.append(keyword_section())
    sections.append(evaluation_section(r))
    sections.append(error_section(r))
    sections.append(prompt_section(r))
    sections.append(mock_section())
    sections.append(threshold_section(r))
    sections.append(answers_section(r))
    sections.append(rag_vs_finetune_section())
    sections.append(limitations_section(r))
    return "\n\n".join("\n\n".join(s for s in block if s) for block in sections) + "\n"
