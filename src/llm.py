"""Prompt construction, a deterministic mock LLM and the grounded answer function.

No external LLM or network service is called. mock_llm answers only from the first context chunk
of the prompt it receives.
"""

import os
import re
from functools import lru_cache

from src.rag import DEFAULT_K, is_blank, retrieve

PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
SECTIONS = ["Goal", "Context", "Constraint", "Format", "Example"]
REFUSAL = "No policy found for this question."
EMPTY_QUERY_MESSAGE = "Please enter a question."
NO_CONTEXT_MARKER = "NO_POLICY_CONTEXT"
MEMORY_TAG = "MEMORY"
MAX_WORDS = 80
MIN_SCORE = 0.20
CONTEXT_LINE = re.compile(r"^\[(P\d{2}|MEMORY)\] (.+)$")


@lru_cache(maxsize=1)
def prompt_template():
    with open(PROMPT_PATH, encoding="utf-8") as f:
        return f.read()


def one_line(text):
    return " ".join(str(text).split())


def chunk_source(chunk):
    """Source tag for a context item: its policy_id (P01 to P12) or MEMORY."""
    source = chunk.get("source") or chunk.get("policy_id")
    if source != MEMORY_TAG and not re.fullmatch(r"P\d{2}", str(source)):
        raise ValueError(f"Context item has no valid source tag: {source!r}")
    return source


def chunk_line(chunk):
    """'[P01] Title: body' for section chunks, '[TAG] text' otherwise, always on one line."""
    source = chunk_source(chunk)
    if chunk.get("title") and chunk.get("body"):
        return f"[{source}] {one_line(chunk['title'])}: {one_line(chunk['body'])}"
    text = chunk["text"]
    if source != MEMORY_TAG:
        text = re.sub(r"^#+\s*P\d{2}\s*-\s*", "", text.strip())
    return f"[{source}] {one_line(text)}"


def history_line(entry):
    if isinstance(entry, dict):
        role = entry.get("role")
        content = entry.get("content", entry.get("text", ""))
        return f"[{MEMORY_TAG}] {role}: {one_line(content)}" if role else f"[{MEMORY_TAG}] {one_line(content)}"
    return f"[{MEMORY_TAG}] {one_line(entry)}"


def build_prompt(query, chunks, history):
    """Prompt with Goal, Context, Constraint, Format and Example sections.

    chunks: retrieved policy chunks (or {'source': 'MEMORY', 'text': ...} items) in priority order.
    history: conversation memory entries (strings or {'role', 'content'} dicts), tagged [MEMORY].
    With no chunks and no history the Context section holds NO_POLICY_CONTEXT.
    """
    lines = [chunk_line(c) for c in (chunks or [])] + [history_line(h) for h in (history or [])]
    context = "\n".join(lines) if lines else NO_CONTEXT_MARKER
    return (prompt_template().replace("{{CONTEXT}}", context)
            .replace("{{QUESTION}}", one_line(query or "")))


def prompt_sections(prompt):
    """Map each '## Name' heading of the prompt to its text."""
    parts = re.split(r"^## (\w+)\s*$", prompt, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def context_items(prompt):
    """(source, text) pairs from the Context section, in order."""
    context = prompt_sections(prompt).get("Context", "")
    items = []
    for line in context.splitlines():
        match = CONTEXT_LINE.match(line.strip())
        if match:
            items.append((match.group(1), match.group(2)))
    return items


def limit_words(text, limit):
    """Whole sentences up to limit words; a single overlong sentence is cut at the limit."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept, count = [], 0
    for sentence in sentences:
        words = sentence.split()
        if count + len(words) > limit:
            if not kept:
                kept.append(" ".join(words[:limit]))
            break
        kept.append(sentence)
        count += len(words)
    return " ".join(kept)


def mock_llm(prompt):
    """Deterministic stand-in for an LLM: restate the first context chunk with its citation.

    Returns REFUSAL when the Context section has no tagged chunk (for example NO_POLICY_CONTEXT).
    The title prefix of a policy chunk is dropped so only the policy statement is returned.
    """
    items = context_items(prompt)
    if not items:
        return REFUSAL
    source, text = items[0]
    if source != MEMORY_TAG and ": " in text:
        text = text.split(": ", 1)[1]
    citation = f"[{source}]"
    return f"{limit_words(text, MAX_WORDS - 1)} {citation}"


def answer_details(query, k=DEFAULT_K, store=None, min_score=MIN_SCORE):
    """Full grounded-answer record: answer, citation, retrieved chunks, top score and refusal flag."""
    if is_blank(query):
        return {"query": query, "answer": EMPTY_QUERY_MESSAGE, "citation": None, "refused": True,
                "top_policy": None, "top_score": None, "retrieved": [], "prompt": None}
    retrieved = retrieve(query, k=k, store=store)
    top_score = retrieved[0]["score"] if retrieved else None
    sufficient = top_score is not None and top_score >= min_score
    prompt = build_prompt(query, retrieved if sufficient else [], [])
    response = mock_llm(prompt)
    citation = re.search(r"\[(P\d{2}|MEMORY)\]\s*$", response)
    return {"query": query, "answer": response, "citation": citation.group(1) if citation else None,
            "refused": response == REFUSAL, "top_policy": retrieved[0]["policy_id"] if retrieved else None,
            "top_score": top_score, "retrieved": retrieved, "prompt": prompt}


def answer(query):
    """Grounded policy answer with its [Pxx] citation, or REFUSAL when the best match is below MIN_SCORE."""
    return answer_details(query)["answer"]
