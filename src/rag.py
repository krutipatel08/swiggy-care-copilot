"""Policy chunking, local embedding store, semantic and keyword retrieval.

Policies and queries are embedded with the same shared model and settings (src.text.embed_texts).
The section store is saved as data/processed/policy_store.json (chunk records) and
data/processed/policy_embeddings.npy (one 384-dimensional row per chunk, aligned by embedding_row).
"""

import json
import os
import re
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.text import EMBEDDING_DIM, EMBEDDING_MODEL, embed_texts

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
STORE_JSON_PATH = os.path.join("data", "processed", "policy_store.json")
STORE_EMBEDDINGS_PATH = os.path.join("data", "processed", "policy_embeddings.npy")
FIXED_CHUNK_SIZE = 200
DEFAULT_K = 3
HEADING_PATTERN = re.compile(r"^## (P\d{2}) - (.+)$", re.M)
KEYWORD_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def read_policies(path=POLICIES_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunks(document):
    """One chunk per '## Pxx - Title' section; text is the exact source slice without trailing whitespace."""
    headings = list(HEADING_PATTERN.finditer(document))
    chunks = []
    for i, match in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(document)
        text = document[match.start():end].rstrip()
        body = document[match.end():match.start() + len(text)].strip()
        chunks.append({"chunk_id": f"section-{match.group(1)}", "policy_id": match.group(1),
                       "policy_ids": [match.group(1)], "title": match.group(2).strip(), "body": body,
                       "text": text, "start": match.start(), "end": match.start() + len(text)})
    return chunks


def section_spans(document):
    """(policy_id, start, end) for each section, where end is the start of the next heading."""
    headings = list(HEADING_PATTERN.finditer(document))
    return [(m.group(1), m.start(), headings[i + 1].start() if i + 1 < len(headings) else len(document))
            for i, m in enumerate(headings)]


def fixed_chunks(document, size=FIXED_CHUNK_SIZE):
    """Consecutive size-character slices of the whole document; the last may be shorter.

    policy_ids lists every section whose span overlaps a non-whitespace character of the chunk, so a
    chunk made only of the handbook title or blank lines overlaps no policy.
    """
    spans = section_spans(document)
    chunks = []
    for number, start in enumerate(range(0, len(document), size)):
        end = min(start + size, len(document))
        text = document[start:end]
        positions = [start + i for i, ch in enumerate(text) if not ch.isspace()]
        overlaps = [pid for pid, s, e in spans if any(s <= p < e for p in positions)]
        chunks.append({"chunk_id": f"fixed-{number:02d}", "policy_id": overlaps[0] if overlaps else None,
                       "policy_ids": overlaps, "text": text, "start": start, "end": end})
    return chunks


def cosine_sim(a, b):
    """dot(a, b) / (norm(a) * norm(b)); returns 0.0 when either vector has zero norm."""
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Vector shapes differ: {a.shape} and {b.shape}")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def build_store(chunks):
    """Embed chunk texts and return an in-memory store {'chunks', 'embeddings'}."""
    embeddings = embed_texts([c["text"] for c in chunks])
    records = [{**c, "embedding_row": i} for i, c in enumerate(chunks)]
    return {"chunks": records, "embeddings": embeddings, "model": EMBEDDING_MODEL}


def save_store(store, json_path=STORE_JSON_PATH, embeddings_path=STORE_EMBEDDINGS_PATH):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    payload = {"embedding_model": store["model"], "embedding_dim": int(store["embeddings"].shape[1]),
               "embeddings_file": os.path.basename(embeddings_path), "chunks": store["chunks"]}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    np.save(embeddings_path, store["embeddings"])


def load_store(json_path=STORE_JSON_PATH, embeddings_path=STORE_EMBEDDINGS_PATH):
    """Load a saved store and attach each chunk's embedding vector; checks alignment and dimension."""
    with open(json_path, encoding="utf-8") as f:
        payload = json.load(f)
    embeddings = np.load(embeddings_path)
    if embeddings.shape != (len(payload["chunks"]), EMBEDDING_DIM):
        raise ValueError(f"Store embeddings have shape {embeddings.shape}")
    if payload["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError(f"Store was built with {payload['embedding_model']}")
    chunks = [{**c, "embedding": embeddings[c["embedding_row"]]} for c in payload["chunks"]]
    return {"chunks": chunks, "embeddings": embeddings, "model": payload["embedding_model"]}


@lru_cache(maxsize=1)
def default_store():
    """Section-based policy store, loaded once per process (for Parts E and F)."""
    return load_store()


def validate_k(k):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return int(k)


def is_blank(query):
    return not isinstance(query, str) or not query.strip()


def result(rank, chunk, score):
    record = {"rank": rank, "chunk_id": chunk["chunk_id"], "policy_id": chunk["policy_id"],
              "policy_ids": list(chunk["policy_ids"]), "text": chunk["text"], "score": float(score)}
    for key in ("title", "body"):
        if key in chunk:
            record[key] = chunk[key]
    return record


def retrieve(query, k=DEFAULT_K, store=None):
    """Top-k chunks by cosine similarity to the query embedding, highest first.

    Returns [] for empty or non-string queries; raises ValueError for k that is not a positive integer.
    k larger than the store returns every chunk. Ties keep store order.
    """
    k = validate_k(k)
    if is_blank(query):
        return []
    store = store or default_store()
    vector = embed_texts([query])[0]
    scores = [cosine_sim(vector, row) for row in store["embeddings"]]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return [result(rank, store["chunks"][i], scores[i]) for rank, i in enumerate(order, start=1)]


def keyword_tokens(text):
    """Lowercase alphanumeric tokens without English stop words."""
    return [t for t in KEYWORD_TOKEN_PATTERN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def keyword_retrieve(query, k=DEFAULT_K, chunks=None):
    """Score = number of distinct query words present in the chunk; no embeddings are used.

    Chunks scoring zero are not returned. Ties are ordered by chunk position.
    """
    k = validate_k(k)
    if is_blank(query):
        return []
    chunks = chunks if chunks is not None else default_store()["chunks"]
    words = set(keyword_tokens(query))
    scored = []
    for i, chunk in enumerate(chunks):
        score = len(words & set(keyword_tokens(chunk["text"])))
        if score > 0:
            scored.append((score, i))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [result(rank, chunks[i], score) for rank, (score, i) in enumerate(scored[:k], start=1)]


def matched_keywords(query, chunk_text):
    return sorted(set(keyword_tokens(query)) & set(keyword_tokens(chunk_text)))
