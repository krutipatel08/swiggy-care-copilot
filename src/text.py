"""Ticket text cleaning, manual TF-IDF, shared embedder and the reusable ticket classifier.

classify_ticket returns ("unknown", 0.0) for empty, non-string or content-free input
(for example text that is only a URL or stop words).
"""

import math
import os
import re
from collections import Counter
from functools import lru_cache

import joblib
import numpy as np
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
TFIDF_MODEL_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = os.path.join("models", "ticket_mlp_v1.pt")
SELECTED_CLASSIFIER = "mlp"
UNKNOWN_CATEGORY = "unknown"
TORCH_THREADS = 1

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#\w+")
ORDER_REFERENCE_PATTERN = re.compile(r"\bord\d+\b")
PUNCTUATION_PATTERN = re.compile(r"[^a-z0-9\s]")
DIGIT_PATTERN = re.compile(r"\d+")

_stemmer = PorterStemmer()


def clean_text(s):
    """Lowercase, strip URLs, mentions, hashtags, order references, punctuation and digits, then tokenize."""
    s = s.lower()
    s = URL_PATTERN.sub(" ", s)
    s = MENTION_PATTERN.sub(" ", s)
    s = HASHTAG_PATTERN.sub(" ", s)
    s = ORDER_REFERENCE_PATTERN.sub(" ", s)
    s = PUNCTUATION_PATTERN.sub(" ", s)
    s = DIGIT_PATTERN.sub(" ", s)
    return s.split()


def content_tokens(s):
    """clean_text tokens without stop words and single-character tokens."""
    return [t for t in clean_text(s) if t not in ENGLISH_STOP_WORDS and len(t) > 1]


def preprocess(s):
    """clean_text, stop-word removal and Porter stemming; used by the TF-IDF classifier."""
    return [_stemmer.stem(t) for t in content_tokens(s)]


@lru_cache(maxsize=1)
def get_lemmatizer():
    """WordNet lemmatizer; downloads the WordNet corpus on first use if it is missing."""
    import nltk
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("tests")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        lemmatizer = WordNetLemmatizer()
    return lemmatizer


def lemmatize_token(token):
    """Verb lemma first, then noun lemma, so 'waiting' becomes 'wait' and 'items' becomes 'item'."""
    lemmatizer = get_lemmatizer()
    return lemmatizer.lemmatize(lemmatizer.lemmatize(token, pos="v"), pos="n")


def preprocess_lemma(s):
    """Same as preprocess but with lemmatization; used only for the technique comparison."""
    return [lemmatize_token(t) for t in content_tokens(s)]


def light_clean(s):
    """Light cleaning for sentence embeddings: no stemming, stop-word removal or punctuation removal."""
    s = URL_PATTERN.sub(" ", s.lower())
    s = MENTION_PATTERN.sub(" ", s)
    s = HASHTAG_PATTERN.sub(" ", s)
    s = ORDER_REFERENCE_PATTERN.sub(" ", s)
    return " ".join(s.split())


def tfidf_breakdown(corpus, doc_index, term):
    """Manual TF-IDF parts: tf = count / terms in document, idf = ln(N / document frequency).

    corpus is a list of token lists (or whitespace-separated strings). A term found in no document scores 0.
    """
    docs = [d.split() if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    count = Counter(doc)[term]
    document_frequency = sum(1 for d in docs if term in d)
    tf = count / len(doc) if doc else 0.0
    idf = math.log(len(docs) / document_frequency) if document_frequency else 0.0
    return {"count": count, "doc_length": len(doc), "n_documents": len(docs),
            "document_frequency": document_frequency, "tf": tf, "idf": idf, "tfidf": tf * idf}


def tfidf_manual(corpus, doc_index, term):
    """Manual TF-IDF of term in corpus[doc_index], without smoothing or normalization."""
    return tfidf_breakdown(corpus, doc_index, term)["tfidf"]


def limit_torch_threads():
    """Run PyTorch single-threaded.

    PyTorch deadlocks in this environment when it runs multi-threaded in a process where XGBoost
    (Part B) has already used OpenMP. One thread avoids this and is fast enough for single tickets.
    """
    import torch
    torch.set_num_threads(TORCH_THREADS)


@lru_cache(maxsize=1)
def get_embedder():
    """Shared all-MiniLM-L6-v2 model on CPU, loaded once per process and reused by all callers."""
    from sentence_transformers import SentenceTransformer
    limit_torch_threads()
    try:
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_texts(texts):
    """Embed texts with the shared model after light cleaning; every vector must have 384 dimensions."""
    cleaned = [light_clean(t) for t in texts]
    vectors = get_embedder().encode(cleaned, convert_to_numpy=True, show_progress_bar=False)
    if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"Expected {EMBEDDING_DIM}-dimensional embeddings, got shape {vectors.shape}")
    return vectors.astype(np.float32)


def load_classifier(name=None):
    """Return the trained ticket classifier, loaded once per process: 'tfidf' pipeline or 'mlp' checkpoint."""
    return _load_classifier(name or SELECTED_CLASSIFIER)


@lru_cache(maxsize=None)
def _load_classifier(name):
    if name == "tfidf":
        return joblib.load(TFIDF_MODEL_PATH)
    if name == "mlp":
        from src.ticket_models import load_mlp
        limit_torch_threads()
        return load_mlp(MLP_MODEL_PATH)
    raise ValueError(f"Unknown classifier {name!r}; expected 'tfidf' or 'mlp'")


def classify_ticket(text, classifier=None):
    """Return (category, confidence) for a ticket message using the selected trained classifier."""
    if not isinstance(text, str) or not preprocess(text):
        return UNKNOWN_CATEGORY, 0.0
    name = classifier or SELECTED_CLASSIFIER
    model = load_classifier(name)
    if name == "tfidf":
        proba = model.predict_proba([text])[0]
        classes = model.classes_
    else:
        proba = model.predict_proba(embed_texts([text]))[0]
        classes = model.classes
    best = int(np.argmax(proba))
    return str(classes[best]), float(min(max(proba[best], 0.0), 1.0))
