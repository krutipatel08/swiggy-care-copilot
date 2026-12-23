"""Run Part C end to end: text statistics, both ticket classifiers, comparison and report.

Usage: python -m src.run_part_c
"""

import hashlib
import os
import re
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.text import (MLP_MODEL_PATH, TFIDF_MODEL_PATH, classify_ticket, clean_text, content_tokens, embed_texts,
                      lemmatize_token, load_classifier, preprocess, preprocess_lemma, tfidf_breakdown,
                      tfidf_manual)
from src.text_report import build_text_report
from src.ticket_models import (CATEGORIES, TICKETS_PATH, build_mlp, build_tfidf_pipeline, encode_labels,
                               evaluate_predictions, load_tickets, predict_logits, save_mlp, split_tickets,
                               train_mlp, training_cv_macro_f1)

REPORT_PATH = os.path.join("docs", "text_report.md")
TEXT_MODULE_PATH = os.path.join("src", "text.py")
SELECTION_MARGIN = 0.01
LATENCY_SAMPLE = 50


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pick_examples(tickets):
    """One actual ticket for each kind of noise, taken in file order without repeats."""
    rules = [("contains a URL", lambda t: re.search(r"https?://", t)),
             ("contains a @mention and #hashtag", lambda t: "@" in t and "#worstservice" in t),
             ("contains an order reference", lambda t: re.search(r"#ORD\d+", t)),
             ("all upper case", lambda t: t.isupper()),
             ("capitalised with !!!", lambda t: t.endswith("!!!"))]
    rows, used = [], set()
    for label, test in rules:
        for idx, text in tickets["ticket_text"].items():
            if idx not in used and test(text):
                used.add(idx)
                rows.append({"ticket_id": tickets.loc[idx, "ticket_id"], "noise": label, "original": text,
                             "clean_text": " ".join(clean_text(text)), "preprocess": " ".join(preprocess(text))})
                break
    return pd.DataFrame(rows)


def stem_lemma_differences(tickets, top=3):
    counts = Counter(t for text in tickets["ticket_text"] for t in content_tokens(text))
    rows = []
    for word, freq in counts.most_common():
        stem = preprocess(word)[0]
        lemma = lemmatize_token(word)
        if stem != lemma:
            rows.append({"word": word, "corpus_frequency": freq, "stem": stem, "lemma": lemma})
        if len(rows) == top:
            break
    return pd.DataFrame(rows)


def matrix_stats(matrix):
    total = matrix.shape[0] * matrix.shape[1]
    return {"rows": matrix.shape[0], "columns": matrix.shape[1], "nonzero": int(matrix.nnz),
            "zero_pct": 100 * (1 - matrix.nnz / total)}


def text_statistics(tickets):
    texts = tickets["ticket_text"].tolist()
    bow, tfidf = CountVectorizer(analyzer=preprocess), TfidfVectorizer(analyzer=preprocess)
    bow_matrix, tfidf_matrix = bow.fit_transform(texts), tfidf.fit_transform(texts)
    return {"bow": {"vocabulary": len(bow.vocabulary_), **matrix_stats(bow_matrix)},
            "tfidf": {"vocabulary": len(tfidf.vocabulary_), **matrix_stats(tfidf_matrix)}}


def manual_tfidf_example(tickets, term="refund"):
    corpus = [preprocess(t) for t in tickets["ticket_text"]]
    index = next(i for i, (tokens, cat) in enumerate(zip(corpus, tickets["category"]))
                 if term in tokens and cat == "refund_status")
    parts = tfidf_breakdown(corpus, index, term)
    top = pd.DataFrame([{"term": t, **{k: v for k, v in tfidf_breakdown(corpus, index, t).items()
                                       if k in ("count", "tf", "document_frequency", "idf", "tfidf")}}
                        for t in dict.fromkeys(corpus[index])]).sort_values("tfidf", ascending=False).head(5)
    return {"index": index, "ticket_id": tickets.loc[index, "ticket_id"], "text": tickets.loc[index, "ticket_text"],
            "tokens": corpus[index], "term": term, "parts": parts, "function_value": tfidf_manual(corpus, index, term),
            "top_terms": top.set_index("term")}


def technique_comparison(train):
    rows = {}
    for name, analyzer in (("Porter stemming", preprocess), ("WordNet lemmatization", preprocess_lemma),
                           ("No normalization", content_tokens)):
        mean, std = training_cv_macro_f1(build_tfidf_pipeline(analyzer), train["ticket_text"], train["category"])
        vocab = len({t for text in train["ticket_text"] for t in analyzer(text)})
        rows[name] = {"training_vocabulary": vocab, "cv_macro_f1_mean": mean, "cv_macro_f1_std": std}
    return pd.DataFrame(rows).T


def error_table(test, predictions):
    rows = []
    for name, predicted in predictions.items():
        for (idx, row), pred in zip(test.iterrows(), predicted):
            if pred != row["category"]:
                rows.append({"index": idx, "ticket_id": row["ticket_id"], "text": row["ticket_text"],
                             "actual": row["category"], "predicted": pred, "classifier": name})
    return pd.DataFrame(rows)


def timed_latency(classifier, texts):
    classify_ticket(texts[0], classifier=classifier)
    start = time.perf_counter()
    for text in texts:
        classify_ticket(text, classifier=classifier)
    return 1000 * (time.perf_counter() - start) / len(texts)


def write_selected_classifier(name, path=TEXT_MODULE_PATH):
    with open(path, encoding="utf-8") as f:
        source = f.read()
    updated = re.sub(r'^SELECTED_CLASSIFIER = .*$', f'SELECTED_CLASSIFIER = "{name}"', source, flags=re.M)
    with open(path, "w", encoding="utf-8") as f:
        f.write(updated)


def select_classifier(tfidf_f1, mlp_f1):
    """Embedding MLP only when it beats TF-IDF by at least SELECTION_MARGIN macro-F1; otherwise the lighter TF-IDF."""
    return "mlp" if mlp_f1 - tfidf_f1 >= SELECTION_MARGIN else "tfidf"


def main():
    raw_hash = file_hash(TICKETS_PATH)
    tickets = load_tickets()
    train, test = split_tickets(tickets)

    start = time.perf_counter()
    pipeline = build_tfidf_pipeline().fit(train["ticket_text"], train["category"])
    tfidf_train_seconds = time.perf_counter() - start
    joblib.dump(pipeline, TFIDF_MODEL_PATH)
    tfidf_pred = pipeline.predict(test["ticket_text"])
    tfidf_eval = evaluate_predictions(test["category"], tfidf_pred)
    cv_mean, cv_std = training_cv_macro_f1(build_tfidf_pipeline(), train["ticket_text"], train["category"])

    start = time.perf_counter()
    X_train, X_test = embed_texts(train["ticket_text"].tolist()), embed_texts(test["ticket_text"].tolist())
    embedding_seconds = time.perf_counter() - start
    model = build_mlp()
    start = time.perf_counter()
    history = train_mlp(model, X_train, encode_labels(train["category"]))
    mlp_train_seconds = time.perf_counter() - start
    save_mlp(model, history, MLP_MODEL_PATH)
    mlp_pred = [CATEGORIES[i] for i in predict_logits(model, X_test).argmax(dim=1).tolist()]
    mlp_eval = evaluate_predictions(test["category"], mlp_pred)
    mlp_train_pred = [CATEGORIES[i] for i in predict_logits(model, X_train).argmax(dim=1).tolist()]
    mlp_train_eval = evaluate_predictions(train["category"], mlp_train_pred)
    tfidf_train_eval = evaluate_predictions(train["category"], pipeline.predict(train["ticket_text"]))

    selected = select_classifier(tfidf_eval["macro_f1"], mlp_eval["macro_f1"])
    write_selected_classifier(selected)

    sample = test["ticket_text"].tolist()[:LATENCY_SAMPLE]
    load_classifier("tfidf"), load_classifier("mlp")
    latency = {"tfidf": timed_latency("tfidf", sample), "mlp": timed_latency("mlp", sample)}
    sizes = {"tfidf": os.path.getsize(TFIDF_MODEL_PATH), "mlp": os.path.getsize(MLP_MODEL_PATH)}

    errors = error_table(test, {"TF-IDF + LR": tfidf_pred, "Embeddings + MLP": mlp_pred})
    train_texts = {tuple(preprocess(t)) for t in train["ticket_text"]}
    duplicate_share = np.mean([tuple(preprocess(t)) in train_texts for t in test["ticket_text"]])

    results = {
        "examples": pick_examples(tickets), "differences": stem_lemma_differences(tickets),
        "techniques": technique_comparison(train), "stats": text_statistics(tickets),
        "manual": manual_tfidf_example(tickets), "distribution": tickets["category"].value_counts().reindex(CATEGORIES),
        "split": pd.DataFrame({"train": train["category"].value_counts(), "test": test["category"].value_counts()})
        .reindex(CATEGORIES), "tfidf_eval": tfidf_eval, "tfidf_train_eval": tfidf_train_eval,
        "tfidf_cv": (cv_mean, cv_std), "mlp_eval": mlp_eval, "mlp_train_eval": mlp_train_eval,
        "history": history, "mlp_model": model, "selected": selected, "errors": errors,
        "train": train, "test": test, "tfidf_pipeline": pipeline, "duplicate_share": duplicate_share,
        "timing": {"tfidf_train": tfidf_train_seconds, "embedding": embedding_seconds, "mlp_train": mlp_train_seconds},
        "latency": latency, "sizes": sizes, "embedding_shape": X_train.shape,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(build_text_report(results))
    if file_hash(TICKETS_PATH) != raw_hash:
        raise RuntimeError("tickets.csv was modified")
    return results


if __name__ == "__main__":
    main()
