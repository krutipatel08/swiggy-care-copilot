"""Builds docs/text_report.md from the computed Part C results."""

import re
from collections import Counter

import pandas as pd

from src.reports import to_markdown_table
from src.text import EMBEDDING_MODEL, preprocess
from src.ticket_models import CATEGORIES, MLP_CONFIG, MLP_TRAINING

CLASSIFIER_NAMES = {"tfidf": "TF-IDF + Logistic Regression", "mlp": "Sentence embeddings + PyTorch MLP"}
MACRO_F1_TARGET = 0.85
CLASS_TERM_SHARE = 0.10
MAX_ERROR_TICKETS = 8


def escape(text):
    return str(text).replace("|", "\\|")


def pct(value):
    return f"{100 * value:.2f}%"


def examples_section(r):
    table = r["examples"].copy()
    for column in ("original", "clean_text", "preprocess"):
        table[column] = table[column].map(escape)
    differences = r["differences"].set_index("word")
    techniques = r["techniques"]
    best = techniques["cv_macro_f1_mean"].idxmax()
    return [
        "## 1. Text cleaning examples",
        "`clean_text` applies, in order: lowercase, URL removal, @mention removal, #hashtag removal, order-reference "
        "removal, punctuation removal, digit removal, then splits into tokens. `preprocess` reuses it, removes stop "
        "words (scikit-learn's English list) and single-character tokens, and applies Porter stemming. "
        "The five tickets below are actual rows of `data/raw/tickets.csv`.",
        to_markdown_table(table.set_index("ticket_id"), "ticket_id"),
        "## 2. Stemming versus lemmatization",
        "Three corpus words where the Porter stem and the WordNet lemma differ (verb lemma first, then noun lemma), "
        "taken as the most frequent such words:",
        to_markdown_table(differences, "word"),
        "Both techniques were compared with 5-fold stratified cross-validation inside the training split only "
        "(the test set was not used):",
        to_markdown_table(techniques, "technique"),
        f"The three options differ by less than the fold-to-fold standard deviation, so accuracy does not separate "
        f"them (highest mean: {best}). **Porter stemming is used.** Ticket routing needs a stable bag of topic "
        "words, not readable words. A stemmer maps inflections such as `delayed` and `delaying` to one feature "
        "without needing part-of-speech tags, and the stems never have to be shown to a customer. It is deterministic, "
        "fast and needs no corpus download at inference time, whereas the WordNet lemmatizer needs the WordNet data "
        "and lemmatizes best only when the part of speech is known, which short noisy tickets rarely provide. "
        "Aggressive stems such as the ones above are acceptable here because the classifier only needs consistent keys.",
    ]


def statistics_section(r):
    stats = r["stats"]
    table = pd.DataFrame({
        "Bag-of-Words": stats["bow"], "TF-IDF": stats["tfidf"]}).T
    table = table[["vocabulary", "rows", "columns", "nonzero", "zero_pct"]]
    manual = r["manual"]
    p = manual["parts"]
    top = manual["top_terms"]
    return [
        "## 3. Bag-of-Words and TF-IDF statistics",
        "Both matrices are built from the preprocessed text of all 900 tickets (`CountVectorizer` and "
        "`TfidfVectorizer` with `preprocess` as the analyzer). They describe the corpus only; the classifier's "
        "vectorizer is fitted on training tickets.",
        to_markdown_table(table, "matrix"),
        f"Both matrices have {stats['bow']['rows']} rows and {stats['bow']['columns']} columns. "
        f"{stats['bow']['zero_pct']:.2f}% of the cells are zero, so the matrices are sparse.",
        "## 4. Manual TF-IDF calculation",
        "Formulas from the assessment: TF = count of the term in the document / total terms in the document; "
        "IDF = ln(total documents / documents containing the term); TF-IDF = TF x IDF. No smoothing and no "
        "normalization, unlike scikit-learn's `TfidfVectorizer`.",
        f"Selected ticket {manual['ticket_id']} (corpus position {manual['index']}): \"{escape(manual['text'])}\"",
        f"Preprocessed tokens: `{' '.join(manual['tokens'])}`",
        f"- Term: `{manual['term']}`\n"
        f"- Term frequency: {p['count']} / {p['doc_length']} = {p['tf']:.4f}\n"
        f"- Document frequency: {p['document_frequency']} of {p['n_documents']} documents\n"
        f"- IDF: ln({p['n_documents']} / {p['document_frequency']}) = {p['idf']:.4f}\n"
        f"- TF-IDF: {p['tf']:.4f} x {p['idf']:.4f} = {p['tf'] * p['idf']:.4f}\n"
        f"- `tfidf_manual(...)` returns {manual['function_value']:.4f}",
        "Five highest-scoring terms in this ticket:",
        to_markdown_table(top, "term"),
    ]


def distribution_section(r):
    dist = r["distribution"].to_frame("tickets")
    split = r["split"]
    return [
        "## 5. Class distribution",
        to_markdown_table(dist, "category"),
        f"Total: {int(dist['tickets'].sum())} tickets, "
        + (f"{int(dist['tickets'].min())} per category. " if dist["tickets"].nunique() == 1 else
           f"{int(dist['tickets'].min())} to {int(dist['tickets'].max())} per category. ")
        + ("The classes are perfectly balanced, so accuracy and macro-F1 are directly comparable here."
           if dist["tickets"].nunique() == 1 else "The classes are imbalanced, so macro-F1 is the main metric."),
        "Stratified 80:20 split on `category`, `random_state=42`, shared by both classifiers:",
        to_markdown_table(split, "category"),
        f"Training {int(split['train'].sum())} tickets, test {int(split['test'].sum())} tickets.",
    ]


def evaluation_tables(evaluation):
    summary = pd.DataFrame({"value": {"accuracy": evaluation["accuracy"], "macro_f1": evaluation["macro_f1"]}})
    return [to_markdown_table(summary, "metric"), to_markdown_table(evaluation["per_class"], "category"),
            "Confusion matrix (rows actual, columns predicted):", to_markdown_table(evaluation["confusion"], "")]


def tfidf_section(r):
    ev = r["tfidf_eval"]
    cv_mean, cv_std = r["tfidf_cv"]
    met = ev["macro_f1"] >= MACRO_F1_TARGET
    return [
        "## 6. Classifier 1: TF-IDF and logistic regression",
        "A single scikit-learn pipeline takes raw text: `preprocess` analyzer, `TfidfVectorizer`, "
        "`LogisticRegression(C=1.0, max_iter=1000, random_state=42)`. The vectorizer is fitted on the 720 training "
        "tickets only. Saved as `models/ticket_tfidf_v1.pkl`.",
        *evaluation_tables(ev),
        f"Macro-F1 on the test set is {ev['macro_f1']:.4f}, "
        + (f"which meets the {MACRO_F1_TARGET} requirement. No tuning was needed." if met
           else f"below the {MACRO_F1_TARGET} requirement."),
        f"Training-only 5-fold CV macro-F1 is {cv_mean:.4f} (std {cv_std:.4f}); accuracy on the training tickets is "
        f"{r['tfidf_train_eval']['accuracy']:.4f}.",
    ]


def mlp_section(r):
    ev, train_ev = r["mlp_eval"], r["mlp_train_eval"]
    history = pd.DataFrame(r["history"], columns=["epoch", "training_loss"]).set_index("epoch")
    t = MLP_TRAINING
    gap = train_ev["accuracy"] - ev["accuracy"]
    size = "small" if gap <= 0.03 else ("moderate" if gap <= 0.10 else "large")
    first, last = history["training_loss"].iloc[0], history["training_loss"].iloc[-1]
    monotonic = bool(history["training_loss"].is_monotonic_decreasing)
    return [
        "## 7. Classifier 2: sentence embeddings and PyTorch MLP",
        f"Embeddings come from `{EMBEDDING_MODEL}` (CPU), computed from lightly cleaned text (lowercase, URLs, "
        "mentions, hashtags and order references removed; no stemming, lemmatization or stop-word removal). "
        f"All {r['embedding_shape'][0]} training embeddings have shape {r['embedding_shape']}; every vector has "
        f"exactly {MLP_CONFIG['input_dim']} dimensions (checked in `embed_texts`).",
        f"Architecture:\n\n```\n{r['mlp_model']}\n```",
        f"- Input: {MLP_CONFIG['input_dim']}; hidden layer: {MLP_CONFIG['hidden_dim']} units with ReLU; "
        f"output: {MLP_CONFIG['n_classes']} raw logits.\n"
        f"- Loss: `CrossEntropyLoss` on raw logits with integer class indices (class order: {', '.join(CATEGORIES)}).\n"
        f"- Optimizer: {t['optimizer']}, learning rate {t['learning_rate']} (the common default for Adam on small "
        "networks, not tuned).\n"
        f"- Regularization: dropout {MLP_CONFIG['dropout']} after the hidden layer and weight decay {t['weight_decay']}.\n"
        f"- Epochs: {t['epochs']}; mini-batch size {t['batch_size']}; seed {t['seed']} for Python, NumPy, PyTorch and the "
        "data loader.\n"
        "- Each step clears gradients, runs the forward pass, computes the loss, runs the backward pass and updates "
        "the optimizer. Evaluation uses `model.eval()` and `torch.no_grad()` with no parameter updates.",
        "Mean training loss per epoch, recorded every 10 epochs (dropout is active while training):",
        to_markdown_table(history, "epoch"),
        "Test-set results (180 tickets):",
        *evaluation_tables(ev),
        "### Overfitting check",
        f"Training loss falls from {first:.4f} at epoch {int(history.index[0])} to {last:.4f} at epoch "
        f"{int(history.index[-1])}" + (" without increases between logged epochs. " if monotonic else
                                      ", with small increases between some logged epochs. ")
        + f"Accuracy in evaluation mode is {train_ev['accuracy']:.4f} on the training tickets and "
        f"{ev['accuracy']:.4f} on the test tickets, a gap of {gap:.4f} ({size}). "
        + ("The network fits the training set almost perfectly, but test performance stays close, so there is no "
           "strong sign of harmful overfitting. " if size == "small" else
           "The gap indicates some overfitting. ")
        + "The test set is only 180 tickets, so a gap of a few tickets is within noise. No validation curve was "
        "tracked, so the epoch count was not tuned.",
        "Saved as `models/ticket_mlp_v1.pt` with weights, network configuration, class mapping, embedding model "
        "name and training settings.",
    ]


def comparison_table(r):
    rows = {}
    ev = {"tfidf": r["tfidf_eval"], "mlp": r["mlp_eval"]}
    rows["Accuracy"] = {k: ev[k]["accuracy"] for k in ev}
    rows["Macro-F1"] = {k: ev[k]["macro_f1"] for k in ev}
    for category in CATEGORIES:
        rows[f"F1: {category}"] = {k: ev[k]["per_class"].loc[category, "f1"] for k in ev}
    timing, latency, sizes = r["timing"], r["latency"], r["sizes"]
    rows["Training requirements"] = {
        "tfidf": f"CPU only, scikit-learn; fit takes {timing['tfidf_train']:.2f} s on 720 tickets; no pretrained model",
        "mlp": f"PyTorch, sentence-transformers and the pretrained {EMBEDDING_MODEL}; embedding 900 tickets takes "
               f"{timing['embedding']:.1f} s, training {MLP_TRAINING['epochs']} epochs takes {timing['mlp_train']:.1f} s on CPU"}
    rows["Inference requirements"] = {
        "tfidf": f"scikit-learn only; {latency['tfidf']:.2f} ms per ticket; artifact {sizes['tfidf'] / 1024:.0f} KB",
        "mlp": f"PyTorch plus the embedding model in memory; {latency['mlp']:.2f} ms per ticket; checkpoint "
               f"{sizes['mlp'] / 1024:.0f} KB plus the embedding model files"}
    table = pd.DataFrame(rows).T
    table.columns = [CLASSIFIER_NAMES[c] for c in table.columns]
    return table


def class_terms(r):
    train = r["train"]
    terms = {}
    for category in CATEGORIES:
        docs = [set(preprocess(t)) for t in train.loc[train["category"] == category, "ticket_text"]]
        counts = Counter(token for doc in docs for token in doc)
        terms[category] = {t for t, c in counts.items() if c / len(docs) >= CLASS_TERM_SHARE}
    return terms


def diagnose(row, r, terms):
    text, actual, predicted = row["text"], row["actual"], row["predicted"]
    match = re.search(r",\s*also\s+(.*)$", text, flags=re.I)
    if match:
        clause = match.group(1)
        clause_category = r["tfidf_pipeline"].predict([clause])[0]
        if clause_category == predicted:
            return (f"Multiple complaints in one message: the clause after \"also\" (\"{clause}\") is itself "
                    f"routed to {predicted}.")
        return (f"Multiple complaints in one message: the clause after \"also\" (\"{clause}\") adds a second "
                f"topic that pulls the prediction away from {actual}.")
    tokens = set(preprocess(text))
    if len(tokens) < 4:
        return f"Insufficient context: only {len(tokens)} content terms remain after preprocessing."
    overlap = sorted(t for t in tokens if t in terms[predicted] and t not in terms[actual])
    if overlap:
        return (f"Overlapping vocabulary: terms {', '.join(overlap)} are common in {predicted} tickets and "
                f"not in {actual} tickets.")
    shared = sorted(t for t in tokens if t in terms[predicted] and t in terms[actual])
    if shared:
        return f"Overlapping vocabulary: terms {', '.join(shared)} are common in both {actual} and {predicted}."
    return "Ambiguous wording: the message has no strong category-specific terms."


def errors_section(r):
    errors = r["errors"]
    if errors.empty:
        return ["## 9. Misclassification analysis", "Neither classifier made an error on the test set."]
    terms = class_terms(r)
    both = errors.groupby("ticket_id")["classifier"].nunique().sort_values(ascending=False, kind="stable")
    order = list(both.index)[:MAX_ERROR_TICKETS]
    blocks = []
    for ticket_id in order:
        rows = errors[errors["ticket_id"] == ticket_id]
        first = rows.iloc[0]
        lines = [f"**{ticket_id}**: \"{escape(first['text'])}\"", f"- Actual category: {first['actual']}"]
        for _, row in rows.iterrows():
            lines.append(f"- {row['classifier']} predicted {row['predicted']}. Likely cause: {diagnose(row, r, terms)}")
        blocks.append("\n".join(lines))
    counts = errors["classifier"].value_counts()
    return [
        "## 9. Misclassification analysis",
        "Errors on the 180 test tickets: " + ", ".join(f"{k}: {v}" for k, v in counts.items()) +
        f". {errors['ticket_id'].nunique()} distinct tickets were misclassified by at least one classifier; "
        f"up to {MAX_ERROR_TICKETS} are shown, tickets that both classifiers got wrong first. Causes are inferred "
        "from the ticket text and the training vocabulary and are likely explanations, not proof.",
        *blocks,
    ]


def selection_section(r):
    tf, ml = r["tfidf_eval"]["macro_f1"], r["mlp_eval"]["macro_f1"]
    selected = r["selected"]
    latency = r["latency"]
    errors = r["errors"]["classifier"].value_counts().to_dict()
    return [
        "## 10. Selected classifier",
        f"**Selected for Parts E and F: {CLASSIFIER_NAMES[selected]}.** Rule: the embedding MLP is chosen only if its "
        f"test macro-F1 beats TF-IDF by at least 0.01; otherwise the lighter TF-IDF model is kept. Macro-F1 is "
        f"{tf:.4f} for TF-IDF and {ml:.4f} for the MLP (difference {ml - tf:+.4f}). "
        + (f"The MLP made {errors.get('Embeddings + MLP', 0)} errors against {errors.get('TF-IDF + LR', 0)} for "
           "TF-IDF on the same 180 tickets. The gap is a few tickets on one split, so the advantage is modest and "
           f"not conclusive. The cost is PyTorch, the embedding model and {latency['mlp']:.1f} ms per ticket "
           f"against {latency['tfidf']:.2f} ms."
           if selected == "mlp" else
           "The gain from embeddings is too small to justify the heavier runtime."),
        "`classify_ticket(text)` in `src/text.py` loads the selected classifier once per process and returns "
        "`(category, confidence)`. Empty, non-string or content-free input returns `(\"unknown\", 0.0)`. "
        "`get_embedder()` returns one shared sentence-embedding model for Parts D and E.",
        "**Evaluation limitation.** The comparison and the selection use the same 180-ticket hold-out set, as the "
        "assessment requires, so the selected model's test score is slightly optimistic and is not an independent "
        "final estimate. The TF-IDF text-technique comparison used training-only cross-validation instead.",
    ]


def limitations_section(r):
    return [
        "## 11. Limitations",
        "- The tickets are synthetic and built from a small set of templates with added noise and distractor "
        f"clauses. {pct(r['duplicate_share'])} of the test tickets have exactly the same preprocessed tokens as a "
        "training ticket, so the scores are probably higher than they would be on real customer messages.",
        "- Each category has only 30 test tickets, so one error moves a per-category recall by about 3 points. "
        "Differences of one or two tickets between classifiers are not statistically meaningful.",
        "- The MLP was trained once with one seed. Variation across seeds was not measured.",
        "- Model selection used the hold-out test set (see section 10).",
        "- Messages with several complaints receive a single label; the classifiers cannot return more than one.",
        "- Stop-word removal also drops negations such as \"not\", which matters little for routing but would for "
        "sentiment.",
    ]


def build_text_report(r):
    comparison = comparison_table(r)
    sections = [["# Ticket Text Classification Report",
                 "Generated by `python -m src.run_part_c`. Every number below comes from that run. "
                 "`data/raw/tickets.csv` is read only."]]
    sections.append(examples_section(r))
    sections.append(statistics_section(r))
    sections.append(distribution_section(r))
    sections.append(tfidf_section(r))
    sections.append(mlp_section(r))
    sections.append(["## 8. Classifier comparison", to_markdown_table(comparison, "metric")])
    sections.append(errors_section(r))
    sections.append(selection_section(r))
    sections.append(limitations_section(r))
    return "\n\n".join("\n\n".join(s) for s in sections) + "\n"
