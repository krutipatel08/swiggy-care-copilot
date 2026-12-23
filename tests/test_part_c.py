import math
import os
import re
import subprocess

import joblib
import numpy as np
import pytest
import torch

from src.run_part_c import select_classifier
from src.text import (EMBEDDING_DIM, MLP_MODEL_PATH, SELECTED_CLASSIFIER, TFIDF_MODEL_PATH, classify_ticket,
                      clean_text, embed_texts, get_embedder, light_clean, load_classifier, preprocess,
                      tfidf_breakdown, tfidf_manual)
from src.ticket_models import (CATEGORIES, TicketMLP, build_mlp, encode_labels, evaluate_predictions, load_mlp,
                               load_tickets, predict_logits, split_tickets, train_mlp)


@pytest.fixture(scope="module")
def tickets():
    return load_tickets()


@pytest.fixture(scope="module")
def split(tickets):
    return split_tickets(tickets)


@pytest.fixture(scope="module")
def tfidf_pipeline():
    return joblib.load(TFIDF_MODEL_PATH)


@pytest.fixture(scope="module")
def mlp():
    return load_mlp(MLP_MODEL_PATH)


def test_clean_text_removes_noise_from_all_tickets(tickets):
    assert len(tickets) == 900
    for text in tickets["ticket_text"]:
        for token in clean_text(text):
            assert token == token.lower()
            assert re.fullmatch(r"[a-z]+", token), token
            assert not token.startswith(("http", "www"))


def test_clean_text_specific_removals():
    text = "Check https://help.example.com/t/1234 @support #worstservice order #ORD003456 and 45 items, now!!"
    assert clean_text(text) == ["check", "order", "and", "items", "now"]
    assert clean_text("see www.example.com ORD000266 done") == ["see", "done"]


def test_preprocess_removes_stop_words_and_stems():
    tokens = preprocess("The deliveries were delayed and the refund is pending")
    assert "the" not in tokens and "and" not in tokens
    assert "delay" in tokens and "refund" in tokens
    assert all(len(t) > 1 for t in tokens)


def test_manual_tfidf_arithmetic():
    corpus = [["a", "b", "a"], ["b", "c"], ["c"]]
    assert tfidf_manual(corpus, 0, "a") == pytest.approx((2 / 3) * math.log(3 / 1), abs=1e-4)
    assert tfidf_manual(corpus, 0, "b") == pytest.approx((1 / 3) * math.log(3 / 2), abs=1e-4)
    assert tfidf_manual(corpus, 0, "missing") == 0.0
    assert tfidf_manual(["x y x", "y"], 0, "x") == pytest.approx((2 / 3) * math.log(2), abs=1e-4)


def test_manual_tfidf_on_real_ticket(tickets):
    corpus = [preprocess(t) for t in tickets["ticket_text"]]
    index = next(i for i, tokens in enumerate(corpus) if "refund" in tokens)
    parts = tfidf_breakdown(corpus, index, "refund")
    df = sum("refund" in tokens for tokens in corpus)
    assert parts["document_frequency"] == df
    expected = (corpus[index].count("refund") / len(corpus[index])) * math.log(900 / df)
    assert tfidf_manual(corpus, index, "refund") == pytest.approx(expected, abs=1e-4)
    assert round(parts["tf"] * parts["idf"], 4) == round(tfidf_manual(corpus, index, "refund"), 4)


def test_category_counts(tickets):
    counts = tickets["category"].value_counts()
    assert set(counts.index) == set(CATEGORIES)
    assert (counts == 150).all() and counts.sum() == 900


def test_split_is_reproducible_and_stratified(tickets, split):
    train, test = split
    again_train, again_test = split_tickets(tickets)
    assert list(train.index) == list(again_train.index) and list(test.index) == list(again_test.index)
    assert (len(train), len(test)) == (720, 180)
    assert (test["category"].value_counts() == 30).all()
    assert (train["category"].value_counts() == 120).all()
    assert set(train.index).isdisjoint(test.index)


def test_vectorizer_fitted_on_training_data_only(split, tfidf_pipeline):
    from sklearn.feature_extraction.text import TfidfVectorizer
    train, test = split
    fitted = tfidf_pipeline.named_steps["tfidf"]
    train_vocab = {t for text in train["ticket_text"] for t in preprocess(text)}
    assert set(fitted.vocabulary_) == train_vocab
    refit_train = TfidfVectorizer(analyzer=preprocess).fit(train["ticket_text"])
    refit_all = TfidfVectorizer(analyzer=preprocess).fit(list(train["ticket_text"]) + list(test["ticket_text"]))
    shared = sorted(set(fitted.vocabulary_) & set(refit_all.vocabulary_))
    saved_idf = np.array([fitted.idf_[fitted.vocabulary_[t]] for t in shared])
    train_idf = np.array([refit_train.idf_[refit_train.vocabulary_[t]] for t in shared])
    all_idf = np.array([refit_all.idf_[refit_all.vocabulary_[t]] for t in shared])
    np.testing.assert_allclose(saved_idf, train_idf)
    assert not np.allclose(saved_idf, all_idf)


def test_embeddings_have_384_dimensions(tickets):
    vectors = embed_texts(tickets["ticket_text"].head(20).tolist())
    assert vectors.shape == (20, EMBEDDING_DIM) == (20, 384)
    assert get_embedder() is get_embedder()


def test_light_clean_keeps_word_forms():
    cleaned = light_clean("The Orders were DELIVERED late! https://x.io @me #tag ORD000266")
    assert cleaned == "the orders were delivered late!"


def test_model_artifacts_load(tfidf_pipeline, mlp):
    assert hasattr(tfidf_pipeline, "predict_proba")
    assert mlp.classes == CATEGORIES
    assert mlp.metadata["config"]["input_dim"] == 384
    assert not mlp.model.training


def test_tfidf_macro_f1_requirement(split, tfidf_pipeline):
    _, test = split
    result = evaluate_predictions(test["category"], tfidf_pipeline.predict(test["ticket_text"]))
    assert result["macro_f1"] >= 0.85


def test_confusion_matrices_have_correct_class_counts(split, tfidf_pipeline, mlp):
    _, test = split
    tfidf_pred = tfidf_pipeline.predict(test["ticket_text"])
    mlp_pred = mlp.predict(embed_texts(test["ticket_text"].tolist()))
    for pred in (tfidf_pred, mlp_pred):
        matrix = evaluate_predictions(test["category"], pred)["confusion"]
        assert matrix.shape == (6, 6)
        assert (matrix.sum(axis=1) == 30).all()
        assert matrix.to_numpy().sum() == 180
        assert [c.replace("actual: ", "") for c in matrix.index] == CATEGORIES


def test_mlp_checkpoint_records_training(mlp):
    training = mlp.metadata["training"]
    assert training["epochs"] >= 100
    assert len(training["loss_history"]) >= 10
    assert training["learning_rate"] > 0 and training["weight_decay"] > 0
    assert mlp.metadata["class_to_index"] == {c: i for i, c in enumerate(CATEGORIES)}
    layers = [m for m in mlp.model.modules() if isinstance(m, torch.nn.Linear)]
    assert len(layers) >= 2 and layers[0].in_features == 384 and layers[-1].out_features == 6


def test_mlp_training_and_evaluation_modes():
    model = build_mlp()
    modes = []
    model.register_forward_hook(lambda module, inputs, output: modes.append(module.training))
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 384)).astype(np.float32)
    y = encode_labels([CATEGORIES[i % 6] for i in range(64)])
    history = train_mlp(model, X, y, {"epochs": 3, "log_every": 1})
    assert len(history) == 3 and set(modes) == {True}
    before = [p.detach().clone() for p in model.parameters()]
    modes.clear()
    logits = predict_logits(model, X)
    assert modes and set(modes) == {False}
    assert not logits.requires_grad and logits.shape == (64, 6)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert isinstance(model, TicketMLP)


def test_training_is_reproducible():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 384)).astype(np.float32)
    y = encode_labels([CATEGORIES[i % 6] for i in range(40)])
    first, second = build_mlp(), build_mlp()
    h1 = train_mlp(first, X, y, {"epochs": 2, "log_every": 1})
    h2 = train_mlp(second, X, y, {"epochs": 2, "log_every": 1})
    assert h1 == h2


@pytest.mark.parametrize("name", ["tfidf", "mlp"])
def test_classify_ticket_returns_valid_output(name, tickets):
    for text in tickets["ticket_text"].head(15):
        category, confidence = classify_ticket(text, classifier=name)
        assert category in CATEGORIES
        assert 0.0 <= confidence <= 1.0


@pytest.mark.parametrize("name", ["tfidf", "mlp"])
def test_late_delivery_example(name):
    assert classify_ticket("my order has not arrived and it is late", classifier=name)[0] == "late_delivery"
    assert classify_ticket("my order has not arrived and it is late")[0] == "late_delivery"


@pytest.mark.parametrize("text", ["", "   \n\t", None, 42, "https://help.example.com/t/1234", "the is and"])
def test_classify_ticket_handles_unusable_input(text):
    assert classify_ticket(text) == ("unknown", 0.0)


def test_classifiers_are_loaded_once():
    assert load_classifier("tfidf") is load_classifier("tfidf")
    assert load_classifier("mlp") is load_classifier("mlp")
    assert load_classifier() is load_classifier(SELECTED_CLASSIFIER)


def test_selected_classifier_follows_rule(split, tfidf_pipeline, mlp):
    _, test = split
    tfidf_f1 = evaluate_predictions(test["category"], tfidf_pipeline.predict(test["ticket_text"]))["macro_f1"]
    mlp_f1 = evaluate_predictions(test["category"], mlp.predict(embed_texts(test["ticket_text"].tolist())))["macro_f1"]
    assert SELECTED_CLASSIFIER == select_classifier(tfidf_f1, mlp_f1)
    with open(os.path.join("docs", "text_report.md"), encoding="utf-8") as f:
        report = f.read()
    assert f"{tfidf_f1:.4f}" in report and f"{mlp_f1:.4f}" in report


def test_tickets_csv_unchanged_versus_git():
    path = "data/raw/tickets.csv"
    try:
        committed = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history not available")
    with open(path, "rb") as f:
        assert f.read() == committed
