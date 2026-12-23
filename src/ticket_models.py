"""Ticket classifiers: TF-IDF + logistic regression and sentence embeddings + PyTorch MLP."""

import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import read_tickets
from src.text import EMBEDDING_DIM, EMBEDDING_MODEL, limit_torch_threads, preprocess

TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
CATEGORIES = ["late_delivery", "wrong_or_missing_item", "payment_failure", "refund_status", "food_quality",
              "app_or_account"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CATEGORIES)}
RANDOM_STATE = 42
TEST_SIZE = 0.2
MLP_CONFIG = {"input_dim": EMBEDDING_DIM, "hidden_dim": 128, "n_classes": len(CATEGORIES), "dropout": 0.3}
MLP_TRAINING = {"optimizer": "Adam", "learning_rate": 1e-3, "weight_decay": 1e-4, "epochs": 150,
                "batch_size": 32, "seed": RANDOM_STATE, "log_every": 10}


def load_tickets(path=TICKETS_PATH):
    return read_tickets(path)


def split_tickets(tickets):
    """Stratified 80:20 split on category with random_state=42; used by both classifiers."""
    return train_test_split(tickets, test_size=TEST_SIZE, stratify=tickets["category"], random_state=RANDOM_STATE)


def build_tfidf_pipeline(analyzer=preprocess, C=1.0):
    """Preprocessing, TF-IDF and logistic regression in one pipeline taking raw ticket text."""
    return Pipeline([("tfidf", TfidfVectorizer(analyzer=analyzer)),
                     ("clf", LogisticRegression(C=C, max_iter=1000, random_state=RANDOM_STATE))])


def training_cv_macro_f1(pipeline, texts, labels, folds=5):
    """Macro-F1 from stratified cross-validation inside the training set only."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipeline, texts, labels, cv=cv, scoring="f1_macro")
    return scores.mean(), scores.std()


def evaluate_predictions(y_true, y_pred):
    """Accuracy, macro-F1, per-category precision, recall and F1, and a labeled 6x6 confusion matrix."""
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=CATEGORIES,
                                                                     zero_division=0)
    per_class = pd.DataFrame({"precision": precision, "recall": recall, "f1": f1, "support": support},
                             index=CATEGORIES)
    matrix = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CATEGORIES),
                          index=[f"actual: {c}" for c in CATEGORIES],
                          columns=[f"pred: {c}" for c in CATEGORIES])
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=CATEGORIES, average="macro"),
            "per_class": per_class, "confusion": matrix}


def set_seed(seed=RANDOM_STATE):
    limit_torch_threads()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TicketMLP(nn.Module):
    """384 -> hidden -> ReLU -> dropout -> 6 raw logits."""

    def __init__(self, input_dim, hidden_dim, n_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, n_classes))

    def forward(self, x):
        return self.net(x)


def build_mlp(config=None):
    set_seed()
    return TicketMLP(**(config or MLP_CONFIG))


def encode_labels(categories):
    return torch.tensor([CLASS_TO_INDEX[c] for c in categories], dtype=torch.long)


def train_mlp(model, X, y, settings=None):
    """Mini-batch training with CrossEntropyLoss on raw logits; returns [(epoch, mean loss)] every log_every epochs."""
    s = {**MLP_TRAINING, **(settings or {})}
    set_seed(s["seed"])
    X, y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    loader = DataLoader(TensorDataset(X, y), batch_size=s["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(s["seed"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=s["learning_rate"], weight_decay=s["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        if epoch % s["log_every"] == 0:
            history.append((epoch, total / len(X)))
    return history


def predict_logits(model, X):
    """Evaluation-mode forward pass without gradients or parameter updates."""
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(X, dtype=torch.float32))


class LoadedMLP:
    """Inference wrapper holding the network, class names and the training metadata."""

    def __init__(self, model, classes, metadata):
        self.model, self.classes, self.metadata = model, list(classes), metadata

    def predict_proba(self, embeddings):
        return torch.softmax(predict_logits(self.model, embeddings), dim=1).numpy()

    def predict(self, embeddings):
        return [self.classes[i] for i in self.predict_proba(embeddings).argmax(axis=1)]


def save_mlp(model, history, path, settings=None):
    """Save weights, network configuration, class mapping and training settings in one checkpoint."""
    torch.save({"state_dict": model.state_dict(), "config": dict(MLP_CONFIG), "classes": list(CATEGORIES),
                "class_to_index": dict(CLASS_TO_INDEX), "embedding_model": EMBEDDING_MODEL,
                "training": {**MLP_TRAINING, **(settings or {}), "loss_history": [list(h) for h in history]}}, path)


def load_mlp(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TicketMLP(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return LoadedMLP(model, checkpoint["classes"], {k: checkpoint[k] for k in ("config", "class_to_index",
                                                                              "embedding_model", "training")})
