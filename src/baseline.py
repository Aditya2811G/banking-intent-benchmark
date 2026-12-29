"""Approach 1: TF-IDF + Logistic Regression."""
import os
import platform
import time
import warnings

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from src.data_loader import load_splits
from src.metrics import save_run


# Newer scikit-learn renames C to alpha=1/C; C still works and also runs on Colab's version.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


def _model(C: float, seed: int):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=C, max_iter=2000, random_state=seed),
    )


def run(cfg: dict) -> None:
    train, val, test, labels = load_splits(cfg)

    # Choose C on the validation set. The test set is not touched here.
    scores = {}
    for C in cfg["baseline"]["C_grid"]:
        model = _model(C, cfg["seed"]).fit(train["text"], train["label"])
        scores[C] = f1_score(val["label"], model.predict(val["text"]), average="macro")
        print(f"C={C}: validation macro-F1 = {scores[C]:.4f}")
    best = max(scores, key=scores.get)
    model = _model(best, cfg["seed"]).fit(train["text"], train["label"])

    model.predict(test["text"].head(20))  # warm-up
    rows = []
    for i, (text, gold) in enumerate(zip(test["text"], test["category"])):
        start = time.perf_counter()
        pred = model.predict([text])[0]
        rows.append((i, gold, labels[pred], (time.perf_counter() - start) * 1000))

    save_run("baseline", pd.DataFrame(rows, columns=["test_row", "gold", "pred", "latency_ms"]), {
        "label": "TF-IDF + Logistic Regression",
        "approach": "baseline",
        "model_id": "scikit-learn",
        "settings": {"C": best, "ngram_range": [1, 2]},
        "validation_macro_f1": scores[best],
        "hardware": f"CPU, {os.cpu_count()} cores ({platform.system()})",
        "price_key": "cpu",
    })
