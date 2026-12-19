"""Baseline: TF-IDF word/bigram features + logistic regression.

Every fancier model has to beat this. If a transformer only adds a point or
two over a model that trains in one second, that is worth knowing.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


class TfidfBaseline:
    name = "tfidf_logreg"

    def __init__(self, C: float = 4.0, seed: int = 13):
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            # class_weight="balanced": negatives are the rarest class
            LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed),
        )
        self.train_seconds = 0.0

    def fit(self, texts, labels):
        t0 = time.perf_counter()
        self.pipe.fit(texts, labels)
        self.train_seconds = time.perf_counter() - t0
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.pipe.predict_proba(texts)
