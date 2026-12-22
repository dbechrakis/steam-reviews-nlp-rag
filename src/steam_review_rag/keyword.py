"""BM25 keyword search over the reviews, as a baseline for the semantic retriever."""

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


class BM25:
    """Okapi BM25 with the usual constants. A token is any run of letters or digits, in lower case."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.vectorizer = CountVectorizer(token_pattern=r"(?u)[^\W_]+")
        counts = self.vectorizer.fit_transform(texts).tocoo()
        length = np.bincount(counts.row, counts.data, minlength=len(texts))
        found_in = np.bincount(counts.col, minlength=counts.shape[1])
        idf = np.log1p((len(texts) - found_in + 0.5) / (found_in + 0.5))
        penalty = k1 * (1 - b + b * length / length.mean())
        weights = idf[counts.col] * counts.data * (k1 + 1) / (counts.data + penalty[counts.row])
        self.weights = sparse.csc_matrix((weights, (counts.row, counts.col)), shape=counts.shape)

    def scores(self, question: str) -> np.ndarray:
        return self.weights @ self.vectorizer.transform([question]).toarray()[0]

    def search(self, question: str, k: int) -> list[int]:
        """Row numbers of the best ``k`` texts, best first. Texts without any shared word are left out."""
        scores = self.scores(question)
        order = np.argsort(-scores, kind="stable")[:k]
        return [int(i) for i in order if scores[i] > 0]


def reciprocal_rank_fusion(rankings: list[list], k: int, constant: int = 60) -> list:
    """Merge rankings by summing 1 / (constant + rank), the standard way to combine unlike scores."""
    totals: dict = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            totals[item] = totals.get(item, 0.0) + 1 / (constant + rank)
    return sorted(totals, key=lambda item: -totals[item])[:k]
