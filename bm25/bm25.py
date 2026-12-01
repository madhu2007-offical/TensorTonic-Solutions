import math
from collections import Counter
import numpy as np

def bm25_score(query_tokens: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """
    Returns a NumPy array with one score per document.
    """
    N = len(docs)
    if N == 0:
        return np.array([], dtype=np.float64)

    unique_query = list(dict.fromkeys(query_tokens))
    if not unique_query:
        return np.zeros(N, dtype=np.float64)

    doc_lengths = np.array([len(doc) for doc in docs], dtype=np.float64)
    avgdl = float(np.mean(doc_lengths))
    if avgdl == 0.0:
        return np.zeros(N, dtype=np.float64)

    # Build term frequency counters and compute document frequencies for query terms
    doc_counters = [Counter(doc) for doc in docs]
    df = {
        term: sum(1 for counter in doc_counters if term in counter)
        for term in unique_query
    }

    # Precompute natural-log IDF for each unique query term
    idf = {
        term: math.log((N - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
        for term in unique_query
    }

    # Precompute length normalization factor per document
    norm_factors = k1 * (1.0 - b + b * (doc_lengths / avgdl))
    scores = np.zeros(N, dtype=np.float64)

    for i, counter in enumerate(doc_counters):
        if doc_lengths[i] == 0:
            continue
        norm = norm_factors[i]
        doc_score = 0.0
        for term in unique_query:
            tf = counter.get(term, 0)
            if tf > 0:
                doc_score += idf[term] * (tf * (k1 + 1.0)) / (tf + norm)
        scores[i] = doc_score

    return scores