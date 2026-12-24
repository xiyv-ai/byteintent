"""Dense, train-fitted text features for compact NumPy probes."""

import re
from collections import Counter

import numpy as np


def baseline_encoder(texts, kind, limit):
    """Build a frequency-limited control vocabulary, breaking ties by text."""
    if kind == "word":
        split = re.compile(r"\w+").findall
    elif kind == "trigram":

        def split(s):
            return (s[i : i + 3] for i in range(len(s) - 2))

    else:
        raise ValueError(kind)
    counts = Counter(token for text in texts for token in split(text))
    vocab = sorted(counts, key=lambda t: (-counts[t], t))[:limit]
    ids = {t: i for i, t in enumerate(vocab)}
    return lambda s: [ids[t] for t in split(s) if t in ids], len(ids)


def features(texts, encode, width, idf=None):
    """Return normalized log-TF × smoothed IDF, IDF weights and retained token count."""
    matrix = np.zeros((len(texts), width), dtype=np.float32)
    total = 0
    for row, text in enumerate(texts):
        tokens = encode(text)
        total += len(tokens)
        matrix[row] = np.bincount(tokens, minlength=width)
    if idf is None:
        df = np.count_nonzero(matrix, axis=0)
        idf = (1 + np.log((1 + len(texts)) / (1 + df))).astype(np.float32)
    np.log1p(matrix, out=matrix)
    matrix *= idf
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.divide(matrix, norms, where=norms > 0, out=matrix)
    return matrix, idf, total
