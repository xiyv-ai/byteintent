"""Local prediction from a single portable NumPy bundle."""

import json

import numpy as np

from .bpe import BPE
from .data import normalize
from .features import features
from .models import logits


def predict(path, text, top=3):
    text = normalize(text)
    if not text:
        raise ValueError("Please provide a nonempty English query")
    with np.load(path, allow_pickle=False) as saved:
        info = json.loads(saved["metadata"].item())
        tok = BPE.from_dict(info["bpe"])
        names = info["classes"]
        x, _, _ = features([text], tok.encode, tok.vocab_size, saved["idf"])
        params = {k: saved[k] for k in saved.files if k not in ("metadata", "idf")}
    scores = logits(params, x)[0]
    prob = np.exp(scores - scores.max())
    prob /= prob.sum()
    if not 1 <= top <= len(names):
        raise ValueError(f"top must be between 1 and {len(names)}")
    ranking = scores.argsort()[::-1]
    ids = tok.encode(text)
    return {
        "pieces": [tok.decode([i]) for i in ids],
        "predictions": [
            {"intent": names[i], "softmax": round(float(prob[i]), 6)} for i in ranking[:top]
        ],
    }
