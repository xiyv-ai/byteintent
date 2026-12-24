"""Test whether swap training transfers to two unseen edit operators."""

import hashlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .ablation import paired_delta
from .benchmark import MERGES, PROBES, SEEDS, write_rows
from .bpe import BPE
from .data import prepare, read_split, transpose
from .features import features
from .models import logits, train


def edit(text, operation):
    if operation not in ("delete", "repeat"):
        raise ValueError(operation)
    choices = [i for i, c in enumerate(text) if c.isascii() and c.isalpha()]
    if not choices:
        return text
    key = hashlib.sha256(("transfer/" + text).encode()).digest()[:8]
    i = choices[int.from_bytes(key, "big") % len(choices)]
    copies = 0 if operation == "delete" else 2
    return text[:i] + text[i] * copies + text[i + 1 :]


def run(root="data", reports="reports", output="artifacts"):
    texts, y, test, gold, _ = prepare(*[read_split(root, s) for s in ("train", "test")])
    tok = BPE.train(texts, max(MERGES))
    x, idf, _ = features(texts, tok.encode, tok.vocab_size)

    def transform(rows):
        return features(rows, tok.encode, tok.vocab_size, idf)[0]

    alternate = transform([transpose(s) for s in texts])
    ops = ("delete", "repeat")
    query = transform([edit(s, op) for op in ops for s in test])
    hidden, lr = PROBES["mlp"]
    correct = []
    with threadpool_limits(limits=1, user_api="blas"):
        for arm in (None, alternate):
            results = []
            for seed in SEEDS:
                model = train(x, y, hidden=hidden, lr=lr, seed=seed, alternate=arm)
                results.append(logits(model, query).argmax(axis=1).reshape(len(ops), -1) == gold)
            correct.append(np.stack(results))
    rows = []
    for i, op in enumerate(ops):
        a, b = (arm[:, i] for arm in correct)
        diff, lo, hi = paired_delta(b, a)
        rows.append(
            dict(
                edit=op,
                baseline=round(a.mean(), 7),
                augmented=round(b.mean(), 7),
                delta_pp=round(diff * 100, 3),
                low_pp=round(lo * 100, 3),
                high_pp=round(hi * 100, 3),
            )
        )
    Path(output).mkdir(parents=True, exist_ok=True)
    Path(reports).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        Path(output) / "transfer_correct.npz", baseline=correct[0], augmented=correct[1]
    )
    write_rows(Path(reports) / "transfer.csv", rows)
    print(rows)
