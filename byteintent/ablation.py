"""Matched-budget experiment and paired uncertainty estimates."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .benchmark import MERGES, PROBES, SEEDS, measure, save_bundle, write_rows
from .bpe import BPE
from .data import prepare, read_split, transpose
from .features import features
from .models import logits, train


def paired_delta(correct_a, correct_b, repeats=2000):
    """Paired percentile interval over test rows, after averaging fixed seeds."""
    delta = (correct_a.astype(float) - correct_b).mean(axis=0)
    rng = np.random.default_rng(2026)
    means = []
    for start in range(0, repeats, 100):
        index = rng.integers(len(delta), size=(min(100, repeats - start), len(delta)))
        means.extend(delta[index].mean(axis=1))
    return delta.mean(), *np.quantile(means, [0.025, 0.975])


def run(root="data", output="artifacts", reports="reports"):
    output, reports = Path(output), Path(reports)
    texts, y, test, gold, names = prepare(*[read_split(root, s) for s in ("train", "test")])
    with np.load(output / "predictions.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["gold"], gold):
            raise ValueError("Rerun benchmark with the same split")
        predictions = {
            view: np.stack([archive[f"{view}_mlp_{seed}"] for seed in SEEDS])
            for view in ("bpe1024", "bpe256", "word", "trigram")
        }

    tok = BPE.train(texts, max(MERGES))
    x, idf, _ = features(texts, tok.encode, tok.vocab_size)
    alt, _, _ = features(list(map(transpose, texts)), tok.encode, tok.vocab_size, idf)
    query, _, _ = features(test + list(map(transpose, test)), tok.encode, tok.vocab_size, idf)
    hidden, lr = PROBES["mlp"]
    results, augmented = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for seed in SEEDS:
            model = train(x, y, hidden=hidden, seed=seed, lr=lr, alternate=alt)
            pred = logits(model, query).argmax(axis=1).reshape(2, -1)
            augmented.append(pred)
            metrics = measure(gold, *pred, len(names))
            results.append(dict(seed=seed, **{k: round(float(v), 7) for k, v in metrics.items()}))
            if seed == SEEDS[0]:
                save_bundle(output / "augmented.npz", tok, idf, names, model)
            print(results[-1], flush=True)
    predictions["augmented"] = np.stack(augmented)
    write_rows(reports / "augmented.csv", results)
    comparisons = []
    for a, b in [
        ("augmented", "bpe1024"),
        ("bpe1024", "bpe256"),
        ("bpe1024", "word"),
        ("bpe1024", "trigram"),
    ]:
        for i, condition in enumerate(("clean", "swap")):
            values = paired_delta(predictions[a][:, i] == gold, predictions[b][:, i] == gold)
            comparisons.append(
                dict(
                    first=a,
                    second=b,
                    condition=condition,
                    **dict(
                        zip(("delta_pp", "low_pp", "high_pp"), (round(v * 100, 3) for v in values))
                    ),
                )
            )
    write_rows(reports / "paired.csv", comparisons)
    np.savez_compressed(output / "augmented_predictions.npz", predicted=predictions["augmented"])
