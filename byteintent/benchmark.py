"""One controlled sweep; no text or downloaded data in the published reports."""

import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .bpe import BPE
from .data import prepare, read_split, transpose
from .features import baseline_encoder, features
from .models import knn_predict, logits, train

SEEDS = (7, 23, 42)
MERGES = (0, 256, 1024)
PROBES = {"softmax": (0, 0.6), "mlp": (128, 0.16)}


def measure(y, predicted, noisy, classes):
    def macro_f1(pred):
        cm = np.bincount(y * classes + pred, minlength=classes**2).reshape(classes, classes)
        totals = cm.sum(axis=0) + cm.sum(axis=1)
        return np.mean(2 * cm.diagonal() / np.maximum(1, totals))

    return {
        "clean_acc": np.mean(predicted == y),
        "swap_acc": np.mean(noisy == y),
        "clean_f1": macro_f1(predicted),
        "swap_f1": macro_f1(noisy),
        "flip_rate": np.mean(predicted != noisy),
    }


def save_bundle(path, tokenizer, idf, names, params):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({"bpe": tokenizer.to_dict(), "classes": names})
    np.savez_compressed(path, metadata=metadata, idf=idf, **params)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sweep(train_texts, labels, test, gold, names, output, reports):
    """Train once per configuration and evaluate paired clean and edited rows."""
    output, reports = Path(output), Path(reports)
    for directory in (output, reports):
        directory.mkdir(parents=True, exist_ok=True)
    edited = [transpose(text) for text in test]
    base = BPE.train(train_texts, max(MERGES))
    all_rows, predictions = [], {"gold": gold, "classes": np.array(names)}
    for view in (*MERGES, "word", "trigram"):
        if isinstance(view, int):
            tokenizer = base.prefix(view)
            encode, width = tokenizer.encode, tokenizer.vocab_size
            name = f"bpe{view}" if view else "bytes"
        else:
            encode, width = baseline_encoder(train_texts, view, base.vocab_size)
            name = view
        x, idf, _ = features(train_texts, encode, width)
        queries, _, tokens = features(test, encode, width, idf)
        noisy, _, _ = features(edited, encode, width, idf)
        xt = np.concatenate((queries, noisy))
        del queries, noisy

        def record(model, seed, pred):
            clean, swap = np.split(pred, 2)
            scores = measure(gold, clean, swap, len(names))
            row = dict(
                view=name, width=width, model=model, seed=seed, tokens=round(tokens / len(test), 3)
            )
            row.update({k: round(float(v), 7) for k, v in scores.items()})
            all_rows.append(row)
            predictions[f"{name}_{model}_{seed}"] = np.stack((clean, swap))
            print(
                name,
                model,
                seed,
                f"{scores['clean_acc']:.2%} / {scores['swap_acc']:.2%}",
                flush=True,
            )

        record("knn", "fixed", knn_predict(x, labels, xt))
        for model, (hidden, lr) in PROBES.items():
            for seed in SEEDS:
                params = train(x, labels, hidden=hidden, seed=seed, lr=lr)
                record(model, seed, logits(params, xt).argmax(axis=1))
                if view == max(MERGES) and seed == SEEDS[0]:
                    save_bundle(output / f"{model}.npz", tokenizer, idf, names, params)

    np.savez_compressed(output / "predictions.npz", **predictions)
    write_rows(reports / "runs.csv", all_rows)


def run(root="data", output="artifacts", reports="reports"):
    rows = [read_split(root, s) for s in ("train", "test")]
    dataset = prepare(*rows)
    with threadpool_limits(limits=1, user_api="blas"):
        sweep(*dataset, output, reports)
