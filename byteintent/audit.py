"""Recalculate published metrics from local or downloaded prediction arrays."""

import csv
from pathlib import Path

import numpy as np

from .ablation import paired_delta
from .benchmark import SEEDS, measure


def audit(output=Path("artifacts"), reports=Path("reports")):
    def rows(file):
        with (reports / file).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def check(row, metrics, atol=0.000000051):
        for key, value in metrics.items():
            np.testing.assert_allclose(float(row[key]), value, rtol=0, atol=atol,
                                       err_msg=f"{key} in {row}")

    def interval(row, a, b):
        delta = np.array(paired_delta(a, b)) * 100
        check(row, dict(zip(("delta_pp", "low_pp", "high_pp"), delta)), 0.000501)

    runs = rows("runs.csv")
    with np.load(output / "predictions.npz", allow_pickle=False) as archive:
        gold = archive["gold"]
        n = len(archive["classes"])
        np.testing.assert_equal((len(gold), n, len(runs)), (3080, 77, 35))
        for row in runs:
            key = "_".join(row[k] for k in ("view", "model", "seed"))
            check(row, measure(gold, *archive[key], n))
        correct = {
            view: np.stack([archive[f"{view}_mlp_{s}"] == gold for s in SEEDS])
            for view in ("bpe1024", "bpe256", "word", "trigram")
        }
    with np.load(output / "augmented_predictions.npz", allow_pickle=False) as archive:
        predicted = archive["predicted"]
        correct["augmented"] = predicted == gold
        for row, pred, seed in zip(rows("augmented.csv"), predicted, SEEDS, strict=True):
            np.testing.assert_equal(int(row["seed"]), seed)
            check(row, measure(gold, *pred, n))

    for row in rows("paired.csv"):
        i = ("clean", "swap").index(row["condition"])
        interval(row, correct[row["first"]][:, i], correct[row["second"]][:, i])
    with np.load(output / "transfer_correct.npz", allow_pickle=False) as archive:
        for row in rows("transfer.csv"):
            i = ("delete", "repeat").index(row["edit"])
            a, b = archive["baseline"][:, i], archive["augmented"][:, i]
            check(row, {"baseline": a.mean(), "augmented": b.mean()})
            interval(row, b, a)
    before, after = correct["bpe1024"][:, 1], correct["augmented"][:, 1]
    fixed = int((~before & after).sum())
    broken = int((before & ~after).sum())
    for key, count in (("fixed", fixed), ("broken", broken)):
        np.testing.assert_equal(sum(int(row[key]) for row in rows("intents.csv")), count)
    print(f"Verified {len(runs)} base runs, augmentation, transfer and paired intervals.")
    print(f"Swaps across {before.size} seed-row pairs: {fixed} fixed, {broken} broken.")


if __name__ == "__main__":
    audit()
