"""Summarize per-intent errors and matched-budget effects without publishing queries."""

import csv
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .benchmark import SEEDS, write_rows


def error_report(output, reports):
    with np.load(output / "predictions.npz", allow_pickle=False) as data:
        names, gold = data["classes"], data["gold"]
        before = np.stack([data[f"bpe1024_mlp_{s}"] for s in SEEDS])
    with np.load(output / "augmented_predictions.npz", allow_pickle=False) as data:
        after = data["predicted"]
    rows = []
    for i, name in enumerate(names):
        mask = gold == i
        clean, swap = before[:, 0, mask], before[:, 1, mask]
        new = after[:, 1, mask]
        errors = Counter(new[new != i].tolist())
        wrong, count = errors.most_common(1)[0] if errors else (None, 0)
        rows.append(
            dict(
                intent=name,
                test_rows=int(mask.sum()),
                baseline_clean=round(np.mean(clean == i), 5),
                baseline_swap=round(np.mean(swap == i), 5),
                augmented_swap=round(np.mean(new == i), 5),
                fixed=int(((swap != i) & (new == i)).sum()),
                broken=int(((swap == i) & (new != i)).sum()),
                confused_with=names[wrong] if wrong is not None else "",
                confusions=count,
            )
        )
    write_rows(reports / "intents.csv", sorted(rows, key=lambda r: r["augmented_swap"]))


def effect_plot(reports):
    def read(file):
        with (reports / file).open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    rows = [r for r in read("paired.csv") if r["first"] == "augmented"] + read("transfer.csv")
    limits = np.array([[float(row[k]) for k in ("delta_pp", "low_pp", "high_pp")] for row in rows])
    fig = plt.figure(figsize=(10, 4.4), facecolor="white")
    ax = fig.add_axes([0.19, 0.18, 0.54, 0.56])
    fig.text(
        0.035,
        0.89,
        "Does training on letter swaps help with other typos?",
        size=17,
        weight="bold",
        color="#172842",
    )
    fig.text(
        0.035,
        0.807,
        "Change in accuracy vs. clean-only training   /   BPE + MLP   /   3 seeds",
        size=11,
        color="#52647A",
    )
    for i, (value, lo, hi) in enumerate(limits):
        color = "#087E78" if value > 0 else "#B34B2B"
        ax.plot([lo, hi], [i, i], color=color, linewidth=3, solid_capstyle="round")
        ax.scatter(value, i, s=100, color=color, edgecolor="white", zorder=3)
        ax.text(
            1.04,
            i,
            f"{value:+.2f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
            fontsize=12,
            weight="bold",
        )
        ax.text(
            1.18,
            i,
            f"[{lo:+.2f}, {hi:+.2f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            color="#52647A",
            fontsize=10,
        )
    ax.set(
        yticks=range(4),
        yticklabels=["Clean", "Swap", "Delete", "Repeat"],
        xlim=(-2, 7),
        ylim=(3.5, -0.5),
    )
    ax.axvline(0, color="#728597", lw=1.1)
    ax.tick_params(length=0, pad=9, labelsize=11, colors="#273A51")
    ax.grid(axis="x", color="#E1E7ED")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.text(
        0.035,
        0.035,
        "Percentage points   ·   95% paired bootstrap intervals over 3,080 test rows",
        color="#52647A",
        size=10,
    )
    fig.savefig(reports / "effects.png", dpi=170)
    plt.close(fig)


def main():
    reports = Path("reports")
    error_report(Path("artifacts"), reports)
    effect_plot(reports)


if __name__ == "__main__":
    main()
