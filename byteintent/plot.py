"""Create the ByteIntent clean-versus-swap accuracy summary chart.

Run from the project directory with ``python -m byteintent.plot``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


VIEWS = ("bytes", "bpe256", "bpe1024", "word", "trigram")
MODELS = ("knn", "softmax", "mlp")
COLORS = {"clean": "#147D78", "swap": "#D45B35"}


def read_means(path: Path) -> dict[tuple[str, str], tuple[float, float]]:
    """Return mean clean and swap accuracy for each model/view pair."""
    buckets: dict[tuple[str, str], tuple[list[float], list[float]]] = {
        (model, view): ([], []) for model in MODELS for view in VIEWS
    }
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"view", "model", "clean_acc", "swap_acc"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            key = (row["model"].strip().lower(), row["view"].strip().lower())
            if key not in buckets:
                continue
            try:
                clean, swap = float(row["clean_acc"]), float(row["swap_acc"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid accuracy value in row: {row}") from exc
            if not np.isfinite(clean) or not np.isfinite(swap):
                raise ValueError(f"Non-finite accuracy value in row: {row}")
            buckets[key][0].append(clean)
            buckets[key][1].append(swap)
    empty = [f"{model}/{view}" for (model, view), (a, b) in buckets.items() if not a or not b]
    if empty:
        raise ValueError("No observations for: " + ", ".join(empty))
    return {
        key: (float(np.mean(clean)), float(np.mean(swap))) for key, (clean, swap) in buckets.items()
    }


def make_plot(source: Path, destination: Path) -> None:
    means = read_means(source)
    stride = len(VIEWS) + 1
    ys = [i * stride + j for i in range(len(MODELS)) for j in range(len(VIEWS))]
    clean, swap = zip(*(means[m, v] for m in MODELS for v in VIEWS))

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.subplots_adjust(left=0.24, right=0.82, top=0.81, bottom=0.08)
    fig.text(
        0.035, 0.925, "Intent classification accuracy", size=19, weight="bold", color="#18232B"
    )
    fig.text(
        0.035, 0.87, "Mean accuracy across runs by model and text view", size=11, color="#52616B"
    )
    ax.set(xlim=(0.35, 0.95), ylim=(ys[-1] + 0.65, -0.65))
    ticks = np.arange(0.4, 0.91, 0.1)
    ax.set_xticks(ticks, [f"{v:.0%}" for v in ticks])
    ax.set_yticks(ys, VIEWS * len(MODELS))
    ax.grid(axis="x", color="#E0E7EA")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors="#374956", labelsize=11)

    trans = ax.get_yaxis_transform()
    for i, model in enumerate(("kNN", "Softmax", "MLP")):
        center = i * stride + (len(VIEWS) - 1) / 2
        ax.text(
            -0.35,
            center,
            model,
            transform=trans,
            va="center",
            size=11,
            weight="bold",
            color="#273947",
        )
        if i:
            ax.axhline(i * stride - 1, xmin=-0.35, xmax=1.25, color="#D9E0E4", lw=1, clip_on=False)

    ax.hlines(ys, swap, clean, color="#AAB8BF", lw=2)
    # A smaller diamond keeps both markers visible when the scores coincide.
    for key, values, x, marker, area in (
        ("clean", clean, 1.045, "o", 105),
        ("swap", swap, 1.19, "D", 34),
    ):
        color = COLORS[key]
        ax.scatter(
            values,
            ys,
            s=area,
            marker=marker,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
            label=key.title(),
        )
        ax.text(
            x,
            1.025,
            key.upper(),
            transform=ax.transAxes,
            ha="center",
            size=10,
            weight="bold",
            color=color,
        )
        for y, value in zip(ys, values):
            ax.text(
                x,
                y,
                f"{value:.1%}",
                transform=trans,
                ha="center",
                va="center",
                size=11,
                color="#26343C",
            )
    fig.legend(
        frameon=False,
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.97),
        fontsize=11,
        handletextpad=0.25,
        columnspacing=1,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path.cwd()
    source = root / "reports" / "runs.csv"
    destination = root / "reports" / "robustness.png"
    if not source.is_file():
        raise FileNotFoundError(f"Expected run data at {source}")
    make_plot(source, destination)
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
