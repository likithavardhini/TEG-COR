"""Builds the neural-network baseline figure from the stored results.

    python scripts/make_nn_figure.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/results/nn_baseline"
OUT = ROOT / "docs/images"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_LIGHT, ORANGE = "#257de0", "#9dc8f7", "#f47230"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white",
})


def main():
    s = json.loads((RES / "summary.json").read_text())
    rows = [("Neural network\n(MLP)", s["neural_network_mlp"]["macro_f1"], BLUE_LIGHT),
            ("Gradient boosting\n(LightGBM)", s["gradient_boosting_lightgbm"]["macro_f1"], BLUE),
            ("Full TEG-COR\n(+ rules, stacker)", s["full_teg_cor_macro_f1"], ORANGE)]
    names, vals, colors = zip(*rows)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.bar(x, vals, width=0.6, color=colors, zorder=2)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
    ax.set_xticks(x, names, fontsize=9.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Macro-F1 on the held-out test split")
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("Gradient boosting beats a neural network on these features")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "nn_baseline.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "nn_baseline.png")


if __name__ == "__main__":
    main()
