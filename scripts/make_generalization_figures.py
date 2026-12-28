"""Builds the cross-feeder generalization figure in docs/images/ from the stored results.

    python scripts/make_generalization_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/results/generalization"
OUT = ROOT / "docs/images"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_LIGHT, ORANGE = "#257de0", "#9dc8f7", "#f47230"
SEQ = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white",
})

SHORT = {"BENIGN": "Benign", "PHYSICAL_FAULT": "Fault", "CYBER_ATTACK": "Attack",
         "MIXED_CYBER_PHYSICAL": "Cyber-\nphysical"}


def main():
    cm = pd.read_csv(RES / "confusion.csv", index_col=0)
    summary = json.loads((RES / "summary.json").read_text())
    classes = list(cm.index)
    labels = [SHORT[c] for c in classes]
    M = cm.to_numpy()
    recall = M.diagonal() / M.sum(axis=1)

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, (axc, axr) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})

    # Panel A: confusion matrix (row-normalized shading, raw counts as labels)
    rn = M / M.sum(axis=1, keepdims=True)
    axc.imshow(rn, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    axc.set_xticks(range(len(classes)), labels, fontsize=9)
    axc.set_yticks(range(len(classes)), labels, fontsize=9)
    axc.set_xlabel("Predicted"); axc.set_ylabel("True")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if M[i, j]:
                axc.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=11,
                         color="white" if rn[i, j] > 0.55 else INK,
                         fontweight="bold" if i == j else "normal")
    axc.set_title("Confusion on the IEEE 69-bus feeder (counts)")
    axc.tick_params(length=0)

    # Panel B: per-class recall, with the overall accuracy called out
    y = np.arange(len(classes))
    axr.barh(y, recall * 100, height=0.6, color=[BLUE if c != "MIXED_CYBER_PHYSICAL" else BLUE_LIGHT for c in classes], zorder=2)
    for yi, v in zip(y, recall * 100):
        axr.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=10, color=INK, fontweight="bold")
    axr.set_yticks(y, labels, fontsize=9)
    axr.set_xlim(0, 112)
    axr.invert_yaxis()
    axr.set_xlabel("Recall on the unseen feeder (%)")
    axr.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    axr.set_axisbelow(True)
    axr.tick_params(length=0)
    acc = summary["accuracy"] * 100
    axr.set_title(f"Overall accuracy {acc:.1f}%  (vs 92.1% on the trained feeder)")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "generalization_ieee69.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "generalization_ieee69.png")


if __name__ == "__main__":
    main()
