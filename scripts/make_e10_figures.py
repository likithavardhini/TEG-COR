"""Builds the E10 figure in docs/images/ from the stored E10 result CSVs.

    python scripts/make_e10_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/results/stealthy_fdi"
OUT = ROOT / "docs/images"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_LIGHT, ORANGE = "#257de0", "#9dc8f7", "#f47230"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white",
})

LABEL = {"naive": "Naive\n(forge one meter)", "stealthy_local": "Stealthy, minimal\n(implausible loads)",
         "stealthy_load": "Stealthy, plausible\n(fake load change)"}
ORDER = ["naive", "stealthy_local", "stealthy_load"]


def main():
    d1 = pd.read_csv(RES / "e10_1_vulnerability.csv")
    d2 = pd.read_csv(RES / "e10_2_defense.csv")
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(11, 4.2))

    # Panel A: detection rate per attack, annotated with worst forged-load plausibility.
    rate = d1.groupby("attack").detected.mean()
    ratio = d1.groupby("attack").max_load_ratio.max()
    x = np.arange(len(ORDER))
    vals = [rate[k] * 100 for k in ORDER]
    colors = [BLUE if k == "naive" else BLUE_LIGHT for k in ORDER]
    axa.bar(x, vals, width=0.6, color=colors, zorder=2)
    tags = {"naive": "loads unchanged", "stealthy_local": f"worst load ×{ratio['stealthy_local']:.0f}",
            "stealthy_load": f"worst load ×{ratio['stealthy_load']:.0f}"}
    for xi, k, v in zip(x, ORDER, vals):
        axa.text(xi, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    axa.set_xticks(x, [LABEL[k] + f"\n{tags[k]}" for k in ORDER], fontsize=9)
    axa.set_ylim(0, 112)
    axa.set_ylabel("Runs flagged by TEG-COR (%)")
    axa.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    axa.set_axisbelow(True)
    axa.tick_params(axis="both", length=0)
    axa.set_title("A naive forgery is caught; a stealthy one is not")

    # Panel B: adversary success and defence success vs authenticated fraction.
    g = d2.groupby("fraction")
    frac = sorted(d2.fraction.unique())
    adv = [g.adversary_success.mean()[f] * 100 for f in frac]
    dfn = [g.defense_success.mean()[f] * 100 for f in frac]
    xf = [f * 100 for f in frac]
    axb.plot(xf, adv, "-o", color=ORANGE, lw=2, ms=6, zorder=3, label="Attack succeeds (hidden & effective)")
    axb.plot(xf, dfn, "-o", color=BLUE, lw=2, ms=6, zorder=3, label="Defence holds (detected or prevented)")
    axb.set_xlabel("IEDs authenticated (%)")
    axb.set_ylabel("Share of stealthy attacks (%)")
    axb.set_ylim(-4, 108)
    axb.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    axb.set_axisbelow(True)
    axb.tick_params(axis="both", length=0)
    axb.legend(loc="center right", frameon=False, fontsize=8.5)
    axb.set_title("Authenticating a fraction of meters closes the gap")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "e10_stealthy_fdi.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "e10_stealthy_fdi.png")


if __name__ == "__main__":
    main()
