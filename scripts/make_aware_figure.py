"""Builds the E10.3 aware-attacker figure from the stored results.

    python scripts/make_aware_figure.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/results/stealthy_fdi"
OUT = ROOT / "docs/images"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white",
})


def main():
    aware = json.loads((RES / "e10_3_summary.json").read_text())["e10_3_aware_attackable_by_fraction"]
    d2 = pd.read_csv(RES / "e10_2_defense.csv")
    naive = d2.groupby("fraction").adversary_success.mean()

    frac = sorted(float(k) for k in aware)
    xf = [f * 100 for f in frac]
    aw = [aware[str(f) if str(f) in aware else f"{f}"] * 100 for f in frac]
    nv = [naive[f] * 100 for f in frac]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(xf, nv, "-o", color=ORANGE, lw=2, ms=6, zorder=3, label="Naive attacker still succeeds")
    ax.plot(xf, aw, "-o", color=BLUE, lw=2, ms=6, zorder=3, label="Adaptive attacker still has a way in")
    ax.fill_between(xf, nv, aw, color=BLUE, alpha=0.07, zorder=1)
    ax.set_xlabel("IEDs authenticated (%)")
    ax.set_ylabel("Share of target buses still attackable (%)")
    ax.set_ylim(-4, 108)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_title("An adaptive attacker needs far more authentication to stop")
    ax.annotate("same defense,\nmuch weaker here", xy=(30, aware["0.3"] * 100), xytext=(40, 82),
                fontsize=8.5, color=INK2, ha="left",
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9))

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "e10_aware_attacker.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "e10_aware_attacker.png")


if __name__ == "__main__":
    main()
