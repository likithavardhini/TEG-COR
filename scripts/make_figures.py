"""Builds the README figures in docs/images/ from the stored benchmark results (no re-running needed).

    python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/results/challenge_full"
OUT = ROOT / "docs/images"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_LIGHT, ORANGE = "#257de0", "#9dc8f7", "#f47230"
SEQ = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white",
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def ablations():
    # Means over 5 training seeds; 95% bootstrap intervals over runs (docs/M8_results.md, E8).
    rows = [("Cyber layer only", 0.430, 0.364, 0.492), ("Rules only (A1)", 0.761, 0.686, 0.828),
            ("Physical layer only", 0.830, 0.773, 0.878), ("Full, no look-alike training (A6)", 0.851, 0.788, 0.907),
            ("Rules + event graph (A4)", 0.862, 0.807, 0.909), ("Rules + cyber (A3)", 0.863, 0.807, 0.909),
            ("Rules + physical (A2)", 0.917, 0.880, 0.948), ("Full TEG-COR (A7)", 0.933, 0.896, 0.963),
            ("Timestamp-only fusion", 0.934, 0.901, 0.960), ("Rules + LightGBM, no graph (A5)", 0.940, 0.909, 0.966)]
    names, f1, lo, hi = zip(*rows)
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = [BLUE if n.startswith("Full TEG-COR") else BLUE_LIGHT for n in names]
    ax.barh(y, f1, height=0.62, color=colors, zorder=2)
    ax.errorbar(f1, y, xerr=[np.subtract(f1, lo), np.subtract(hi, f1)], fmt="none", ecolor=INK2, elinewidth=1,
                capsize=2.5, zorder=3)
    for yi, v, h in zip(y, f1, hi):
        ax.text(h + 0.012, yi, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Macro-F1 on the held-out test split (whiskers: 95% interval)")
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Combining layers and ML matters; the event graph adds nothing measurable")
    save(fig, "ablations.png")


def by_scenario():
    rows = [("DoS", 0.49, 11), ("FDI", 0.73, 11), ("Multi-bus FDI", 0.73, 9), ("Control injection + FDI", 0.89, 9),
            ("Replay", 1.0, 11), ("Control injection", 1.0, 11), ("Control injection + replay", 1.0, 9),
            ("Fault + DoS", 1.0, 9)]
    names, v, n = zip(*rows)
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(y, v, height=0.62, color=BLUE, zorder=2)
    for yi, val, k in zip(y, v, n):
        ax.text(val + 0.012, yi, f"{val:.0%}  (n = {k})", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1.22)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Attack incidents detected and given the correct class")
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Per attack scenario: mild DoS is the weak spot")
    save(fig, "by_scenario.png")


def clock():
    r = pd.read_csv(RES / "m8/robustness.csv").set_index("condition")
    ms = [10, 50, 100, 250, 500]
    told = [r.loc[f"clock_configured_{m}", "accuracy"] for m in ms]
    blind = [r.loc[f"clock_unaware_{m}", "accuracy"] for m in ms]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(ms, told, color=BLUE, lw=2, marker="o", ms=6, zorder=3)
    ax.plot(ms, blind, color=ORANGE, lw=2, marker="o", ms=6, zorder=3)
    ax.text(520, told[-1], "tolerance set to the\nclock quality", va="center", fontsize=9, color=INK)
    ax.text(520, blind[-1], "default 50 ms\ntolerance", va="center", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(ms, [f"{m} ms" for m in ms])
    ax.minorticks_off()
    ax.set_xlim(8, 1400)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Clock error of the field devices (standard deviation)")
    ax.set_ylabel("Accuracy")
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_title("Clock errors: harmless if the detector is told, fatal if not")
    save(fig, "clock_errors.png")


def confusion():
    m = json.loads((RES / "test_metrics.json").read_text(encoding="utf-8"))["all_windows"]
    c = np.array(m["confusion"])
    labels = ["No incident", "Physical fault", "Cyberattack", "Cyber-physical"]
    share = c / c.sum(axis=1, keepdims=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{c[i, j]}", ha="center", va="center", fontsize=11,
                    color="white" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(4), labels, rotation=20, ha="right")
    ax.set_yticks(range(4), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, 4), minor=True)
    ax.set_yticks(np.arange(-.5, 4), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(f"Test windows (n = {c.sum()}), accuracy {m['accuracy']:.1%}")
    save(fig, "confusion.png")


if __name__ == "__main__":
    ablations()
    by_scenario()
    clock()
    confusion()
