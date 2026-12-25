"""Draw the final results. Each bar is the mean of 3 seeds, each dot is one seed."""
import csv
import os
import sys
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
OUT = Path("results/figures")
MODELS = {"baseline": "baseline", "contrast": "contrast", "invert": "invert", "robust": "robust",
          "robust_noclahe": "robust, no CLAHE", "robust_noexp": "robust, no exp"}
STYLES = {"unprocessed": "unprocessed\n(training style)", "processed": "processed (CLAHE)",
          "low_dose": "low dose (300 photons)", "dose_30": "very low dose (30)",
          "intensity": "raw intensity", "intensity_log": "intensity + log fix",
          "inverted": "inverted", "unseen": "unseen (blur + scatter)"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK})


def read(path, column):
    """{(model, style): [one value per seed]}"""
    out = {}
    if Path(path).exists():
        with open(path) as f:
            for r in csv.DictReader(f):
                out.setdefault((r["model"], r["test_set"]), []).append(float(r[column]))
    return out


def clean(ax):
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def titles(fig, title, subtitle):
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.18 / h, title, fontsize=14, weight="bold", va="top")
    fig.text(0.012, 1 - 0.50 / h, subtitle, fontsize=10, color=MUTED, va="top")


def panels(data, title, subtitle, xlabel, limit, ticks, digits, name):
    """One panel per model, one bar per style."""
    models = [m for m in MODELS if (m, "unseen") in data]
    fig, axes = plt.subplots(1, len(models), figsize=(2.2 + 2.7 * len(models), 5.4), sharey=True)
    for ax, m in zip(axes, models):
        for y, s in enumerate(STYLES):
            v = data[m, s]
            ax.barh(y, mean(v), height=0.55, color=BLUE)
            ax.plot(v, [y] * len(v), "o", ms=4.5, color=INK, mec="white", mew=0.8, zorder=3,
                    clip_on=False)
            ax.text(1.24, y, f"{mean(v):.{digits}f}", va="center", ha="right", fontsize=9,
                    transform=ax.get_yaxis_transform())
        ax.text(1.24, -0.62, "mean", ha="right", fontsize=9, color=MUTED,
                transform=ax.get_yaxis_transform())
        ax.set_title(MODELS[m], loc="left", fontsize=11, weight="bold")
        ax.set_xlim(0, limit)
        ax.set_xticks(ticks)
        ax.set_xlabel(xlabel)
        clean(ax)
    axes[0].set_yticks(range(len(STYLES)), STYLES.values())
    axes[0].invert_yaxis()
    titles(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0, 0.985, 1 - 0.75 / 5.4), w_pad=2.0)
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)


def unseen(data, name):
    """Every seed on the one style that no model was trained on."""
    models = [m for m in MODELS if (m, "unseen") in data]
    height = 1.7 + 0.5 * len(models)
    fig, ax = plt.subplots(figsize=(8.5, height))
    for y, m in enumerate(models):
        v = data[m, "unseen"]
        ax.plot([min(v), max(v)], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(v, [y] * len(v), "o", ms=8, color=BLUE, mec="white", mew=1.5)
        ax.plot(mean(v), y, "|", ms=20, mew=2, color=INK)
        ax.text(max(v) + 0.004, y, f"{mean(v):.3f}", va="center")
    ax.set_yticks(range(len(models)), [MODELS[m] for m in models])
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.set_xlim(0.80, 1.0)
    ax.set_xlabel("mAP@0.5:0.95 (axis starts at 0.80)")
    clean(ax)
    titles(fig, "Accuracy on the unseen style (blur + scatter)",
           "Dots: 3 seeds. Black line and number: mean. Higher is better.")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / height))
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    acc = {}
    for m in MODELS:
        acc.update(read(f"results/fixes/fixes_{m}.csv", "map50_95"))
    panels(acc, "Detection accuracy by image style",
           "Images with screws. Bars: mean of 3 seeds; dots: single seeds. Higher is better.",
           "mAP@0.5:0.95", 1.0, [0, 0.5, 1], 3, "accuracy.png")
    alarms = read("results/false_alarms.csv", "per_image")
    panels(alarms, "False alarms on X-rays without screws",
           "Confidence 0.25 or higher. Bars: mean of 3 seeds; dots: single seeds. Lower is better.",
           "false detections per image", max(8, *map(max, alarms.values())), [0, 2, 4, 6, 8], 3, "false_alarms.png")
    unseen(acc, "unseen.png")
    print("Saved accuracy.png, false_alarms.png and unseen.png in", OUT)
    if "--show" in sys.argv:                   # open them in the Windows image viewer
        for name in ("accuracy.png", "false_alarms.png", "unseen.png"):
            os.startfile((OUT / name).resolve())
