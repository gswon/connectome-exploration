"""Plot training curves from a scripts/12_online_rl.py CSV log.

    .venv/bin/python scripts/13_plot_online_rl.py results/online_rl/<run-name>/log.csv

Three stacked panels, one y-scale each (never combined on one dual-axis chart -- return, TD error, and
gain live on unrelated scales): episode return (raw + rolling mean), mean |TD error| per episode (the
book's own convergence diagnostic -- should trend down as the critic settles), and the actor's gain
distribution (mean line, min-max band). Palette: one identity hue (blue, dataviz skill's categorical
slot 1) for the learned/smoothed quantity in every panel, neutral grays for the raw/background series --
not a multi-hue categorical chart, so the categorical-palette validator doesn't apply here.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#2a78d6"       # dataviz skill palette, categorical slot 1
BLUE_FAINT = "#aecbee"  # same hue, lighter step, for a min-max band
RAW_GRAY = "#c3c2b7"   # text-secondary/muted-ink role, not an identity color
AXIS_GRAY = "#52514e"


def rolling_mean(x, window):
    if len(x) < window:
        return np.full(len(x), np.nan)
    kernel = np.ones(window) / window
    out = np.full(len(x), np.nan)
    out[window - 1:] = np.convolve(x, kernel, mode="valid")
    return out


def load_log(path: Path) -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    return cols


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS_GRAY)
    ax.spines["bottom"].set_color(AXIS_GRAY)
    ax.tick_params(colors=AXIS_GRAY, labelsize=9)
    ax.grid(axis="y", color=RAW_GRAY, alpha=0.4, linewidth=0.6)
    ax.set_axisbelow(True)


def plot(log_csv: Path, out_png: Path, title: str):
    d = load_log(log_csv)
    ep = d["episode"]
    window = max(3, len(ep) // 20)

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    fig.suptitle(title, fontsize=12, color="#0b0b0b")

    ax = axes[0]
    ax.plot(ep, d["total_reward"], color=RAW_GRAY, linewidth=1.0, label="episode return")
    ax.plot(ep, rolling_mean(d["total_reward"], window), color=BLUE, linewidth=2.0,
            label=f"rolling mean (w={window})")
    ax.set_ylabel("return")
    ax.legend(frameon=False, fontsize=9, loc="best")
    style_axis(ax)

    ax = axes[1]
    ax.plot(ep, d["mean_abs_td_error"], color=RAW_GRAY, linewidth=1.0, label="mean |TD error| / episode")
    ax.plot(ep, rolling_mean(d["mean_abs_td_error"], window), color=BLUE, linewidth=2.0,
            label=f"rolling mean (w={window})")
    ax.set_ylabel("|TD error|")
    ax.legend(frameon=False, fontsize=9, loc="best")
    style_axis(ax)

    ax = axes[2]
    ax.fill_between(ep, d["gain_min"], d["gain_max"], color=BLUE_FAINT, alpha=0.6, linewidth=0,
                     label="gain min-max range")
    ax.plot(ep, d["gain_mean"], color=BLUE, linewidth=2.0, label="gain mean")
    ax.axhline(1.0, color=AXIS_GRAY, linewidth=0.8, linestyle="--", label="native (gain=1)")
    ax.set_ylabel("gain g_i")
    ax.set_xlabel("episode")
    ax.legend(frameon=False, fontsize=9, loc="best")
    style_axis(ax)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor="white")
    print(f"wrote {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_csv", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    out = args.out or args.log_csv.with_name("training_curves.png")
    title = args.title or f"Online actor-critic + eligibility traces: {args.log_csv.parent.name}"
    plot(args.log_csv, out, title)


if __name__ == "__main__":
    sys.exit(main())
