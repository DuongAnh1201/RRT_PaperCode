"""
Wide step-size sweep (continuous sampler, fixed tau) - figures and summary.

Question: is there an interior optimum in step size near the gap width (~1.0)?

Outputs (per maze, in OUTPUT_DIR/<maze>/):
  fig1_heatmap_success.png      success rate, random rate x step size
  fig2_success_vs_step.png      success vs step, one line per random rate, 95% Wilson CI
  fig3_iterations_vs_step.png   mean iterations to first solution vs step
                                (failures counted at the budget, MAX_ITER), 95% CI
  fig4_heatmap_iterations.png   same quantity as fig3, as a heatmap
  fig5_pathlength_vs_step.png   path length of the first solution (successful runs only)
Plus, in OUTPUT_DIR/:
  fig_combined.png              success + iterations for all mazes side by side
  widesweep_summary.csv         one row per (maze, random rate, step)

Notes:
  - Iterations are computed over ALL runs, with failed runs counted as MAX_ITER.
    Averaging successful runs only is biased: in low-success cells only the lucky
    fast runs survive, so hard cells look fast.
  - Path length is only defined for successful runs; read fig5 with that in mind.

Requirements: pandas, numpy, matplotlib
Usage: python plot_widesweep.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap

# ── CONFIG ────────────────────────────────────────────────────────────
DATASETS = [  # (csv file, label)
    ("rrt_results_maze2_widesweep_continuous_tol0.2.csv", "Maze 2"),
    ("rrt_results_maze3_widesweep_continuous_tol0.2.csv", "Maze 3"),
]
OUTPUT_DIR = "figures_widesweep_continuous_tol0.2"
MAX_ITER = 10000      # iteration budget used in the runs
GAP_WIDTH = 1.0       # width of the critical gap (reference line)
DPI = 300

# Colours: validated categorical slots (blue, orange, aqua), one per random rate,
# each with its own marker so identity never depends on colour alone.
SERIES = [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^")]
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5e0", "#fcfcfb"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SEQ_ORANGE = LinearSegmentedColormap.from_list(
    "seq_orange", ["#fdf5f1", "#f9d3c1", "#f2a17f", "#eb6834", "#b8461b", "#6e2a10"])

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "lines.linewidth": 2, "lines.markersize": 7,
})


# ── HELPERS ───────────────────────────────────────────────────────────
def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def load(path):
    d = pd.read_csv(path)
    d["success"] = d["path_found"].astype(str).str.strip().str.lower().eq("true").astype(int)
    d["step_size"] = d["step_size"].round(3)
    d["random_rate"] = d["random_rate"].round(3)
    # iterations to first solution; failed runs count as the full budget
    d["iters"] = np.where(d["success"] == 1, d["iterations"], MAX_ITER).clip(max=MAX_ITER)
    return d


def summarise(d):
    g = d.groupby(["random_rate", "step_size"])
    s = g.agg(n=("success", "size"), successes=("success", "sum"),
              iter_mean=("iters", "mean"), iter_sd=("iters", "std"),
              iter_median=("iters", "median")).reset_index()
    s["success_rate"] = s["successes"] / s["n"]
    s["success_ci_low"], s["success_ci_high"] = wilson_ci(s["successes"], s["n"])
    se = s["iter_sd"] / np.sqrt(s["n"])
    s["iter_ci_low"], s["iter_ci_high"] = s["iter_mean"] - 1.96 * se, s["iter_mean"] + 1.96 * se
    pl = (d[d.success == 1].groupby(["random_rate", "step_size"])["path_length"]
          .agg(path_mean="mean", path_sd="std", path_n="size").reset_index())
    s = s.merge(pl, how="left")
    se_p = s["path_sd"] / np.sqrt(s["path_n"])
    s["path_ci_low"], s["path_ci_high"] = s["path_mean"] - 1.96 * se_p, s["path_mean"] + 1.96 * se_p
    return s


def step_axis(ax, steps):
    ax.set_xticks(steps)
    ax.set_xticklabels([f"{x:g}" for x in steps], rotation=45)
    ax.set_xlim(min(steps) - 0.05, max(steps) + 0.05)
    ax.set_xlabel("Step size")


def gap_line(ax):
    ax.axvline(GAP_WIDTH, color=MUTED, linestyle="--", linewidth=1, zorder=0)
    ax.annotate(f"gap width ({GAP_WIDTH:g})", xy=(GAP_WIDTH, 1), xycoords=("data", "axes fraction"),
                xytext=(4, -4), textcoords="offset points", ha="left", va="top",
                fontsize=9, color=INK_2)


def line_panel(ax, s, y, lo, hi, ylabel):
    rates = sorted(s["random_rate"].unique())
    for i, rr in enumerate(rates):
        c, m = SERIES[i % len(SERIES)]
        r = s[s.random_rate == rr].sort_values("step_size")
        ax.fill_between(r["step_size"], r[lo], r[hi], color=c, alpha=0.18, linewidth=0)
        ax.plot(r["step_size"], r[y], color=c, marker=m, label=f"random rate {rr:g}",
                markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_ylabel(ylabel)
    gap_line(ax)
    step_axis(ax, sorted(s["step_size"].unique()))


def heatmap(ax, s, value, cmap, fmt, cbar_label, vmin=None, vmax=None):
    pv = s.pivot(index="random_rate", columns="step_size", values=value)  # rows = rr, cols = step
    im = ax.imshow(pv.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.set_xticks(range(pv.shape[1]))
    ax.set_xticklabels([f"{x:g}" for x in pv.columns], rotation=45)
    ax.set_yticks(range(pv.shape[0]))
    ax.set_yticklabels([f"{y:g}" for y in pv.index])
    ax.set_xlabel("Step size")
    ax.set_ylabel("Random rate")
    ax.grid(False)
    lo_, hi_ = im.get_clim()
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if np.isnan(v):
                continue
            dark = (v - lo_) / (hi_ - lo_ + 1e-12) > 0.55
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8,
                    color="#ffffff" if dark else INK)
    cb = plt.colorbar(im, ax=ax, pad=0.01)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def interior_peaks(s, value, higher_is_better=True):
    """Per random rate: best step, and whether it is interior (not at either end of the grid)."""
    out = []
    for rr, r in s.groupby("random_rate"):
        r = r.sort_values("step_size").reset_index(drop=True)
        idx = r[value].idxmax() if higher_is_better else r[value].idxmin()
        out.append((rr, r.loc[idx, "step_size"], r.loc[idx, value], 0 < idx < len(r) - 1))
    return out


# ── PER-MAZE FIGURES ──────────────────────────────────────────────────
all_summaries = []
for csv_file, label in DATASETS:
    if not os.path.isfile(csv_file):
        print(f"Skipping {csv_file} (not found)")
        continue
    d = load(csv_file)
    s = summarise(d)
    s.insert(0, "maze", label)
    all_summaries.append(s)

    out = os.path.join(OUTPUT_DIR, label.replace(" ", "").lower())
    os.makedirs(out, exist_ok=True)
    cells = s.groupby(["random_rate", "step_size"]).size().shape[0]
    print(f"\n{label}: {len(d)} runs, {cells} cells, n per cell {s['n'].min()}-{s['n'].max()}")

    # Fig 1 - success heatmap
    fig, ax = plt.subplots(figsize=(13, 3.6))
    heatmap(ax, s, "success_rate", SEQ_BLUE, lambda v: f"{v:.0%}", "Success rate", 0, 1)
    ax.set_title(f"Success rate, continuous sampler, τ = 0.2 ({label})", loc="left")
    save(fig, f"{out}/fig1_heatmap_success.png")

    # Fig 2 - success vs step
    fig, ax = plt.subplots(figsize=(10, 5.5))
    line_panel(ax, s, "success_rate", "success_ci_low", "success_ci_high", "Success rate")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Success rate vs step size ({label}), shaded = 95% Wilson CI", loc="left")
    ax.legend(loc="lower right", frameon=False)
    save(fig, f"{out}/fig2_success_vs_step.png")

    # Fig 3 - iterations vs step
    fig, ax = plt.subplots(figsize=(10, 5.5))
    line_panel(ax, s, "iter_mean", "iter_ci_low", "iter_ci_high",
               f"Mean iterations to first solution\n(failures counted as {MAX_ITER:,})")
    ax.set_ylim(0, MAX_ITER * 1.05)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_title(f"Iterations to first solution vs step size ({label}), shaded = 95% CI", loc="left")
    ax.legend(loc="upper right", frameon=False)
    save(fig, f"{out}/fig3_iterations_vs_step.png")

    # Fig 4 - iterations heatmap
    fig, ax = plt.subplots(figsize=(13, 3.6))
    heatmap(ax, s, "iter_mean", SEQ_ORANGE, lambda v: f"{v/1000:.1f}k",
            f"Mean iterations (failures = {MAX_ITER:,})", 0, MAX_ITER)
    ax.set_title(f"Mean iterations to first solution ({label})", loc="left")
    save(fig, f"{out}/fig4_heatmap_iterations.png")

    # Fig 5 - path length (successful runs only)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    line_panel(ax, s, "path_mean", "path_ci_low", "path_ci_high", "Path length (successful runs)")
    ax.set_title(f"Path length of first solution vs step size ({label}), successful runs only",
                 loc="left")
    ax.legend(loc="upper left", frameon=False)
    save(fig, f"{out}/fig5_pathlength_vs_step.png")

    # Console: where is the best step, and is it interior?
    print("  Best step by success rate (interior = not at either end of the grid):")
    for rr, st, v, inner in interior_peaks(s, "success_rate", True):
        print(f"    rr {rr:g}: step {st:g} ({v:.1%}){'  INTERIOR' if inner else ''}")
    print("  Best step by mean iterations (lower is better):")
    for rr, st, v, inner in interior_peaks(s, "iter_mean", False):
        print(f"    rr {rr:g}: step {st:g} ({v:,.0f}){'  INTERIOR' if inner else ''}")

# ── COMBINED FIGURE + SUMMARY TABLE ──────────────────────────────────
if all_summaries:
    summ = pd.concat(all_summaries, ignore_index=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summ.round(4).to_csv(f"{OUTPUT_DIR}/widesweep_summary.csv", index=False)
    print(f"\n  saved {OUTPUT_DIR}/widesweep_summary.csv")

    mazes = list(summ["maze"].unique())
    fig, axes = plt.subplots(2, len(mazes), figsize=(7 * len(mazes), 9), sharey="row", squeeze=False)
    for j, mz in enumerate(mazes):
        s = summ[summ.maze == mz]
        a = axes[0, j]
        line_panel(a, s, "success_rate", "success_ci_low", "success_ci_high",
                   "Success rate" if j == 0 else "")
        a.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        a.set_ylim(0, 1.05)
        a.set_title(mz, loc="left")
        a = axes[1, j]
        line_panel(a, s, "iter_mean", "iter_ci_low", "iter_ci_high",
                   f"Mean iterations\n(failures = {MAX_ITER:,})" if j == 0 else "")
        a.set_ylim(0, MAX_ITER * 1.05)
        a.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Wide step sweep, continuous sampler, τ = 0.2 (shaded = 95% CI)",
                 x=0.01, ha="left", y=1.06, fontsize=13)
    save(fig, f"{OUTPUT_DIR}/fig_combined.png")