
#!/usr/bin/env python3
"""
iterations_contrast.py

Step-0.5 contrast on the mean number of iterations.

    C_iter = mean(0.5) - 1/2 * (mean(0.4) + mean(0.6))

- Failed runs count as the iteration budget (MAX_ITER), as stated in Methods.
- Random rate 1.0 is excluded, as for the success contrast (nine random rates).
- Means are taken per (random rate, step size) cell and then averaged over the
  nine random rates.
- 95% CI from a run-level percentile bootstrap: runs are resampled with
  replacement within each cell, the contrast is recomputed B times.
- A NEGATIVE contrast means step 0.5 finishes in fewer iterations than its
  neighbours (0.5 is better).

HOW TO USE (VS Code): edit the CONFIG block, then press Run.
Labels are "<dataset> - <maze>", as in sign_test.py.

OUTPUT
  iterations_contrast_results.csv  one row per dataset x maze
"""

import numpy as np
import pandas as pd

# ============================ CONFIG ============================
FILES = {
    # IV-A: original sweep (integer, coupled, n=100)
    "Original - Maze 1":          "rrt_results_maze1_postfix.csv",
    "Original - Maze 2":          "rrt_results_maze2_postfix.csv",
    "Original - Maze 3":          "rrt_results_maze3_postfix.csv",

    # IV-B check 2: tolerance decoupling (integer, n=100)
    "Integer tau=0.2 - Maze 1":   "rrt_results_maze1_tol0.2.csv",
    "Integer tau=0.2 - Maze 2":   "rrt_results_maze2_tol0.2.csv",
    "Integer tau=0.2 - Maze 3":   "rrt_results_maze3_tol0.2.csv",
    "Integer tau=0.3 - Maze 1":   "rrt_results_maze1_tol0.3.csv",
    "Integer tau=0.3 - Maze 2":   "rrt_results_maze2_tol0.3.csv",
    "Integer tau=0.3 - Maze 3":   "rrt_results_maze3_tol0.3.csv",

    # IV-B check 3: replication (integer, coupled, n=1000)
    "Replication n=1000 - Maze 2": "rrt_results_maze2_power_n1000_coupled.csv",
    "Replication n=1000 - Maze 3": "rrt_results_maze3_power_n1000_coupled.csv",

    # IV-C: sampler comparison (continuous, n=1000)
    "Continuous tau=0.2 - Maze 1": "rrt_results_maze1_power_n1000_decoupled_non_lattice_t0.2.csv",
    "Continuous tau=0.2 - Maze 2": "rrt_results_maze2_power_n1000_decoupled_non_lattice_t0.2.csv",
    "Continuous tau=0.2 - Maze 3": "rrt_results_maze3_power_n1000_decoupled_non_lattice_t0.2.csv",
    "Continuous tau=0.3 - Maze 1": "rrt_results_maze1_power_continuous_tol0.3.csv",
    "Continuous tau=0.3 - Maze 2": "rrt_results_maze2_power_continuous_tol0.3.csv",
    "Continuous tau=0.3 - Maze 3": "rrt_results_maze3_power_continuous_tol0.3.csv",

    # IV-E: commensurability sweep (integer, tau=0.2, n=1000)
    "Commensurability - Maze 1":  "rrt_results_maze1_commensurability_integer_tol0.2.csv",
    "Commensurability - Maze 2":  "rrt_results_maze2_commensurability_integer_tol0.2.csv",
    "Commensurability - Maze 3":  "rrt_results_maze3_commensurability_integer_tol0.2.csv",
}

PEAK = 0.5
NEIGHBORS = (0.4, 0.6)
MAX_ITER = 10000          # budget; failed runs are assigned this value
DROP_RR_1 = True          # exclude random rate 1.0
B = 2000                  # bootstrap resamples
SEED = 0                  # fixed seed so the CI is reproducible

OUT_CSV = "iterations_contrast_results.csv"
# ===============================================================


def split_label(label):
    """'Original - Maze 1' -> ('Original', 'Maze 1')."""
    if " - " in label:
        dataset, maze = label.rsplit(" - ", 1)
        return dataset.strip(), maze.strip()
    return label, ""


def load(path):
    df = pd.read_csv(path)
    df["path_found"] = (
        df["path_found"].astype(str).str.strip().str.lower().isin(["true", "1"])
    )
    df["step_size"] = df["step_size"].round(3)
    df["random_rate"] = df["random_rate"].round(3)

    # failed runs count as the full budget
    odd = (~df["path_found"]) & (df["iterations"] != MAX_ITER)
    if odd.any():
        print(f"  note: {int(odd.sum())} failed runs had iterations != {MAX_ITER}; set to {MAX_ITER}")
    df["iters"] = np.where(df["path_found"], df["iterations"], MAX_ITER).astype(float)

    if DROP_RR_1:
        df = df[df["random_rate"] < 1.0 - 1e-9]
    return df


def analyze(label, path, rng):
    df = load(path)
    peak, lo, hi = round(PEAK, 3), round(NEIGHBORS[0], 3), round(NEIGHBORS[1], 3)
    df = df[df["step_size"].isin([lo, peak, hi])]

    missing = {lo, peak, hi} - set(df["step_size"].unique())
    if missing:
        print(f"  !! {label}: missing step sizes {sorted(missing)} — skipping")
        return None

    rates = sorted(df["random_rate"].unique())
    steps = (lo, peak, hi)

    # point estimate: mean per cell, then average over random rates
    cell_mean = df.groupby(["random_rate", "step_size"])["iters"].mean().unstack("step_size")
    m = {s: cell_mean[s].mean() for s in steps}
    contrast = m[peak] - 0.5 * (m[lo] + m[hi])

    # bootstrap: resample runs within each cell
    boot_means = {s: np.zeros(B) for s in steps}   # mean over random rates, per resample
    for s in steps:
        acc = np.zeros(B)
        for rr in rates:
            x = df.loc[(df["random_rate"] == rr) & (df["step_size"] == s), "iters"].to_numpy()
            idx = rng.integers(0, len(x), size=(B, len(x)))
            acc += x[idx].mean(axis=1)
        boot_means[s] = acc / len(rates)
    boot = boot_means[peak] - 0.5 * (boot_means[lo] + boot_means[hi])
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    dataset, maze = split_label(label)
    runs_per_cell = int(df.groupby(["random_rate", "step_size"]).size().min())

    print(f"{label:<32} mean 0.4/0.5/0.6 = {m[lo]:7.0f} {m[peak]:7.0f} {m[hi]:7.0f}"
          f" | C = {contrast:+7.0f} [{ci_low:+.0f}, {ci_high:+.0f}]")

    return {
        "dataset": dataset, "maze": maze, "file": path,
        "runs_per_cell": runs_per_cell, "n_random_rates": len(rates),
        "mean_iter_0.4": round(m[lo], 1),
        "mean_iter_0.5": round(m[peak], 1),
        "mean_iter_0.6": round(m[hi], 1),
        "contrast_iter": round(contrast, 1),
        "ci_low": round(ci_low, 1), "ci_high": round(ci_high, 1),
        "excludes_zero": bool(ci_low > 0 or ci_high < 0),
    }


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for label, path in FILES.items():
        try:
            row = analyze(label, path, rng)
        except FileNotFoundError:
            print(f"  !! {path} not found — skipping ({label})")
            continue
        if row is not None:
            rows.append(row)

    if rows:
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        print(f"\nSaved {len(rows)} rows -> {OUT_CSV}")
        print("Negative contrast = step 0.5 needs fewer iterations than its neighbours.")


if __name__ == "__main__":
    main()
