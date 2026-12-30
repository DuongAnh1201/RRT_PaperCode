#!/usr/bin/env python3
"""
model_contrast.py

Model-based step-0.5 contrast on success, with bootstrap intervals, for every
dataset that contains step sizes 0.4, 0.5 and 0.6 (except the wide sweep).

    C = p(0.5) - 1/2 * (p(0.4) + p(0.6))      (percentage points)

p(s) is the predicted success of the categorical logistic model
    success ~ C(maze) * C(step_size) + C(maze) * C(random_rate)
averaged over the nine random rates (random rate 1.0 excluded).

95% CI: run-level percentile bootstrap. Runs are resampled with replacement
within each cell (maze x step size x random rate), the model is refitted and
the contrast recomputed B times. Resampling the runs of a cell with
replacement is the same as drawing the cell's number of successes from a
binomial with the cell's observed success rate, which is what the code does.

Covers: IV-B check 3 (replication), IV-C (sampler comparison) and IV-E
(commensurability); the original sweep and the integer tau datasets are
included again so that every contrast comes from one file and one method.

HOW TO USE (VS Code): edit the CONFIG block if needed, then press Run.
Set B = 200 for a quick test, B = 2000 for the paper.

OUTPUT
  model_contrast_results.csv   one row per dataset x maze
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ============================ CONFIG ============================
DATASETS = {
    # IV-A
    "Original": {
        "Maze 1": "rrt_results_maze1_postfix.csv",
        "Maze 2": "rrt_results_maze2_postfix.csv",
        "Maze 3": "rrt_results_maze3_postfix.csv",
    },
    # IV-B check 2
    "Integer tau=0.2": {
        "Maze 1": "rrt_results_maze1_tol0.2.csv",
        "Maze 2": "rrt_results_maze2_tol0.2.csv",
        "Maze 3": "rrt_results_maze3_tol0.2.csv",
    },
    "Integer tau=0.3": {
        "Maze 1": "rrt_results_maze1_tol0.3.csv",
        "Maze 2": "rrt_results_maze2_tol0.3.csv",
        "Maze 3": "rrt_results_maze3_tol0.3.csv",
    },
    # IV-B check 3
    "Replication n=1000": {
        "Maze 2": "rrt_results_maze2_power_n1000_coupled.csv",
        "Maze 3": "rrt_results_maze3_power_n1000_coupled.csv",
    },
    # IV-C
    "Continuous tau=0.2": {
        "Maze 1": "rrt_results_maze1_power_n1000_decoupled_non_lattice_t0.2.csv",
        "Maze 2": "rrt_results_maze2_power_n1000_decoupled_non_lattice_t0.2.csv",
        "Maze 3": "rrt_results_maze3_power_n1000_decoupled_non_lattice_t0.2.csv",
    },
    "Continuous tau=0.3": {
        "Maze 1": "rrt_results_maze1_power_continuous_tol0.3.csv",
        "Maze 2": "rrt_results_maze2_power_continuous_tol0.3.csv",
        "Maze 3": "rrt_results_maze3_power_continuous_tol0.3.csv",
    },
    # IV-E
    "Commensurability": {
        "Maze 1": "rrt_results_maze1_commensurability_integer_tol0.2.csv",
        "Maze 2": "rrt_results_maze2_commensurability_integer_tol0.2.csv",
        "Maze 3": "rrt_results_maze3_commensurability_integer_tol0.2.csv",
    },
}

PEAK = 0.5
NEIGHBORS = (0.4, 0.6)
DROP_RR_1 = True
B = 2000                 # bootstrap resamples (200 for a quick test)
SEED = 0
OUT_CSV = "model_contrast_results.csv"
# ===============================================================

FORMULA = "k + f ~ C(maze) * C(step_size) + C(maze) * C(random_rate)"


def load_cells(files):
    """Successes (k), failures (f) and runs (n) per maze x step size x random rate."""
    parts = []
    for maze, path in files.items():
        d = pd.read_csv(path)
        d["success"] = (
            d["path_found"].astype(str).str.strip().str.lower().isin(["true", "1"])
        ).astype(int)
        d["step_size"] = d["step_size"].round(3)
        d["random_rate"] = d["random_rate"].round(3)
        d["maze"] = maze
        parts.append(d[["maze", "step_size", "random_rate", "success"]])
    data = pd.concat(parts, ignore_index=True)
    if DROP_RR_1:
        data = data[data["random_rate"] < 1.0 - 1e-9]
    cells = (data.groupby(["maze", "step_size", "random_rate"])["success"]
                 .agg(k="sum", n="count").reset_index())
    cells["f"] = cells["n"] - cells["k"]
    return cells


def fit(cells):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.glm(FORMULA, data=cells, family=sm.families.Binomial()).fit()


def contrasts(model, mazes, rates):
    """Model contrast (pp) for each maze, predictions averaged over random rates."""
    peak, lo, hi = PEAK, NEIGHBORS[0], NEIGHBORS[1]
    out = {}
    for maze in mazes:
        def p(step):
            grid = pd.DataFrame({"maze": maze, "step_size": step, "random_rate": rates})
            return model.predict(grid).mean()
        out[maze] = 100 * (p(peak) - 0.5 * (p(lo) + p(hi)))
    return out


def raw_rates(cells, maze):
    """Observed success (%) at 0.4 / 0.5 / 0.6, averaged over random rates."""
    sub = cells[cells["maze"] == maze].copy()
    sub["rate"] = sub["k"] / sub["n"]
    m = sub.groupby("step_size")["rate"].mean() * 100
    return {s: m[s] for s in (NEIGHBORS[0], PEAK, NEIGHBORS[1])}


def analyze(name, files, rng):
    cells = load_cells(files)
    steps = set(cells["step_size"].unique())
    missing = {NEIGHBORS[0], PEAK, NEIGHBORS[1]} - steps
    if missing:
        print(f"  !! {name}: missing step sizes {sorted(missing)} — skipping")
        return []

    mazes = sorted(cells["maze"].unique())
    rates = sorted(cells["random_rate"].unique())

    point = contrasts(fit(cells), mazes, rates)

    boot = {m: [] for m in mazes}
    p_hat = (cells["k"] / cells["n"]).to_numpy()
    n = cells["n"].to_numpy()
    failed = 0
    for _ in range(B):
        bc = cells.copy()
        bc["k"] = rng.binomial(n, p_hat)
        bc["f"] = bc["n"] - bc["k"]
        try:
            c = contrasts(fit(bc), mazes, rates)
        except Exception:
            failed += 1
            continue
        for m in mazes:
            boot[m].append(c[m])

    rows = []
    print(f"\n{name}  (B = {B}, failed refits = {failed})")
    for m in mazes:
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        raw = raw_rates(cells, m)
        raw_c = raw[PEAK] - 0.5 * (raw[NEIGHBORS[0]] + raw[NEIGHBORS[1]])
        runs = int(cells.loc[cells["maze"] == m, "n"].min())
        print(f"  {m}: success 0.4/0.5/0.6 = {raw[0.4]:5.1f} {raw[0.5]:5.1f} {raw[0.6]:5.1f}%"
              f" | C = {point[m]:+6.2f} pp [{lo:+.2f}, {hi:+.2f}]")
        rows.append({
            "dataset": name, "maze": m, "runs_per_cell": runs,
            "n_random_rates": len(rates),
            "success_0.4": round(raw[0.4], 2),
            "success_0.5": round(raw[0.5], 2),
            "success_0.6": round(raw[0.6], 2),
            "contrast_model": round(point[m], 2),
            "contrast_raw": round(raw_c, 2),
            "ci_low": round(lo, 2), "ci_high": round(hi, 2),
            "excludes_zero": bool(lo > 0 or hi < 0),
            "n_boot": len(boot[m]),
        })
    return rows


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for name, files in DATASETS.items():
        try:
            rows.extend(analyze(name, files, rng))
        except FileNotFoundError as e:
            print(f"  !! {name}: {e} — skipping")
    if rows:
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        print(f"\nSaved {len(rows)} rows -> {OUT_CSV}")
        print("contrast_model and contrast_raw should match (equal runs per cell).")


if __name__ == "__main__":
    main()