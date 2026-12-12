#!/usr/bin/env python3
"""
sign_test.py

Random-rate-level sign test for the step-size peak at 0.5.

For each maze and each random rate, ask a single yes/no question:
did step 0.5 have a higher success rate than BOTH neighbors (0.4 and 0.6)?
Under the null (0.5 not special), 0.5 is the largest of the three by chance
with probability 1/3. With 10 random rates that gives one binomial test per
maze, no multiplicity penalty.

HOW TO USE (VS Code): edit the CONFIG block, then press Run.
Use the n=1000 power-run files for Mazes 2 and 3. Maze 1 (from the original
coupled sweep) is an optional negative control that should come out
non-significant.
"""

import pandas as pd
from scipy.stats import binomtest

# ============================ CONFIG ============================
# Label -> CSV path. Point Maze 2/3 at the n=1000 power runs (coupled).
# Maze 1 is an optional control from the original coupled sweep.
FILES = {
    "Maze 2 (coupled)":   "rrt_results_maze2_power_n1000_coupled.csv",
    "Maze 3 (coupled)":   "rrt_results_maze3_power_n1000_coupled.csv",
    "Maze 1 (control)":   "rrt_results_maze1_postfix.csv",
    "Maze 2 (tau=0.3)":   "rrt_results_maze2_tol0.3.csv",
    "Maze 3 (tau=0.3)":   "rrt_results_maze3_tol0.3.csv",
    "Maze 2 (tau=0.2)":   "rrt_results_maze2_tol0.2.csv",
    "Maze 3 (tau=0.2)":   "rrt_results_maze3_tol0.2.csv",
}

PEAK = 0.5
NEIGHBORS = (0.4, 0.6)
NULL_P = 1/3                      # P(0.5 is largest of three) under the null
ALTERNATIVE = "greater"          # one-sided: 0.5 wins MORE often than chance
# ===============================================================


def analyze(label, path):
    df = pd.read_csv(path)
    df["path_found"] = (
        df["path_found"].astype(str).str.strip().str.lower().isin(["true", "1"])
    )
    df["step_size"] = df["step_size"].round(3)
    df["random_rate"] = df["random_rate"].round(3)

    # success rate per (random_rate, step_size) cell
    rate = (df.groupby(["random_rate", "step_size"])["path_found"]
              .mean().unstack("step_size"))

    peak, lo, hi = round(PEAK, 3), round(NEIGHBORS[0], 3), round(NEIGHBORS[1], 3)
    needed = {peak, lo, hi}
    missing = needed - set(rate.columns)
    if missing:
        print(f"  !! {label}: missing step sizes {sorted(missing)} in {path} — skipping")
        return

    print(f"\n{'='*64}\n{label}   ({path})\n{'='*64}")
    print(f"  {'rate':>5} | {lo:>7} {peak:>7} {hi:>7} | 0.5 beats both?")
    print(f"  {'-'*5}-+-{'-'*23}-+-{'-'*15}")

    k, n = 0, 0
    for rr, row in rate.iterrows():
        # require all three cells present for this random rate
        if any(pd.isna(row.get(s)) for s in (lo, peak, hi)):
            continue
        n += 1
        win = (row[peak] > row[lo]) and (row[peak] > row[hi])
        k += int(win)
        mark = "YES" if win else "no"
        print(f"  {rr:>5} | {row[lo]*100:6.1f}% {row[peak]*100:6.1f}% {row[hi]*100:6.1f}% | {mark}")

    if n == 0:
        print("  no random rates with all three step sizes present.")
        return

    res = binomtest(k, n, NULL_P, alternative=ALTERNATIVE)
    print(f"\n  0.5 beat both neighbors in {k} of {n} random rates")
    print(f"  sign test vs p=1/3 (one-sided): p = {res.pvalue:.3e}")
    verdict = "SIGNIFICANT at 0.05" if res.pvalue < 0.05 else "not significant at 0.05"
    print(f"  -> {verdict}")


def main():
    for label, path in FILES.items():
        try:
            analyze(label, path)
        except FileNotFoundError:
            print(f"\n  !! {path} not found — skipping ({label})")


if __name__ == "__main__":
    main()