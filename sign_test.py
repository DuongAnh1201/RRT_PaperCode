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
Labels are "<dataset> - <maze>"; the part before " - " becomes the dataset
column and the part after it the maze column in the saved CSVs.

OUTPUT
  sign_test_results.csv  one row per dataset x maze: wins k, n, p-value
  sign_test_detail.csv   one row per dataset x maze x random rate:
                         success at 0.4 / 0.5 / 0.6 and whether 0.5 won
"""

import pandas as pd
from scipy.stats import binomtest

# ============================ CONFIG ============================
# Label ("<dataset> - <maze>") -> CSV path.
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
NULL_P = 1/3                      # P(0.5 is largest of three) under the null
ALTERNATIVE = "greater"          # one-sided: 0.5 wins MORE often than chance

OUT_SUMMARY = "sign_test_results.csv"
OUT_DETAIL = "sign_test_detail.csv"
# ===============================================================


def split_label(label):
    """'Original - Maze 1' -> ('Original', 'Maze 1')."""
    if " - " in label:
        dataset, maze = label.rsplit(" - ", 1)
        return dataset.strip(), maze.strip()
    return label, ""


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
        return None, []

    dataset, maze = split_label(label)
    runs_per_cell = int(df.groupby(["random_rate", "step_size"]).size().min())

    print(f"\n{'='*64}\n{label}   ({path})\n{'='*64}")
    print(f"  {'rate':>5} | {lo:>7} {peak:>7} {hi:>7} | 0.5 beats both?")
    print(f"  {'-'*5}-+-{'-'*23}-+-{'-'*15}")

    k, n = 0, 0
    detail = []
    for rr, row in rate.iterrows():
        # require all three cells present for this random rate
        if any(pd.isna(row.get(s)) for s in (lo, peak, hi)):
            continue
        n += 1
        win = (row[peak] > row[lo]) and (row[peak] > row[hi])
        k += int(win)
        mark = "YES" if win else "no"
        print(f"  {rr:>5} | {row[lo]*100:6.1f}% {row[peak]*100:6.1f}% {row[hi]*100:6.1f}% | {mark}")
        detail.append({
            "dataset": dataset, "maze": maze, "random_rate": rr,
            "success_0.4": round(row[lo] * 100, 2),
            "success_0.5": round(row[peak] * 100, 2),
            "success_0.6": round(row[hi] * 100, 2),
            "win": win,
        })

    if n == 0:
        print("  no random rates with all three step sizes present.")
        return None, []

    res = binomtest(k, n, NULL_P, alternative=ALTERNATIVE)
    print(f"\n  0.5 beat both neighbors in {k} of {n} random rates")
    print(f"  sign test vs p=1/3 (one-sided): p = {res.pvalue:.3e}")
    verdict = "SIGNIFICANT at 0.05" if res.pvalue < 0.05 else "not significant at 0.05"
    print(f"  -> {verdict}")

    summary = {
        "dataset": dataset, "maze": maze, "file": path,
        "runs_per_cell": runs_per_cell,
        "wins": k, "n_random_rates": n,
        "p_value": res.pvalue,
        "significant_0.05": res.pvalue < 0.05,
    }
    return summary, detail


def main():
    summaries, details = [], []
    for label, path in FILES.items():
        try:
            summary, detail = analyze(label, path)
        except FileNotFoundError:
            print(f"\n  !! {path} not found — skipping ({label})")
            continue
        if summary is not None:
            summaries.append(summary)
            details.extend(detail)

    if summaries:
        pd.DataFrame(summaries).to_csv(OUT_SUMMARY, index=False)
        pd.DataFrame(details).to_csv(OUT_DETAIL, index=False)
        print(f"\nSaved {len(summaries)} rows -> {OUT_SUMMARY}")
        print(f"Saved {len(details)} rows -> {OUT_DETAIL}")


if __name__ == "__main__":
    main()