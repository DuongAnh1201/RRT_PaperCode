"""
Significance testing for the step-size effect.

Compares success rate at step_size = PEAK_STEP against neighboring step
sizes, at each random_rate value, using a two-proportion z-test, then
applies Bonferroni and Benjamini-Hochberg (FDR) corrections SEPARATELY
within each correction family.

------------------------------------------------------------------------
CORRECTION FAMILIES
    Each family is corrected independently, because each is a distinct
    study answering a distinct question:

      "original"  : the coupled-criterion sweep (tolerance = step size),
                    across maze1, maze2, maze3.
      "tol0.2"    : the fixed-tolerance experiment at tau = 0.2,
                    across maze1, maze2, maze3.
      "tol0.3"    : the fixed-tolerance experiment at tau = 0.3,
                    across maze1, maze2, maze3.

    Families are NOT pooled: the coupled and fixed-tolerance experiments
    use different success criteria, so pooling them would be a category
    error, just as an independent replication is corrected separately.

    Each family is written to its OWN CSV (significance_<family>.csv) so
    the per-family results can be inspected and shared individually.

------------------------------------------------------------------------
THREE DELIBERATE CHOICES (set consciously - each affects the counts):

  1. INFERENTIAL_RATES
       Which random rates enter the significance family. None = all rates
       present in the CSV. A restricted list (e.g. 0.1-0.8) gives a
       smaller family.

  2. ONE_SIDED
       H12 predicts peak EXCEEDS neighbors (directional). True = one-sided
       ('larger', more powerful, matches H12); False = two-sided.

  3. NEIGHBORS
       Must match the grid in the CSVs. Coarse -> [0.4, 0.6].
       Fine -> [0.48, 0.52]. The script WARNS if a neighbor is absent.
------------------------------------------------------------------------

Usage:
    Update CSV_FILES / FAMILY_MAP below, set the choices, then:
        python significance_test.py
"""

import warnings
import pandas as pd
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.multitest import multipletests

# -- CONFIGURATION ------------------------------------------------------
CSV_FILES = {
    # coupled-criterion original family (tolerance = step size)
    "maze1_original": "rrt_results_maze1_postfix.csv",
    "maze2_original": "rrt_results_maze2_postfix.csv",
    "maze3_original": "rrt_results_maze3_postfix.csv",
    # fixed tolerance tau = 0.2
    "maze1_tol0.2": "rrt_results_maze1_tol0.2.csv",
    "maze2_tol0.2": "rrt_results_maze2_tol0.2.csv",
    "maze3_tol0.2": "rrt_results_maze3_tol0.2.csv",
    # fixed tolerance tau = 0.3
    "maze1_tol0.3": "rrt_results_maze1_tol0.3.csv",
    "maze2_tol0.3": "rrt_results_maze2_tol0.3.csv",
    "maze3_tol0.3": "rrt_results_maze3_tol0.3.csv",
}

FAMILY_MAP = {
    "maze1_original": "original",
    "maze2_original": "original",
    "maze3_original": "original",
    "maze1_tol0.2": "tol0.2",
    "maze2_tol0.2": "tol0.2",
    "maze3_tol0.2": "tol0.2",
    "maze1_tol0.3": "tol0.3",
    "maze2_tol0.3": "tol0.3",
    "maze3_tol0.3": "tol0.3",
}


def maze_label(name):
    if name.startswith("maze1"):
        return "maze1"
    if name.startswith("maze2"):
        return "maze2"
    if name.startswith("maze3"):
        return "maze3"
    return name


PEAK_STEP = 0.5
NEIGHBORS = [0.4, 0.6]            # CHOICE 3

INFERENTIAL_RATES = None         # CHOICE 1: None = all rates in CSV
ONE_SIDED = False                # CHOICE 2

ALPHA = 0.05
_TOL = 1e-9


def _match(series, value):
    return (series - value).abs() < _TOL


def load_maze(path):
    df = pd.read_csv(path)
    if "path_found" not in df.columns:
        raise KeyError(
            f"'{path}' has no 'path_found' column. Columns present: "
            f"{list(df.columns)}")
    df["success"] = df["path_found"].astype(bool).astype(int)
    return df


def run_tests(df, dataset_name):
    results = []
    family = FAMILY_MAP.get(dataset_name, "original")
    mlabel = maze_label(dataset_name)

    available_rates = sorted(df["random_rate"].unique())
    if INFERENTIAL_RATES is None:
        random_rates = available_rates
    else:
        random_rates = [r for r in available_rates
                        if any(abs(r - t) < _TOL for t in INFERENTIAL_RATES)]

    present_steps = df["step_size"].unique()
    for nb in NEIGHBORS:
        if not any(abs(s - nb) < _TOL for s in present_steps):
            warnings.warn(
                f"[{dataset_name}] neighbor step {nb} not found "
                f"(present: {sorted(present_steps)}). Skipped.")
    if not any(abs(s - PEAK_STEP) < _TOL for s in present_steps):
        warnings.warn(
            f"[{dataset_name}] PEAK_STEP {PEAK_STEP} not found "
            f"(present: {sorted(present_steps)}). No comparisons produced.")

    for rr in random_rates:
        subset = df[_match(df["random_rate"], rr)]
        peak_cell = subset[_match(subset["step_size"], PEAK_STEP)]
        if len(peak_cell) == 0:
            continue
        succ_peak = int(peak_cell["success"].sum())
        n_peak = len(peak_cell)

        for neighbor_step in NEIGHBORS:
            neighbor_cell = subset[_match(subset["step_size"], neighbor_step)]
            if len(neighbor_cell) == 0:
                continue
            succ_neigh = int(neighbor_cell["success"].sum())
            n_neigh = len(neighbor_cell)

            alternative = "larger" if ONE_SIDED else "two-sided"
            stat, pval = proportions_ztest(
                [succ_peak, succ_neigh], [n_peak, n_neigh],
                alternative=alternative)

            ci_peak = proportion_confint(succ_peak, n_peak, alpha=ALPHA,
                                         method="wilson")
            ci_neigh = proportion_confint(succ_neigh, n_neigh, alpha=ALPHA,
                                          method="wilson")

            results.append({
                "dataset": dataset_name,
                "maze": mlabel,
                "family": family,
                "random_rate": rr,
                "peak_step": PEAK_STEP,
                "neighbor_step": neighbor_step,
                "peak_success_rate": succ_peak / n_peak,
                "neighbor_success_rate": succ_neigh / n_neigh,
                "peak_n": n_peak,
                "neighbor_n": n_neigh,
                "peak_ci_low": round(ci_peak[0], 4),
                "peak_ci_high": round(ci_peak[1], 4),
                "neighbor_ci_low": round(ci_neigh[0], 4),
                "neighbor_ci_high": round(ci_neigh[1], 4),
                "z_stat": stat,
                "p_value": pval,
                "significant_uncorrected": pval < ALPHA,
            })
    return pd.DataFrame(results)


def apply_corrections(combined):
    combined["significant_bonferroni"] = False
    combined["p_value_fdr_bh"] = pd.NA
    combined["significant_fdr_bh"] = False
    combined["alpha_bonferroni"] = pd.NA

    family_alphas = {}
    for family_name in combined["family"].unique():
        mask = combined["family"] == family_name
        family = combined[mask]
        n_tests = len(family)
        if n_tests == 0:
            continue
        alpha_corrected = ALPHA / n_tests
        family_alphas[family_name] = (alpha_corrected, n_tests)

        sig_bonf = family["p_value"] < alpha_corrected
        reject_fdr, pvals_fdr, _, _ = multipletests(
            family["p_value"], alpha=ALPHA, method="fdr_bh")

        combined.loc[mask, "significant_bonferroni"] = sig_bonf.values
        combined.loc[mask, "p_value_fdr_bh"] = pvals_fdr
        combined.loc[mask, "significant_fdr_bh"] = reject_fdr
        combined.loc[mask, "alpha_bonferroni"] = alpha_corrected

    return combined, family_alphas


def main():
    print(f"Configuration: "
          f"{'ONE-SIDED (peak>neighbor)' if ONE_SIDED else 'TWO-SIDED'} test | "
          f"neighbors={NEIGHBORS} | "
          f"rates={'ALL in CSV' if INFERENTIAL_RATES is None else INFERENTIAL_RATES}")

    all_results = []
    for dataset_name, path in CSV_FILES.items():
        try:
            df = load_maze(path)
        except FileNotFoundError:
            print(f"  Skipping {dataset_name}: file not found at '{path}'")
            continue
        res = run_tests(df, dataset_name)
        if not res.empty:
            all_results.append(res)

    if not all_results:
        print("\nNo data loaded. Update CSV_FILES paths at the top of the script.")
        return

    combined = pd.concat(all_results, ignore_index=True)
    combined, family_alphas = apply_corrections(combined)

    print(f"\n{'='*70}")
    print("SUMMARY (corrections applied separately per family)")
    print(f"{'='*70}")

    for family_name, (alpha_corrected, n_tests) in family_alphas.items():
        family = combined[combined["family"] == family_name]
        print(f"\n{family_name.upper()} family - {n_tests} comparisons, "
              f"Bonferroni alpha = {alpha_corrected:.5f}")
        print(f"  Uncorrected (a=0.05): "
              f"{family['significant_uncorrected'].sum()} / {n_tests}")
        print(f"  Bonferroni:           "
              f"{family['significant_bonferroni'].sum()} / {n_tests}")
        print(f"  Benjamini-Hochberg:   "
              f"{family['significant_fdr_bh'].sum()} / {n_tests}")

        b = family['significant_bonferroni'].sum()
        f = family['significant_fdr_bh'].sum()
        if f < b:
            print(f"  *** WARNING: FDR ({f}) < Bonferroni ({b}) - "
                  f"impossible; check ranking. ***")

        for mlabel in sorted(family["maze"].unique()):
            sub = family[family["maze"] == mlabel]
            print(f"    {mlabel}: "
                  f"Bonferroni {sub['significant_bonferroni'].sum()}/{len(sub)}, "
                  f"FDR {sub['significant_fdr_bh'].sum()}/{len(sub)}")

        out_name = f"significance_{family_name}.csv"
        family.to_csv(out_name, index=False)
        print(f"  -> saved {out_name}")

    combined.to_csv("significance_all_families.csv", index=False)
    print(f"\nCombined results saved to significance_all_families.csv")


if __name__ == "__main__":
    main()