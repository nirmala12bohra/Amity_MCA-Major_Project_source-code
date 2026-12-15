"""live_test_analysis.py - analyze live tests and run the hypothesis tests.

Input files
  live_tests.csv      columns: condition, sign, attempts, correct, wrong, missed
                      (one row per sign per condition, from your tally sheet)
  sentence_tests.csv  columns: sentence, attempts, exact_matches   (optional)
  results/model_comparison.csv, results/mcnemar.csv, results/session_independent.csv
                      (written by train.py)

Run:  python live_test_analysis.py        then:  python report_numbers.py
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

os.makedirs("results", exist_ok=True)


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


live = pd.read_csv("live_tests.csv")
cols = ["attempts", "correct", "wrong", "missed"]
if live[cols].isna().any().any():
    sys.exit("live_tests.csv still has empty cells. Fill correct / wrong / missed for every row first.")
bad = live[live.correct + live.wrong + live.missed != live.attempts]
if len(bad):
    sys.exit("In these rows correct + wrong + missed is not equal to attempts:\n%s" % bad)

# ---- by condition ----
by_cond = live.groupby("condition")[cols].sum()
by_cond["correct_rate_%"] = (by_cond["correct"] / by_cond["attempts"] * 100).round(1)
by_cond["wrong_rate_%"] = (by_cond["wrong"] / by_cond["attempts"] * 100).round(1)
by_cond["missed_rate_%"] = (by_cond["missed"] / by_cond["attempts"] * 100).round(1)
ci = [wilson(r.correct, r.attempts) for r in by_cond.itertuples()]
by_cond["ci95_low_%"] = [round(a * 100, 1) for a, _ in ci]
by_cond["ci95_high_%"] = [round(b * 100, 1) for _, b in ci]
by_cond.to_csv("results/live_by_condition.csv")
print("\nLive recognition by condition\n", by_cond)

# ---- by sign (all conditions together) ----
by_sign = live.groupby("sign")[cols].sum()
by_sign["correct_rate_%"] = (by_sign["correct"] / by_sign["attempts"] * 100).round(1)
by_sign.to_csv("results/live_by_sign.csv")
print("\nWeakest signs live:\n", by_sign.sort_values("correct_rate_%").head(5))

# ---- sentence tests (optional) ----
if os.path.exists("sentence_tests.csv"):
    sent = pd.read_csv("sentence_tests.csv")
    if sent["exact_matches"].notna().all():
        tot_a, tot_m = int(sent.attempts.sum()), int(sent.exact_matches.sum())
        pd.DataFrame([[tot_a, tot_m, round(tot_m / tot_a * 100, 1)]],
                     columns=["attempts", "exact_matches", "rate_%"]).to_csv("results/sentence_summary.csv", index=False)
        print("\nSentence exact-match rate: %.1f%% (%d of %d)" % (tot_m / tot_a * 100, tot_m, tot_a))
    else:
        print("\n(sentence_tests.csv: exact_matches not filled yet, skipped)")

# ---- Hypothesis 2: lighting/distance condition vs correct recognition ----
table = np.array([by_cond["correct"], by_cond["attempts"] - by_cond["correct"]])
try:
    chi2, p2, dof, _ = stats.chi2_contingency(table)
    v = np.sqrt(chi2 / table.sum())
    pd.DataFrame([[chi2, dof, p2, v]], columns=["chi2", "dof", "p", "cramers_v"]).to_csv("results/h2_chi_square.csv", index=False)
    print("\nH2 chi-square(%d) = %.2f, p = %.4g, Cramer's V = %.3f" % (dof, chi2, p2, v))
except ValueError as e:
    print("\nH2 chi-square could not be computed (%s). Usually a whole column is 0 - check the counts." % e)

# ---- Hypothesis 3: unseen session vs random test split ----
if os.path.exists("results/session_independent.csv") and os.path.exists("results/model_comparison.csv"):
    si = pd.read_csv("results/session_independent.csv").iloc[0]
    mc = pd.read_csv("results/model_comparison.csv")
    lstm = mc[mc.model == "LSTM"].iloc[0]
    k1, n1 = int(si.n_correct), int(si.n_test)
    k2, n2 = int(round(lstm.accuracy * lstm.n_test)), int(lstm.n_test)
    odds, p3 = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
    pd.DataFrame([[k1, n1, k2, n2, p3]], columns=["unseen_correct", "unseen_n", "random_correct", "random_n", "fisher_p"]
                 ).to_csv("results/h3_fisher.csv", index=False)
    print("H3 unseen session %d/%d (%.1f%%) vs random split %d/%d (%.1f%%): Fisher exact p = %.4g"
          % (k1, n1, k1 / n1 * 100, k2, n2, k2 / n2 * 100, p3))

# ---- Hypothesis 1: LSTM vs baselines (McNemar, from train.py) ----
if os.path.exists("results/mcnemar.csv"):
    print("\nH1 McNemar results:\n", pd.read_csv("results/mcnemar.csv"))
