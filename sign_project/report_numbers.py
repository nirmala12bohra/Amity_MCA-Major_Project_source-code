"""report_numbers.py - prints every number the report needs, in report order, with WHERE to paste it.
Run after train.py, dataset_quality.py, realtime_app.py and live_test_analysis.py:
    python report_numbers.py > results/report_numbers.txt
Anything not produced yet is shown as MISSING with the script to run.
"""
import os
import numpy as np, pandas as pd

R = "results/"


def rd(name, hint):
    p = R + name
    if not os.path.exists(p):
        print("   MISSING %s  -> %s" % (name, hint))
        return None
    return pd.read_csv(p)


def head(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def yn(p, a="rejected", b="not rejected"):
    return a if p < 0.05 else b


head("TABLE 6 (3.11.1) - software versions and laptop CPU   [python env_info.py]")
if os.path.exists(R + "environment.txt"):
    print(open(R + "environment.txt").read())
else:
    print("   MISSING environment.txt -> python env_info.py")

head("TABLE 5 + SECTION 4.2 + FINDING 1 - dataset   [python dataset_quality.py]")
if os.path.exists(R + "dataset_quality.txt"):
    print(open(R + "dataset_quality.txt").read())
else:
    print("   MISSING dataset_quality.txt -> python dataset_quality.py")
sp = rd("split_sizes.csv", "python train.py")
if sp is not None:
    s = sp.iloc[0]
    print("Split (Section 4.3 first sentence): train %d / validation %d / test %d sequences" % (s.train, s.validation, s.test))

head("TABLE 9 + SECTION 4.3 + 4.8 + ABSTRACT + FINDING 2 + 5.5 RQ1   [python train.py]")
mc = rd("model_comparison.csv", "python train.py --data data --holdout_session 3")
if mc is not None:
    for r in mc.itertuples():
        print("   %-14s acc %.2f%% | P %.4f R %.4f F1 %.4f | train %.2f s | infer %.2f ms/seq | n_test %d"
              % (r.model, r.accuracy * 100, r.precision, r.recall, r.f1, r.train_seconds, r.ms_per_sequence, r.n_test))
    acc = dict(zip(mc.model, mc.accuracy * 100))
    for b in ["Random Forest", "SVM (RBF)"]:
        word = "higher" if acc["LSTM"] > acc[b] else ("lower" if acc["LSTM"] < acc[b] else "equal to")
        print("   LSTM is [%s] %s%s (%.2f%% vs %.2f%%)" % (word, "than " if word != "equal to" else "", b, acc["LSTM"], acc[b]))
mn = rd("mcnemar.csv", "python train.py")
if mn is not None:
    for r in mn.itertuples():
        print("   McNemar %-28s p = %.4g -> null hypothesis %s" % (r.comparison, r.mcnemar_p, yn(r.mcnemar_p)))

head("TABLE 10 + SECTION 4.4 - per-sign LSTM scores   [python train.py]")
pc = rd("per_class_lstm.csv", "python train.py")
if pc is not None:
    first = pc.columns[0]
    signs = pc.iloc[:20]
    print(signs[[first, "precision", "recall", "f1-score"]].rename(columns={first: "sign"}).to_string(index=False))
    ranked = signs.sort_values("f1-score")
    print("   Best  : %s" % ", ".join("%s (%.3f)" % (r[first], r["f1-score"]) for _, r in ranked.tail(4).iloc[::-1].iterrows()))
    print("   Worst : %s" % ", ".join("%s (%.3f)" % (r[first], r["f1-score"]) for _, r in ranked.head(3).iterrows()))

head("SECTION 4.5 - biggest confusions (write the paragraph from these)   [python train.py]")
cm = rd("confusion_matrix.csv", "python train.py")
if cm is not None:
    m = cm.set_index(cm.columns[0])
    pairs = [(m.index[i], m.columns[j], int(m.iat[i, j])) for i in range(len(m)) for j in range(len(m)) if i != j and m.iat[i, j] > 0]
    for a, b, n in sorted(pairs, key=lambda t: -t[2])[:6]:
        print("   actual %-10s predicted as %-10s : %d times" % (a, b, n))

head("SECTION 4.6 + ABSTRACT + FINDING 4 + H3 - unseen recording session   [train.py --holdout_session N]")
si = rd("session_independent.csv", "python train.py --data data --holdout_session 3")
if si is not None:
    r = si.iloc[0]
    print("   Unseen session %d: %.1f%% (%d of %d sequences)" % (r.held_out_session, r.accuracy * 100, r.n_correct, r.n_test))
    if mc is not None:
        print("   Random split LSTM : %.2f%%" % (acc["LSTM"]))
h3 = rd("h3_fisher.csv", "python live_test_analysis.py")
if h3 is not None:
    r = h3.iloc[0]
    print("   H3 Fisher: unseen %d/%d vs random %d/%d, p = %.4g -> null %s" % (r.unseen_correct, r.unseen_n, r.random_correct, r.random_n, r.fisher_p, yn(r.fisher_p)))

head("TABLE 11 + SECTION 4.7 + FINDING 5 + RQ2 - speed   [realtime_app.py, then stopwatch]")
rt = rd("realtime_timing.csv", "python realtime_app.py (run 2+ minutes, press Q)")
if rt is not None:
    r = rt.iloc[0]
    print("   Average FPS                    : %.1f" % r.avg_fps)
    print("   MediaPipe time per frame (ms)  : %.1f" % r.mediapipe_ms_per_frame)
    print("   LSTM time per window (ms)      : %.1f   (live app)" % r.lstm_ms_per_window)
lat = rd("lstm_latency.csv", "python train.py")
if lat is not None:
    print("   LSTM single-window time (ms)   : %.2f   (train.py, alternative number)" % lat.iloc[0, 0])
print("   MANUAL (stopwatch): end-to-end delay sign->caption (s), delay caption->speech (s)")

head("TABLE 13 + SECTIONS 4.9/4.10 + ABSTRACT + FINDING 7/9 + RQ3   [live_test_analysis.py]")
lc = rd("live_by_condition.csv", "fill live_tests.csv, then python live_test_analysis.py")
if lc is not None:
    for _, r in lc.iterrows():
        print("   %s: attempts %d | correct %d wrong %d missed %d | correct %.1f%% wrong %.1f%% missed %.1f%% | 95%% CI %.1f-%.1f"
              % (r["condition"], r["attempts"], r["correct"], r["wrong"], r["missed"], r["correct_rate_%"],
                 r["wrong_rate_%"], r["missed_rate_%"], r["ci95_low_%"], r["ci95_high_%"]))
ls = rd("live_by_sign.csv", "python live_test_analysis.py")
if ls is not None:
    w = ls.sort_values("correct_rate_%").head(3)
    print("   Weakest signs live: " + ", ".join("%s (%.1f%%)" % (r["sign"], r["correct_rate_%"]) for _, r in w.iterrows()))
    print("   Compare them with the offline weakest signs (Table 10) -> write 'the same / different'")

head("TABLE 14 + SECTION 4.11 + FINDING 8   [sentence_tests.csv, idle test]")
ss = rd("sentence_summary.csv", "fill sentence_tests.csv, then python live_test_analysis.py")
if ss is not None:
    r = ss.iloc[0]
    print("   Sentence exact match: %d of %d (%.1f%%)" % (r.exact_matches, r.attempts, r["rate_%"]))
idle = rd("idle_test.csv", "python realtime_app.py --idle_test")
if idle is not None:
    print("   Idle test false words in 2 minutes: %d" % idle.iloc[0, 0])
print("   MANUAL: 'spoken audio matched caption' count out of 30 (listen and tick)")

head("H2 + TABLE 15   [live_test_analysis.py]")
h2 = rd("h2_chi_square.csv", "python live_test_analysis.py")
if h2 is not None:
    r = h2.iloc[0]
    print("   chi-square(%d) = %.2f, p = %.4g, Cramer's V = %.3f -> null %s; success rate is [%s] on condition"
          % (r.dof, r.chi2, r.p, r.cramers_v, yn(r.p), "dependent" if r.p < 0.05 else "not dependent"))
