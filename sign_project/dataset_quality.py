"""dataset_quality.py - numbers for Section 4.2 (and Table 5) of the report.
Usage: python dataset_quality.py --data data
Writes results/dataset_quality.txt
"""
import argparse, glob, os, re
import numpy as np
from common import SIGNS

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data")
a = ap.parse_args()
os.makedirs("results", exist_ok=True)

n_seq = n_frames = hand = pose_missing = 0
per_sign, per_session = {}, {}
for s in SIGNS:
    files = glob.glob(os.path.join(a.data, s, "*.npy"))
    per_sign[s] = len(files)
    for f in files:
        x = np.load(f)                                  # (30, 227)
        sess = int(re.search(r"session(\d+)_", os.path.basename(f)).group(1))
        per_session[sess] = per_session.get(sess, 0) + 1
        n_seq += 1; n_frames += len(x)
        hand += int(((np.abs(x[:, :63]).sum(1) > 0) | (np.abs(x[:, 63:126]).sum(1) > 0)).sum())
        pose_missing += int((np.abs(x).sum(1) == 0).sum())   # whole frame zero = no pose

if n_seq == 0:
    raise SystemExit("No .npy files found in %s/. Run collect_data.py first." % a.data)

lines = ["Sequences: %d | Frames: %d" % (n_seq, n_frames),
         "Sequences per session: %s" % dict(sorted(per_session.items())),
         "Sequences per sign: %s" % per_sign,
         "Hand detected in %.1f%% of frames" % (hand / n_frames * 100),
         "Pose missing in  %.1f%% of frames" % (pose_missing / n_frames * 100)]
text = "\n".join(lines)
print(text)
open("results/dataset_quality.txt", "w").write(text + "\n")
