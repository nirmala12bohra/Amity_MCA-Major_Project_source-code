"""train.py - train and compare Random Forest, SVM and LSTM classifiers.

Usage:  python train.py --data data --holdout_session 3
Outputs: model/lstm_sign.keras and results/*.csv, results/*.png

--holdout_session N : also trains a second LSTM on the other sessions and tests it on session N
(this is the "unseen recording session" test; all sessions are recorded by the same person).
"""
import argparse, glob, os, re, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
import keras
from keras import layers, callbacks
from common import SIGNS, SEQ_LEN, N_FEATURES

SEED = 42
keras.utils.set_random_seed(SEED)       # seeds Python, NumPy and the backend in one call
LABELS = list(range(len(SIGNS)))


def load(data_dir):
    X, y, session = [], [], []
    for label, sign in enumerate(SIGNS):
        for f in sorted(glob.glob(os.path.join(data_dir, sign, "*.npy"))):
            X.append(np.load(f)); y.append(label)
            session.append(int(re.search(r"session(\d+)_", os.path.basename(f)).group(1)))
    return np.array(X), np.array(y), np.array(session)


def summarize(X):
    """Flatten a sequence to mean, std and net change for the classic models."""
    return np.concatenate([X.mean(1), X.std(1), X[:, -1] - X[:, 0]], axis=1)


def build_lstm(n_classes):
    m = keras.Sequential([
        layers.Input((SEQ_LEN, N_FEATURES)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64),
        layers.Dense(64, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def make_callbacks():
    # new objects for every fit (callbacks keep state between runs)
    return [callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8)]


def single_window_ms(model, x, reps=200):
    """Time to classify ONE 30-frame window, as in the live app (after a warm-up call)."""
    x1 = x[:1]
    model.predict_on_batch(x1)
    t0 = time.perf_counter()
    for _ in range(reps):
        model.predict_on_batch(x1)
    return (time.perf_counter() - t0) / reps * 1000


def mcnemar_exact(y, pred_a, pred_b):
    a_ok, b_ok = pred_a == y, pred_b == y
    n01 = int(np.sum(a_ok & ~b_ok)); n10 = int(np.sum(~a_ok & b_ok))
    if n01 + n10 == 0:
        return 1.0
    return binomtest(n01, n01 + n10, 0.5).pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--holdout_session", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=150)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True); os.makedirs("model", exist_ok=True)

    X, y, session = load(args.data)
    if len(X) == 0:
        raise SystemExit("No data found in %s/. Run collect_data.py first." % args.data)
    print("Loaded", X.shape, "sequences;", len(set(y)), "classes; sessions:", sorted(set(session)))

    # 70 / 15 / 15 stratified split
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=SEED)
    pd.DataFrame([[len(Xtr), len(Xva), len(Xte)]], columns=["train", "validation", "test"]
                 ).to_csv("results/split_sizes.csv", index=False)
    print("Split sizes  train/val/test:", len(Xtr), len(Xva), len(Xte))

    rows, preds = [], {}

    # ---- classic baselines ----
    for name, clf in [("Random Forest", RandomForestClassifier(n_estimators=300, random_state=SEED)),
                      ("SVM (RBF)", make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")))]:
        t0 = time.time(); clf.fit(summarize(Xtr), ytr); t_train = time.time() - t0
        t0 = time.time(); p = clf.predict(summarize(Xte)); t_inf = (time.time() - t0) / len(Xte)
        preds[name] = p
        pr, rc, f1, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
        rows.append([name, accuracy_score(yte, p), pr, rc, f1, t_train, t_inf * 1000, len(yte)])

    # ---- LSTM ----
    lstm = build_lstm(len(SIGNS))
    t0 = time.time()
    hist = lstm.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=args.epochs,
                    batch_size=32, callbacks=make_callbacks(), verbose=2)
    t_train = time.time() - t0
    lstm.predict(Xte[:1], verbose=0)                       # warm-up so timing is fair
    t0 = time.time(); p = lstm.predict(Xte, verbose=0).argmax(1); t_inf = (time.time() - t0) / len(Xte)
    preds["LSTM"] = p
    pr, rc, f1, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
    rows.append(["LSTM", accuracy_score(yte, p), pr, rc, f1, t_train, t_inf * 1000, len(yte)])
    lstm.save("model/lstm_sign.keras")

    pd.DataFrame(rows, columns=["model", "accuracy", "precision", "recall", "f1",
                                "train_seconds", "ms_per_sequence", "n_test"]
                 ).round(4).to_csv("results/model_comparison.csv", index=False)
    pd.DataFrame([[single_window_ms(lstm, Xte)]], columns=["lstm_ms_single_window"]
                 ).round(3).to_csv("results/lstm_latency.csv", index=False)

    # per-class report and confusion matrix for the LSTM
    rep = classification_report(yte, preds["LSTM"], labels=LABELS, target_names=SIGNS,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(3).to_csv("results/per_class_lstm.csv")
    cm = confusion_matrix(yte, preds["LSTM"], labels=LABELS)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(SIGNS))); ax.set_xticklabels(SIGNS, rotation=90)
    ax.set_yticks(range(len(SIGNS))); ax.set_yticklabels(SIGNS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=200); plt.close(fig)
    pd.DataFrame(cm, index=SIGNS, columns=SIGNS).to_csv("results/confusion_matrix.csv")

    # training curves
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(hist.history["accuracy"], label="train"); ax[1].plot(hist.history["val_accuracy"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].legend()
    fig.tight_layout(); fig.savefig("results/training_curves.png", dpi=200); plt.close(fig)

    # McNemar tests: LSTM vs each baseline
    out = []
    for base in ["Random Forest", "SVM (RBF)"]:
        out.append([f"LSTM vs {base}", mcnemar_exact(yte, preds["LSTM"], preds[base])])
    pd.DataFrame(out, columns=["comparison", "mcnemar_p"]).to_csv("results/mcnemar.csv", index=False)

    # optional unseen-session check (same person, different recording session)
    if args.holdout_session is not None:
        te_mask = session == args.holdout_session
        if te_mask.sum() == 0 or te_mask.all():
            raise SystemExit("holdout_session %d not usable: found sessions %s"
                             % (args.holdout_session, sorted(set(session))))
        Xa, Xb, ya, yb = train_test_split(X[~te_mask], y[~te_mask], test_size=0.15,
                                          stratify=y[~te_mask], random_state=SEED)
        m2 = build_lstm(len(SIGNS))
        m2.fit(Xa, ya, validation_data=(Xb, yb), epochs=args.epochs, batch_size=32,
               verbose=0, callbacks=make_callbacks())
        acc = accuracy_score(y[te_mask], m2.predict(X[te_mask], verbose=0).argmax(1))
        n_test = int(te_mask.sum())
        pd.DataFrame([[args.holdout_session, acc, n_test, int(round(acc * n_test))]],
                     columns=["held_out_session", "accuracy", "n_test", "n_correct"]
                     ).to_csv("results/session_independent.csv", index=False)
        print("Unseen-session accuracy:", round(acc, 4))
    print(pd.read_csv("results/model_comparison.csv"))


if __name__ == "__main__":
    main()
