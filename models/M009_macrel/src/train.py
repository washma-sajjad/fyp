#!/usr/bin/env python3
"""
M009 Macrel — Path A: retrain the AMP classifier as the authors did (FAIReR steps 1, 3, 4).

Extracted from M009_Macrel_AMP_Reproduction-2.ipynb (cells 4, 6, 8), which follows
train/train-models.py of https://github.com/BigDataBiology/macrel (MIT licence).
Plotting cells dropped; model logic unchanged.

The authors do NOT evaluate by plain prediction on a held-out set. Because the Xiao
et al. (2013) benchmark overlaps heavily with the AmPEP-derived training set, every
test sequence that also appears in training is scored with its out-of-bag prediction
from training; the rest are scored normally. That hybrid is what Table 1 reports, and
it is reproduced here unchanged.

Usage:
    python src/train.py --train data/AMP.train.faa.gz --test data/AMP.test.faa.gz \
        --out weights --results results

Outputs:
    weights/macrel_rf_retrained.joblib   retrained RandomForestClassifier
    results/metrics.json                 Path A metrics + overlap count + environment
"""
import argparse, json, platform, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, matthews_corrcoef, precision_score,
                             recall_score)

from macrel.AMP_features import fasta_features

SEED = 12345          # notebook cell 8 / train-models.py
N_ESTIMATORS = 101    # notebook cell 8 / train-models.py

# Table 1, "Macrel" row (Santos-Junior et al. 2020, PeerJ 8:e10555),
# evaluated on the Xiao et al. (2013) benchmark (920 AMP + 920 non-AMP).
PUBLISHED = dict(Accuracy=0.95, Sensitivity=0.90, Specificity=0.998,
                 Precision=0.998, MCC=0.90)


def features(path):
    """macrel's own 22 features. Column 0 is the sequence, column 1 the AMP/NAMP group."""
    df = fasta_features(path)
    df["group"] = df.index.map(lambda ix: ix.split("_")[0])
    return df


def compute_metrics(y_true, y_pred, positive_label="AMP"):
    return dict(
        Accuracy=accuracy_score(y_true, y_pred),
        Sensitivity=recall_score(y_true, y_pred, pos_label=positive_label),
        Specificity=recall_score(y_true, y_pred, pos_label="NAMP"),
        Precision=precision_score(y_true, y_pred, pos_label=positive_label),
        MCC=matthews_corrcoef(y_true, y_pred),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/AMP.train.faa.gz")
    ap.add_argument("--test", default="data/AMP.test.faa.gz")
    ap.add_argument("--out", default="weights")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    t0 = time.time()

    train_features = features(a.train)
    test_features = features(a.test)
    print(f"train features {train_features.shape}  test features {test_features.shape}")

    metrics = {
        "n_train_amp": int((train_features["group"] == "AMP").sum()),
        "n_train_nonamp": int((train_features["group"] == "NAMP").sum()),
        "n_test_amp": int((test_features["group"] == "AMP").sum()),
        "n_test_nonamp": int((test_features["group"] == "NAMP").sum()),
        "n_features": int(train_features.shape[1] - 2),
        "n_estimators": N_ESTIMATORS,
        "random_state": SEED,
    }

    # --- notebook cell 8, unchanged ---------------------------------------------
    rf_w_oob = RandomForestClassifier(n_estimators=N_ESTIMATORS, oob_score=True,
                                      random_state=SEED, n_jobs=-1)
    rf_w_oob.fit(train_features.iloc[:, 2:], train_features["group"])

    oob_pred = rf_w_oob.classes_[(rf_w_oob.oob_decision_function_.T[1] > .5).astype(int)]
    oob_pred_by_seq = pd.Series(oob_pred, index=train_features.sequence).to_dict()

    xiao_pred = rf_w_oob.predict(test_features.iloc[:, 2:])
    xiao_pred_by_seq = pd.Series(xiao_pred, index=test_features.sequence).to_dict()

    overlap_mask = test_features.sequence.isin(oob_pred_by_seq)
    n_overlap = int(overlap_mask.sum())

    pred_A = test_features.sequence.map(
        lambda seq: oob_pred_by_seq.get(seq, xiao_pred_by_seq[seq]))
    y_true = test_features["group"]
    # ----------------------------------------------------------------------------

    metrics["n_test_overlapping_training"] = n_overlap
    metrics["pct_test_overlapping_training"] = round(100 * n_overlap / len(test_features), 1)
    print(f"{n_overlap} / {len(test_features)} test sequences "
          f"({metrics['pct_test_overlapping_training']}%) also appear in the training set "
          f"and get an OOB-corrected prediction instead of a direct one.")

    metrics["path_A_retrain_with_oob"] = compute_metrics(y_true, pred_A)
    metrics["published_table1"] = PUBLISHED

    print("\n=== Path A: faithful retrain + OOB correction ===")
    for k, v in metrics["path_A_retrain_with_oob"].items():
        print(f"{k}: {v:.4f}")
    print(f"\nPublished (Table 1, Macrel row): {PUBLISHED}")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.results).mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_w_oob, Path(a.out) / "macrel_rf_retrained.joblib")

    metrics["environment"] = {"python": platform.python_version(),
                              "sklearn": sklearn.__version__,
                              "numpy": np.__version__, "pandas": pd.__version__}
    metrics["runtime_s"] = round(time.time() - t0, 1)
    (Path(a.results) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved model -> {a.out}/macrel_rf_retrained.joblib, "
          f"metrics -> {a.results}/metrics.json")


if __name__ == "__main__":
    main()
