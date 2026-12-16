#!/usr/bin/env python3
"""
M009 Macrel — Path B: score peptides with the SHIPPED ONNX artifact (FAIReR steps 5, 6).

Extracted from M009_Macrel_AMP_Reproduction-2.ipynb (cell 10). This is what a third
party using the distributed model actually gets: a serialized ONNX graph has no access
to the training-time out-of-bag information that Table 1 depends on, so this path
cannot reproduce Table 1 by construction. See README findings 1 and 2.

Input : one or more FASTA files of peptides (or a folder of them).
Output: CSV with sequence id, AMP probability and predicted label (prob > 0.5 = AMP).

Usage:
    python src/predict.py --model weights/AMP.onnx.gz \
        --input examples/pep8.faa --output /out/predictions.csv

    # with AMP_/NAMP_-prefixed ids (the Xiao benchmark), also report metrics:
    python src/predict.py --input data/AMP.test.faa.gz --output /out/test.csv --evaluate
"""
import argparse, gzip
from pathlib import Path

import numpy as np
import onnxruntime as rt
import pandas as pd

from macrel.AMP_features import fasta_features

FASTA_SUFFIXES = (".faa", ".fa", ".fasta", ".faa.gz", ".fa.gz", ".fasta.gz")


def load_session(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        return rt.InferenceSession(f.read(), providers=["CPUExecutionProvider"])


def score(session, df):
    """Run the ONNX graph. Output names are read from the graph rather than assumed,
    because skl2onnx naming has changed across versions and guessing fails silently."""
    input_name = session.get_inputs()[0].name
    label_name, prob_name = (o.name for o in session.get_outputs()[:2])

    X = df.iloc[:, 2:].values.astype(np.float32)
    _, amp_prob = session.run([label_name, prob_name], {input_name: X})

    # skl2onnx emits either a list of {class: prob} dicts (ZipMap) or a plain 2D array.
    if isinstance(amp_prob, list):
        amp_prob_pos = np.array([p["AMP"] for p in amp_prob])
    else:
        amp_prob_pos = np.asarray(amp_prob)[:, 0]   # classes_ sorted: AMP, NAMP
    return amp_prob_pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/AMP.onnx.gz")
    ap.add_argument("--input", nargs="+", required=True, help="FASTA file(s) or a folder")
    ap.add_argument("--output", default="out/predictions.csv")
    ap.add_argument("--evaluate", action="store_true",
                    help="sequence ids are AMP_*/NAMP_* — also report metrics")
    a = ap.parse_args()

    files = []
    for p in map(Path, a.input):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.name.endswith(FASTA_SUFFIXES))
        else:
            files.append(p)
    if not files:
        raise SystemExit("no FASTA files found")

    session = load_session(a.model)
    print(f"ONNX inputs:  {[(i.name, i.shape) for i in session.get_inputs()]}")
    print(f"ONNX outputs: {[o.name for o in session.get_outputs()]}")

    frames = []
    for f in files:
        df = fasta_features(str(f))
        amp_prob_pos = score(session, df)
        frames.append(pd.DataFrame({
            "sequence_id": df.index,
            "AMP_probability": amp_prob_pos,
            "prediction": np.where(amp_prob_pos > 0.5, "AMP", "NAMP"),
        }))
        print(f"{f.name}: scored {len(df)} sequence(s)")

    out = pd.concat(frames, ignore_index=True)

    if a.evaluate:
        from sklearn.metrics import (accuracy_score, matthews_corrcoef,
                                     precision_score, recall_score)
        y_true = out["sequence_id"].map(lambda ix: ix.split("_")[0])
        if not set(y_true) <= {"AMP", "NAMP"}:
            raise SystemExit("--evaluate needs AMP_*/NAMP_* sequence ids")
        y_pred = out["prediction"]
        print("\n=== Path B: shipped ONNX, pure inference (NO OOB correction) ===")
        for k, v in dict(
                Accuracy=accuracy_score(y_true, y_pred),
                Sensitivity=recall_score(y_true, y_pred, pos_label="AMP"),
                Specificity=recall_score(y_true, y_pred, pos_label="NAMP"),
                Precision=precision_score(y_true, y_pred, pos_label="AMP"),
                MCC=matthews_corrcoef(y_true, y_pred)).items():
            print(f"{k}: {v:.4f}")
        print("NOTE: most of this benchmark is inside the ONNX model's own training set,\n"
              "so these figures are inflated by overlap, not comparable to Table 1.")

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, index=False)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
