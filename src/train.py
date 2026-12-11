"""Fit the Subject 1 CSP + LDA model and write its evaluation report.

The saved pipeline is fit on every Subject 1 imagery trial. The accuracy in
metrics.txt is stratified cross-validation, not accuracy on that full fit.
"""

import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (
    CHANNELS,
    CLASS_NAMES,
    METRICS_PATH,
    MODEL_PATH,
    MU_BETA,
    N_CSP,
    N_SPLITS,
    PRODUCTION_SUBJECT,
    RANDOM_STATE,
    RUNS,
    TMAX,
    TMIN,
    build_pipeline,
    class_counts,
    evaluate,
    load_mi_epochs,
    xy_from_epochs,
)


def main():
    subject = PRODUCTION_SUBJECT
    print(f"Evaluating and training Subject {subject}...")
    epochs = load_mi_epochs(subject)
    X, y = xy_from_epochs(epochs)
    result = evaluate(X, y)
    scores = result["scores"]
    left, right = class_counts(y)

    pipeline = build_pipeline()
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)

    loaded = joblib.load(MODEL_PATH)
    if loaded.predict(X).shape != y.shape:
        raise RuntimeError("Saved model did not reload into a working predictor.")

    mean_acc = scores.mean() * 100
    baseline = result["baseline"].mean() * 100
    report = f"""EEG Motor Imagery Classification Metrics
=========================================
Model: CSP ({N_CSP} components, alternate order, log variance) + LDA
Dataset: PhysioNet EEGBCI, Subject {subject}, runs {", ".join(map(str, RUNS))}
Task: imagined left vs right fist (T1 = left, T2 = right)
Channels: {", ".join(CHANNELS)}
Band: {MU_BETA[0]:.0f}–{MU_BETA[1]:.0f} Hz
Window: {TMIN:.1f}–{TMAX:.1f} s from imagery cue onset
Trials: {len(y)} ({left} {CLASS_NAMES[0]}, {right} {CLASS_NAMES[1]})

Validation: stratified {N_SPLITS}-fold, shuffle, seed {RANDOM_STATE}
Fold accuracy: {", ".join(f"{score * 100:.2f}%" for score in scores)}
Mean CV accuracy: {mean_acc:.2f}%
Fold SD: {scores.std() * 100:.2f}%
Majority-class baseline (same folds): {baseline:.2f}%

Confusion matrix (rows true, columns predicted; left then right):
{result["cm"]}

{result["report"].rstrip()}

Artifact: {MODEL_PATH.name} fit on all Subject {subject} trials after the cross-validation above.
Do not read predictions on Subject {subject} as an independent test score.
"""
    METRICS_PATH.write_text(report, encoding="utf-8")
    print(f"Mean CV accuracy: {mean_acc:.2f}%")
    print(f"Majority-class baseline: {baseline:.2f}%")
    print(f"Saved {MODEL_PATH}")
    print(f"Wrote {METRICS_PATH}")


if __name__ == "__main__":
    main()
