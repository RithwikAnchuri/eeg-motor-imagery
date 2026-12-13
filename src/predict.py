"""Classify one subject's imagery epochs with the saved Subject 1 model.

Usage:
    python src/predict.py
    python src/predict.py 2
"""

import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (
    CLASS_NAMES,
    MODEL_PATH,
    PRODUCTION_SUBJECT,
    load_mi_epochs,
    xy_from_epochs,
)


def main():
    subject = int(sys.argv[1]) if len(sys.argv) > 1 else PRODUCTION_SUBJECT
    if not MODEL_PATH.exists():
        raise SystemExit(f"Missing {MODEL_PATH}. Run python src/train.py first.")

    model = joblib.load(MODEL_PATH)
    X, y = xy_from_epochs(load_mi_epochs(subject))
    predicted = model.predict(X)
    accuracy = (predicted == y).mean() * 100

    print(f"Subject {subject}: {len(y)} trials")
    for code, name in enumerate(CLASS_NAMES):
        count = int((predicted == code).sum())
        print(f"Predicted {name}: {count}")
    print(f"Agreement with true labels: {accuracy:.2f}%")
    if subject == PRODUCTION_SUBJECT:
        print(
            "Subject 1 was used to fit model.pkl, so this number is in-sample. "
            "The cross-validation accuracy in metrics.txt is the performance figure."
        )
    else:
        print(
            "This model was fit only on Subject 1. Agreement on another subject "
            "is a cross-subject check, not the within-subject cross-validation score."
        )


if __name__ == "__main__":
    main()
