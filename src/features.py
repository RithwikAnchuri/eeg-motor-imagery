"""Cross-validate CSP + LDA on subjects 1–5 and save the report."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (
    CLASS_NAMES,
    EVAL_SUBJECTS,
    N_SPLITS,
    RANDOM_STATE,
    RESULTS,
    class_counts,
    evaluate,
    load_mi_epochs,
    xy_from_epochs,
)


def format_subject(subject, y, result):
    left, right = class_counts(y)
    scores = result["scores"]
    lines = [
        f"Subject {subject}",
        f"Trials: {len(y)} ({left} {CLASS_NAMES[0]}, {right} {CLASS_NAMES[1]})",
        f"Stratified {N_SPLITS}-fold accuracy (seed {RANDOM_STATE}): "
        + ", ".join(f"{score * 100:.2f}%" for score in scores),
        f"Mean accuracy: {scores.mean() * 100:.2f}% ± {scores.std() * 100:.2f}%",
        f"Majority-class baseline: {result['baseline'].mean() * 100:.2f}%",
        "Confusion matrix (rows true, columns predicted; left then right):",
        str(result["cm"]),
        "",
        result["report"].strip(),
    ]
    return "\n".join(lines)


def main():
    blocks = []
    means = []
    for subject in EVAL_SUBJECTS:
        print(f"Evaluating Subject {subject}...")
        X, y = xy_from_epochs(load_mi_epochs(subject))
        result = evaluate(X, y)
        block = format_subject(subject, y, result)
        print(block)
        print()
        blocks.append(block)
        means.append(result["scores"].mean() * 100)

    overall = sum(means) / len(means)
    summary = [
        "EEG Motor Imagery Cross-Validation",
        "CSP (4 components, alternate order) + LDA",
        "Band 7–30 Hz, channels FC3 FC4 C3 C1 Cz C2 C4 CP3 CP4, window 0.5–2.5 s",
        "Split: stratified 5-fold within subject, shuffle seed 42",
        "",
        * [block + "\n" for block in blocks],
        "Per-subject mean accuracy:",
        *[
            f"Subject {subject}: {accuracy:.2f}%"
            for subject, accuracy in zip(EVAL_SUBJECTS, means)
        ],
        f"Unweighted average across subjects: {overall:.2f}%",
    ]
    text = "\n".join(summary).rstrip() + "\n"
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "cv_summary.txt"
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")
    print(f"Unweighted average across subjects: {overall:.2f}%")


if __name__ == "__main__":
    main()
