"""Shared motor-imagery loading, features, and evaluation.

Every script imports this module so the channel set, frequency band, epoch
window, event labels, and classifier stay the same from exploration through
the saved model.

PhysioNet EEGBCI runs 4, 8, and 12 are imagined opening and closing of the
left or right fist. Annotation T1 is the left fist and T2 is the right fist.
The cue marks the start of a four-second imagery period, so classification
uses 0.5–2.5 s (inside the task, after the visual cue onset).
"""

import warnings
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline

mne.set_log_level("ERROR")
# Events are copied off the annotations before runs are concatenated.
warnings.filterwarnings(
    "ignore",
    message="Concatenation of Annotations within Epochs is not supported yet.*",
    category=RuntimeWarning,
)

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "model.pkl"
METRICS_PATH = ROOT / "metrics.txt"

# Imagery runs only. Runs 3/7/11 are executed movement; 6/10/14 are fists/feet.
RUNS = [4, 8, 12]
EVAL_SUBJECTS = [1, 2, 3, 4, 5]
PRODUCTION_SUBJECT = 1

# Sensorimotor channels around the hand areas (C3/C4) and the midline.
CHANNELS = ["FC3", "FC4", "C3", "C1", "Cz", "C2", "C4", "CP3", "CP4"]

# Mu and beta rhythms used by the classifier.
MU_BETA = (7.0, 30.0)
# Wider band for evoked plots so the cue response is not filtered out.
EVOKED_BAND = (1.0, 40.0)

TMIN = 0.5
TMAX = 2.5
EVOKED_TMIN = -0.5
EVOKED_TMAX = 2.5
EVOKED_BASELINE = (-0.5, 0.0)

# Numeric codes are local to this project. The names are what PhysioNet uses.
EVENT_CODES = {"T1": 2, "T2": 3}
EVENT_ID = {"left": 2, "right": 3}
CLASS_NAMES = ["Left Hand", "Right Hand"]

N_CSP = 4
N_SPLITS = 5
RANDOM_STATE = 42


def iter_runs(subject):
    """Yield ``(run, raw)`` for one subject's left/right imagery runs."""
    files = eegbci.load_data(subject, RUNS)
    montage = mne.channels.make_standard_montage("standard_1005")
    for run, path in zip(RUNS, files):
        raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
        eegbci.standardize(raw)
        missing = [name for name in CHANNELS if name not in raw.ch_names]
        if missing:
            raise RuntimeError(f"Subject {subject} run {run} is missing {missing}")
        raw.set_montage(montage, verbose=False)
        yield run, raw


def _bandpass(raw, l_freq, h_freq):
    filtered = raw.copy()
    filtered.filter(
        l_freq,
        h_freq,
        fir_design="firwin",
        skip_by_annotation="edge",
        verbose=False,
    )
    return filtered


def _epoch(raw, tmin, tmax, picks, baseline):
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_CODES, verbose=False)
    return mne.Epochs(
        raw,
        events,
        EVENT_ID,
        tmin=tmin,
        tmax=tmax,
        picks=picks,
        baseline=baseline,
        preload=True,
        verbose=False,
    )


def load_epochs(subject, l_freq, h_freq, tmin, tmax, picks, baseline):
    """Load, filter, and concatenate epochs across the three imagery runs."""
    parts = []
    for _, raw in iter_runs(subject):
        parts.append(_epoch(_bandpass(raw, l_freq, h_freq), tmin, tmax, picks, baseline))
    return mne.concatenate_epochs(parts, verbose=False)


def load_mi_epochs(subject):
    """Epochs used by CSP + LDA: mu/beta, sensorimotor channels, imagery window."""
    return load_epochs(
        subject,
        MU_BETA[0],
        MU_BETA[1],
        TMIN,
        TMAX,
        CHANNELS,
        baseline=None,
    )


def load_evoked_epochs(subject):
    """Wider-band epochs for plotting the cue-locked response at C3/Cz/C4."""
    return load_epochs(
        subject,
        EVOKED_BAND[0],
        EVOKED_BAND[1],
        EVOKED_TMIN,
        EVOKED_TMAX,
        CHANNELS,
        baseline=EVOKED_BASELINE,
    )


def xy_from_epochs(epochs):
    """Return CSP input ``X`` and labels (0 = left, 1 = right)."""
    X = epochs.get_data(copy=True)
    codes = epochs.events[:, 2]
    unknown = sorted(set(codes.tolist()) - set(EVENT_ID.values()))
    if unknown:
        raise ValueError(f"Unexpected event codes: {unknown}")
    y = np.where(codes == EVENT_ID["left"], 0, 1).astype(int)
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Expected both left and right imagery classes.")
    return X, y


def build_csp():
    return CSP(
        n_components=N_CSP,
        reg=None,
        log=True,
        norm_trace=False,
        component_order="alternate",
    )


def build_pipeline():
    return make_pipeline(build_csp(), LinearDiscriminantAnalysis())


def make_cv():
    return StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def evaluate(X, y):
    """Stratified trial-wise cross-validation.

    Folds mix trials from the three runs of one subject. That estimates
    within-subject accuracy, not accuracy on a new recording session.
    """
    cv = make_cv()
    scores = cross_val_score(build_pipeline(), X, y, cv=cv, scoring="accuracy")
    y_pred = cross_val_predict(build_pipeline(), X, y, cv=cv)
    baseline = cross_val_score(
        DummyClassifier(strategy="most_frequent"),
        X,
        y,
        cv=cv,
        scoring="accuracy",
    )
    return {
        "scores": scores,
        "y_true": y,
        "y_pred": y_pred,
        "baseline": baseline,
        "cm": confusion_matrix(y, y_pred),
        "report": classification_report(
            y, y_pred, target_names=CLASS_NAMES, digits=3
        ),
    }


def class_counts(y):
    return int(np.sum(y == 0)), int(np.sum(y == 1))
