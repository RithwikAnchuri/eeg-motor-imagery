"""Save the exploratory figures for Subject 1.

The power spectrum is computed on unfiltered sensorimotor channels so the mu
and beta peaks are visible. Evoked traces use a 1–40 Hz band and a pre-cue
baseline. CSP patterns are fit on the same epochs the classifier uses.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (
    CHANNELS,
    FIGURES,
    PRODUCTION_SUBJECT,
    build_csp,
    iter_runs,
    load_evoked_epochs,
    load_mi_epochs,
    xy_from_epochs,
)
import mne

EVOKED_CHANNELS = ["C3", "Cz", "C4"]


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_psd(subject):
    raws = [raw for _, raw in iter_runs(subject)]
    raw = mne.concatenate_raws(raws)
    spectrum = raw.compute_psd(fmin=1.0, fmax=40.0, picks=CHANNELS, verbose=False)
    fig = spectrum.plot(show=False)
    save_figure(fig, FIGURES / "psd_plot.png")


def plot_evoked(subject):
    epochs = load_evoked_epochs(subject)
    evokeds = {name: epochs[name].average() for name in ("left", "right")}
    fig, axes = plt.subplots(1, len(EVOKED_CHANNELS), figsize=(10, 3.2), sharey=True)
    colors = {"left": "#1f77b4", "right": "#d62728"}
    for ax, channel in zip(axes, EVOKED_CHANNELS):
        for name, evoked in evokeds.items():
            series = evoked.get_data(picks=[channel])[0] * 1e6
            ax.plot(evoked.times, series, color=colors[name], label=name, lw=1.4)
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_title(channel)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude (µV)")
    axes[0].legend(frameon=False)
    fig.suptitle(f"Subject {subject} cue-locked response (1–40 Hz)", fontsize=12)
    fig.tight_layout()
    save_figure(fig, FIGURES / "evoked_response.png")


def plot_csp(subject):
    epochs = load_mi_epochs(subject)
    X, y = xy_from_epochs(epochs)
    csp = build_csp()
    csp.fit(X, y)
    fig = csp.plot_patterns(epochs.info, show=False, components=range(csp.n_components))
    fig.suptitle(
        f"Subject {subject} CSP patterns, 9 sensorimotor channels",
        fontsize=12,
    )
    fig.tight_layout()
    save_figure(fig, FIGURES / "csp_patterns.png")


def main():
    print(f"Exploratory figures for Subject {PRODUCTION_SUBJECT}...")
    plot_psd(PRODUCTION_SUBJECT)
    print(f"Saved {FIGURES / 'psd_plot.png'}")
    plot_evoked(PRODUCTION_SUBJECT)
    print(f"Saved {FIGURES / 'evoked_response.png'}")
    plot_csp(PRODUCTION_SUBJECT)
    print(f"Saved {FIGURES / 'csp_patterns.png'}")


if __name__ == "__main__":
    main()
