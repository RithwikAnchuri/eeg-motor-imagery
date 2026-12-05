# EEG Motor Imagery Classification

Classify imagined left-hand versus right-hand movement from scalp EEG. A common spatial pattern (CSP) transform turns each trial into log-variance features, and linear discriminant analysis (LDA) separates the two classes.

The recordings are the [PhysioNet EEG Motor Movement/Imagery Database](https://physionet.org/content/eegmmidb/1.0.0/). Runs 4, 8, and 12 are the imagery task: annotation **T1** is the left fist and **T2** is the right fist. Each subject used here has 45 trials.

`src/pipeline.py` is the single definition of the channels, band, epoch window, labels, and classifier. Exploration, cross-validation, the saved model, and prediction all import it.

## Method

| Step | Setting |
| --- | --- |
| Channels | FC3, FC4, C3, C1, Cz, C2, C4, CP3, CP4 |
| Classifier band | 7–30 Hz (mu and beta) |
| Classifier window | 0.5–2.5 s after the imagery cue |
| CSP | 4 components, log variance, alternate order |
| Classifier | LDA |
| Validation | Stratified 5-fold within subject, shuffled, seed 42 |

The cue starts a four-second imagery period. The 0.5–2.5 s window stays inside that period and leaves out the immediate visual response to the cue.

The power-spectrum figure is computed on unfiltered sensorimotor channels, so the mu peak stays visible. The evoked figure uses 1–40 Hz and a −0.5–0 s baseline. Those plots are deliberately not passed through the 7–30 Hz classifier filter.

Folds draw trials from the same three runs. The score is within-subject accuracy on about nine held-out trials per fold, so it moves in steps of about 11 percentage points. It is not an estimate for a new recording session or a new person.

`model.pkl` is fit on every Subject 1 trial after that cross-validation. The performance number for Subject 1 is the cross-validation accuracy below. Applying the saved file to Subject 1 again is an in-sample check (93.33% agreement on this fit).

## Results

| Subject | Mean CV accuracy | Fold SD | Majority-class baseline |
| --- | ---: | ---: | ---: |
| 1 | 77.78% | 7.03% | 51.11% |
| 2 | 88.89% | 7.03% | 51.11% |
| 3 | 42.22% | 10.89% | 51.11% |
| 4 | 48.89% | 11.33% | 51.11% |
| 5 | 68.89% | 8.31% | 53.33% |
| Average | 65.33% |  |  |

The average is the unweighted mean of the five subject means. Subjects 3 and 4 do not beat the majority baseline. The same pipeline is fit separately for each person; a Subject 1 model agrees with Subject 2's labels on 60% of trials, which is below Subject 2's own cross-validation score.

Fold-level tables are in [`results/cv_summary.txt`](results/cv_summary.txt). The Subject 1 production report is [`metrics.txt`](metrics.txt).

## Figures

Subject 1. The CSP maps are interpolated from the nine channels listed above.

![Sensorimotor power spectrum](figures/psd_plot.png)

![Cue-locked responses at C3, Cz, and C4](figures/evoked_response.png)

![CSP spatial patterns](figures/csp_patterns.png)

## Layout

- `src/pipeline.py` — loading, CSP + LDA, and cross-validation
- `src/explore.py` — writes the three figures
- `src/features.py` — subjects 1–5, writes `results/cv_summary.txt`
- `src/train.py` — Subject 1 model (`model.pkl`) and `metrics.txt`
- `src/predict.py` — apply `model.pkl` to one subject

## Setup

Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

MNE downloads the EDF files into the local MNE data directory on first use. These commands only need subjects 1–5, runs 4, 8, and 12. Run them from the repository root:

```bash
python src/explore.py
python src/features.py
python src/train.py
python src/predict.py
python src/predict.py 2
```

`model.pkl` is a joblib pickle of the scikit-learn pipeline. Load this repository's artifact with the versions in `requirements.txt`.

## Data

Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., and Wolpaw, J.R. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043.

Goldberger, A.L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220.

Recordings: https://physionet.org/content/eegmmidb/1.0.0/
