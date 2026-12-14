# EEG Motor Imagery Classification

Can scalp EEG tell whether someone is imagining moving their left hand or their right? This project tests common spatial patterns (CSP) with linear discriminant analysis (LDA) on five people from the [PhysioNet EEG Motor Movement/Imagery Database](https://physionet.org/content/eegmmidb/1.0.0/).

## Method

- Imagery runs 4, 8 and 12 (45 trials per person)
- 9 sensorimotor channels, 7–30 Hz, 0.5–2.5 s after the cue
- CSP (4 components, log variance), then LDA
- Stratified 5-fold cross-validation within each person (seed 42)

## Results

| Subject | Mean accuracy | Fold SD | Majority-class baseline |
| --- | ---: | ---: | ---: |
| 1 | 77.8% | 7.0% | 51.1% |
| 2 | 88.9% | 7.0% | 51.1% |
| 3 | 42.2% | 10.9% | 51.1% |
| 4 | 48.9% | 11.3% | 51.1% |
| 5 | 68.9% | 8.3% | 53.3% |

The mean across people is 65.3%. Subjects 3 and 4 do not beat the baseline. Fold-level output is in [`results/cv_summary.txt`](results/cv_summary.txt).

## Limitations

- Each test fold has only 9 trials, so one trial moves a fold's score by 11 points.
- Folds mix trials from the same recording runs, so this does not estimate accuracy on a new session or a new person.
- Five people is a small sample of the database.

## Figures (Subject 1)

![Sensorimotor power spectrum](figures/psd_plot.png)

![Cue-locked responses at C3, Cz and C4](figures/evoked_response.png)

![CSP spatial patterns](figures/csp_patterns.png)

## Run it

Python 3.13.

```bash
pip install -r requirements.txt
python src/evaluate.py   # cross-validation, writes results/cv_summary.txt
python src/explore.py    # figures
```

MNE downloads the recordings on first use.

## Data

- Schalk et al. (2004). BCI2000: a general-purpose brain-computer interface system. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043.
- Goldberger et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220.

<sub>Developed with AI assistance.</sub>
