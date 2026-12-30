# Model Card — NeuroLoad AI

## Model Details

NeuroLoad AI evaluates classical and deep learning classifiers on the 14-channel, 2-second pre-windowed MONSTER STEW EEG export (`128 Hz`):

- **Classical ML (on 140 causal-bandpass Welch spectral features):** Dummy majority baseline, Logistic Regression, Random Forest, RBF SVM, Histogram Gradient Boosting (both fixed and subject-CV tuned).
- **Deep Learning (on causal-bandpass EEG `[batch, 14, 256]`):** 1D-CNN (`EpochCNN`), EEGNet-style network (`EpochEEGNet`), and projected LSTM (`EpochLSTM`).

## Intended Use & Out-of-Scope Uses

- **Intended use:** Research prototype demonstrating reproducible EEG signal processing, leak-free subject-wise evaluation, explainability, and local CPU/ONNX deployment.
- **Out-of-scope:** **Not** a clinically validated, medical, or aviation safety-certified monitoring system. Do not use for diagnostic, hiring, safety-critical, or operational human-factors decisions.

## Validation Strategy (Leakage Prevention)

- Primary split (`split.json`, seed `42`): **28 train**, **10 validation**, **10 held-out test** subjects out of 48.
- No subject appears in more than one partition, preventing both subject-identity leakage and overlapping-window leakage.
- Scalers and hyperparameters are fitted strictly inside development folds (`StratifiedGroupKFold` / `GroupShuffleSplit`).
- Additional development-cohort Leave-One-Subject-Out (LOSO) validation runs via `scripts/validate_loso.py`.

## Measured Held-Out Performance (10 Unseen Subjects, 5,940 Epochs)

| Model | Variant | Balanced Accuracy | Macro F1 | ROC AUC |
|---|---|---:|---:|---:|
| Dummy (majority) | Fixed | 50.0% | 0.333 | 0.500 |
| Logistic Regression | Fixed | 79.7% | 0.797 | 0.875 |
| Logistic Regression | Tuned (`C=0.03`) | **81.3%** | — | **0.890** |
| RBF SVM | Fixed | 75.7% | 0.754 | 0.867 |
| RBF SVM | Tuned (`C=1.0`, `gamma=0.00357`) | 78.9% | — | 0.882 |
| Histogram Gradient Boosting | Fixed | 75.7% | 0.754 | 0.867 |
| Histogram Gradient Boosting | Tuned (`max_iter=150`, `max_leaf_nodes=31`) | 76.0% | — | 0.869 |
| Random Forest | Fixed | 75.3% | 0.751 | 0.854 |
| Random Forest | Tuned (`max_depth=20`, `min_samples_leaf=3`) | 75.2% | — | 0.854 |
| EEGNet | Fixed (2 epochs) | 76.5% | 0.762 | 0.837 |
| LSTM | Fixed (8 epochs) | 75.7% | 0.757 | 0.822 |
| 1D-CNN | Fixed (6 epochs) | 69.5% | 0.690 | 0.794 |

*Source:* `artifacts/reports/stew-neural-20261229T133318168765Z/README.md` and `artifacts/reports/stew-tuning-20261229T140903479355Z/README.md`.

## Ethical & Scientific Considerations

- Explainability (SHAP / RF importance) reflects **statistical model associations**, not causal neurophysiological or clinical explanations.
- Subject-to-subject EEG variability is substantial; always inspect per-subject accuracy in Session Analysis alongside aggregate metrics.
- Dataset lacks demographic metadata, so fairness across age, sex, handedness, or hardware cannot be evaluated.
