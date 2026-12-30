# Dataset Documentation

## Primary Dataset: MONSTER STEW Export

- **Source:** [monster-monash/STEW](https://huggingface.co/datasets/monster-monash/STEW)
- **Recorded revision:** `923edf62979de38b907b2c2ad684e3b734126bee`
- **Original paper:** Lim et al. (2018), *STEW: Simultaneous Task EEG Workload Data Set*, IEEE TNSRE.
- **License (upstream export):** CC BY 4.0 (verify upstream terms before redistribution).
- **Shape:** `STEW_X.npy` = `(28512, 14, 256)` `float32`, `STEW_y.npy` = `(28512,)` `int64`.
- **Subjects:** 48 subjects (`1..48`), exactly 594 pre-windowed epochs per subject.
- **Sampling rate:** 128 Hz (2.0-second epochs, Nyquist = 64 Hz).
- **Classes:** Balanced binary labels (`0` = 14,256, `1` = 14,256).

### Known Limitations & Unverified Fields

- The numeric mapping of `0`/`1` to low/high workload, exact exported channel order, amplitude units, and full upstream preprocessing are **not** explicitly confirmed in `STEW_metadata.npy`. Reports therefore display neutral labels (`Class 0`, `Class 1`, `Channel 1..14`).
- This export does **not** contain ECG, PPG, EDA, skin temperature, IMU, NASA-TLX, continuous timestamps, or raw session ratings.
- `data/stew/` is excluded from Git via `.gitignore`.

### Manual Placement Instructions

Place the following files in `data/stew/`:
- `STEW_X.npy`
- `STEW_y.npy`
- `STEW_metadata.npy` (converted once via `python -m scripts.train_baseline --prepare-subject-ids` into pickle-free `STEW_subject_ids.npy`).

## Uploaded Continuous Recordings (CSV, Parquet, HDF5)

Uploads are validated without pickle execution:
- Allowed extensions: `.csv`, `.parquet`, `.h5`, `.hdf5` (HDF5 requires optional `h5py`).
- Numeric columns other than reserved names (`subject_id`, `session_id`, `label`, `timestamp`, `workload_score`) are treated as EEG channels.
- Sampling frequency is read from the form/HDF5 attribute or inferred from `timestamp` diffs (defaulting to 128 Hz if absent).
- Files with >25% missing/non-finite signal samples are rejected.

## Synthetic Data

`ml/datasets/synthetic.py` generates deterministic multi-subject simulated EEG exclusively for automated tests, background-worker smoke runs, and UI demonstrations. Synthetic metrics are always labeled as simulated and are never mixed with recorded STEW evaluations.
