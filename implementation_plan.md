# NeuroLoad AI — Implementation Plan

A constructive, phased engineering plan grounded in the specification ([NeuroLoad AI.txt](NeuroLoad%20AI.txt)) and the actual local environment and dataset inspected on this machine.

---

## 1. Local Environment & Dataset Findings (Verified)

Inspecting the workspace before planning surfaced several concrete facts that directly shape the architecture:

### Existing Dataset (`data/stew/`)

The local Hugging Face cache identifies [monster-monash/STEW at revision 923edf6](https://huggingface.co/datasets/monster-monash/STEW/commit/923edf62979de38b907b2c2ad684e3b734126bee). The signal, target, and metadata SHA-256 hashes match the local revision manifest. The publisher documents CC BY 4.0, 128 Hz, and binary ratings obtained by thresholding the participants' workload scores at 4. The exact numeric code mapping, exported channel order, signal units, and full upstream preprocessing are unconfirmed. Report **class 0** and **class 1**, and use ordinal channel names until those fields are documented. [Export dataset card](https://huggingface.co/datasets/monster-monash/STEW), [original STEW paper](https://doi.org/10.1109/TNSRE.2018.2872924).
- `STEW_X.npy`: shape `(28512, 14, 256)`, `float32` (~408 MB) — **pre-windowed** 14-channel EEG epochs.
- `STEW_X.csv`: ~1.03 GB duplicate CSV (do **not** load by default; use `STEW_X.npy` with `mmap_mode="r"`).
- `STEW_y.npy`: shape `(28512,)`, `int64`, binary labels with 14,256 epochs per code.
- `STEW_metadata.npy`: 0-D object dict with key `subject_id` of shape `(28512,)` — **48 subjects (`1..48`)**, exactly **594 windows per subject**.
- Sample values (first 1,000 epochs): min `-2104.89`, max `3457.23`, mean `0.43`, std `55.72`, no `NaN` detected.
- **No** ECG, PPG, EDA, IMU, NASA-TLX, continuous timestamps, or raw session ratings are present in this dataset.

> [!IMPORTANT]
> At the Emotiv EPOC sampling rate of **128 Hz** (Nyquist = 64 Hz), 256 samples/window equals **2.0-second windows** — not the spec's default 4.0-second window. Because `STEW_X.npy` is already segmented, the dataset adapter must support **two modes**:
> 1. **Pre-windowed mode** (for `data/stew/*.npy`): respects actual epoch length (256 samples / 2.0 s @ 128 Hz), validates filter settings against 64 Hz Nyquist, and skips re-windowing.
> 2. **Continuous recording mode** (later CSV/Parquet/HDF5 support) requires documented sample order and session boundaries, then runs sliding-window segmentation with configurable duration and overlap.

### Local Runtime
| Component | Status | Action |
|---|---|---|
| Python | `3.13.5` verified locally | Docker and CI target Python 3.13. Several pinned dependencies require Python 3.12 or later. |
| Node / npm / Git | `v24.18.0` / `11.16.0` / `2.46.1` | Ready for React + Vite + TypeScript frontend and GitHub Actions. |
| Compute | `torch 2.14.0+cpu` (`cuda: False`) | Design all MVP training, feature extraction, and benchmarking for fast CPU execution. |
| CPU baseline packages | NumPy, SciPy, scikit-learn, joblib, threadpoolctl | Verified imports and a full training run on Windows. Versions are pinned in `requirements-baseline.txt`. |
| Later-phase packages | PyTorch CPU available locally. Remaining dashboard and deployment dependencies need their own install checks. | Pin and verify dependencies when their phase begins. |

---

## 2. Spec Review: Constructive Risks & Corrections

The specification is strong technically, but has a few tensions to resolve cleanly up front:

1. **Timebox the first release.** Deliver the CPU baseline and reproducible evaluation first, then add one CNN, the REST/WebSocket interface, and a small dashboard. Move generic uploads, extra model choices, and the full Model Laboratory to Phase 2.
2. **Preserve export provenance.** Keep the revision and input hashes in the evaluation report. Prefer the publisher's subject-ID CSV or a plain integer NPY. Convert the supplied metadata in a one-time local command limited to the exact reviewed file. Routine loaders must disable pickle.
3. **Use the same preprocessing for training and replay.** Extract baseline features with the same causal filter and initialization on each independent stored epoch. Replay epochs individually. Use stateful causal filters and a matching training path when verified continuous recordings are available. Reserve zero-phase filters for offline visualization.
4. **Freeze the subject split before fitting.** Save disjoint train, validation, and held-out subject IDs, plus train-only grouped CV folds, to JSON. Assert class coverage and reuse the manifest across models. Use validation to choose models and thresholds. Report the held-out set after choices are fixed, with window-level and per-subject metrics.
5. **Bound CPU and memory usage.** Memory-map the NPY signal and extract features in chunks. Start with DummyClassifier and scaled Logistic Regression. Add stronger models after the first measured result.
6. **Align the release gate with the brief.** Include a CLI ONNX export and prediction-parity check for one model before declaring the project acceptance criteria met. Keep quantization, hardware benchmarks, and the deployment page in Phase 3.

---

## 3. Target Architecture

```mermaid
flowchart TD
    subgraph Data ["Data Layer (Local-First)"]
        A1["data/stew/STEW_X.npy (mmap)"] --> B["Dataset Adapters (STEW, Generic CSV/Parquet/HDF5, Synthetic)"]
        A2["Uploaded Files"] --> B
    end

    subgraph ML ["ml/ Package (Framework-Agnostic)"]
        B --> C["Validation & Quality Checks"]
        C --> D["Preprocessing (causal for model inputs)"]
        D --> E["Windowing (skipped if pre-windowed)"]
        E --> F["Feature Extraction (Spectral + Temporal -> Parquet)"]
        E --> G["PyTorch Models (1D-CNN, EEGNet, LSTM)"]
        F --> H["Classical ML Pipelines (Dummy, LR, RF, SVM, HGB)"]
        G --> I["Subject-Wise Validation & Evaluation"]
        H --> I
        I --> J["Artifacts + DuckDB Metadata Registry"]
        J --> K["ONNX Export & CPU Benchmark"]
        J --> L["Inference Engine (Replay / Synthetic / Optional LSL)"]
    end

    subgraph Backend ["backend/ (FastAPI + DuckDB)"]
        M["REST API (/api/*)"]
        N["Background Training Worker"]
        O["WebSocket (/ws/stream)"]
    end

    subgraph Frontend ["frontend/ (React + Vite + TS + Tailwind + Plotly)"]
        P["Interactive Research Dashboard"]
    end

    J --> M
    N --> ML
    L --> O
    M <--> P
    O <--> P
```

### Folder Structure
Follow the spec's layout with minimal extra nesting:
- `configs/` — `preprocessing.yaml`, `training.yaml`, `inference.yaml` (Pydantic-validated).
- `ml/` — reusable Python package (`datasets/`, `preprocessing/`, `features/`, `models/`, `training/`, `evaluation/`, `inference/`, `explainability/`, `deployment/`).
- `backend/` — FastAPI app (`app/main.py`, `app/config.py`, `app/api/`, `app/schemas/`, `app/services/`, `app/workers/`, `app/database/`).
- `frontend/` — React + Vite + strict TypeScript + Tailwind + Lucide + Plotly.
- `scripts/` — CLI entrypoints (`prepare_dataset.py`, `train.py`, `evaluate.py`, `export_onnx.py`, `benchmark.py`).
- `tests/` — `unit/` and `integration/` using deterministic synthetic EEG fixtures.
- `docs/` — `architecture.md`, `dataset.md`, `model_card.md`, `deployment.md`.
- `data/` (`stew/`, `processed/`, `sample/`) & `artifacts/` (`models/`, `reports/`, `benchmarks/`).

---

## 4. Phased Delivery Roadmap

### Phase 1 — Functional EEG MVP

**Phase 1A · CPU baseline and subject-wise evaluation**

- Use Python 3.13.5 for the first verified local run and pin the minimal CPU dependencies. Keep Linux verification on Python 3.13 as a release check.
- Read the bundled EEG and targets with pickle disabled, memory-map the signal, validate the row-aligned subject IDs, and document provenance and limitations.
- Save the seeded three-way subject split and its grouped training folds before fitting. Provide a flag to reuse the saved split. Verify disjointness and class coverage for every partition and fold.
- Apply the same per-epoch causal preprocessing and Welch features across partitions. Compare a majority DummyClassifier and a scaled Logistic Regression. Fit the scaler inside each training fold.
- Generate an evaluation report with class counts, grouped CV statistics, separate validation and held-out metrics, and held-out per-subject results. Save the models and a reproducible CLI command.

**Status** · Phase 1A has run against all 48 available subjects on Windows CPU. The [first report](artifacts/reports/stew-baseline-20261229T130559947860Z/README.md) records a 28-train, 10-validation, and 10-test subject split. The baseline regression tests pass.

**Phase 1B · Recorded replay and initial release**

- Add one CPU 1D-CNN using the same saved subject split, with early stopping on validation subjects. Record the preprocessing configuration with each model.
- Add a deterministic synthetic fixture for integration tests and implement the initial FastAPI endpoints and recorded-epoch WebSocket replay. Check that batch and WebSocket inference agree on the same epoch.
- Build a compact React dashboard for dataset summary, evaluation, and recorded replay. Display the signal source and the verified label semantics.
- Add documented startup commands and run the critical-path tests on CPU. Include a basic CLI ONNX export and prediction-parity check for one model to meet the brief's project acceptance gate.

**Status** · The CPU CNN used the original split and selected six epochs on the validation subjects. On the 10 held-out subjects, balanced accuracy was 69.5% for the CNN, 79.7% for logistic regression, and 50.0% for the majority baseline. The model comparison is in the [CNN report](artifacts/reports/stew-cnn-20261229T131059962311Z/README.md). Recorded playback, the React dashboard, and the CLI ONNX export are implemented. ONNX Runtime matched PyTorch's class on all 5,940 held-out epochs, with a maximum absolute probability difference of about 0.00000122. [ONNX parity results](artifacts/reports/stew-cnn-20261229T131059962311Z/onnx_parity.json).

### Phase 2 — Dataset Uploads, Advanced ML, Explainability & Session Analysis
- Add safe continuous-recording adapters for CSV, Parquet, and HDF5, configurable windowing, and the full Signal Explorer, Dataset and Preprocessing, and Model Laboratory pages.
- Add Random Forest, SVM, and HistGradientBoosting baselines and broader validation strategies such as leave-one-subject-out.
  - The three classical baselines now use the original subject manifest and four training-only grouped folds. Held-out balanced accuracy was 75.3% for Random Forest and 75.7% for both the RBF SVM and histogram gradient boosting. Logistic regression remained ahead at 79.7% on this split. The dashboard combines the classical report with the existing CNN results. [Extended baseline report](artifacts/reports/stew-baseline-20261229T132411510794Z/README.md).
- Add **EEGNet** and **LSTM** PyTorch architectures in `ml/models/`.
  - Both ran on CPU with the original subject split. EEGNet selected two epochs and reached 76.5% held-out balanced accuracy. LSTM selected eight epochs and reached 75.7%. The dashboard shows both alongside the five classical baselines and 1D-CNN. [Eight-model comparison](artifacts/reports/stew-neural-20261229T133318168765Z/README.md).
- Add **hyperparameter tuning** (`tuning.py`) strictly inside inner training folds (never touching held-out test subjects).
  - Classical tuning used four subject-grouped folds within the original 38 development subjects. The four selected configurations were refitted and saved before scoring the original 10 held-out subjects. Logistic regression led at 81.26% balanced accuracy, and RBF SVM gained the most at 3.16 percentage points. [Held-out tuning comparison](artifacts/reports/stew-tuning-20261229T140903479355Z/README.md).
- Add **Explainable AI** (`ml/explainability/`): RF feature importance, permutation importance, SHAP explanations for classical models, band & channel importance aggregation, and local single-window explanations.
  - Logistic regression now has global and per-epoch SHAP explanations in the dashboard. Global importance averages absolute contributions across the held-out epochs. Individual explanations use signed class 1 log-odds contributions referenced to the fitted development-set means.
  - Random Forest importance is available per feature, channel, and frequency band. Impurity importance comes from the fitted trees. Permutation importance uses five within-subject shuffles on the saved held-out split. Channel 13 and theta led both grouped rankings. [Random Forest importance report](artifacts/reports/stew-baseline-20261229T132411510794Z/random_forest_importance.json).
- The Explainable AI dashboard uses `/api/explainability/predict` for individual predictions. The Session Analysis page compares accuracy across the held-out subjects and active comparison models. Its CSV export includes one row per subject and model with epoch counts, class counts, and unrounded accuracy. The table and export use the same saved per-subject results, which are also available as JSON at `/api/sessions`.
- Optional local MLflow tracking integration (file-backed, zero cloud required).

### Phase 3 — Edge AI Optimization, Packaging & CI/CD
- **Extended ONNX Runtime support** (`ml/deployment/onnx_export.py`, `quantization.py`, `benchmark.py`): export trained PyTorch model (1D-CNN / EEGNet) to ONNX, optional dynamic INT8 quantization, prediction consistency check (max abs diff vs. PyTorch), CPU latency / memory / size benchmark.
- Wire `/api/deployment/export`, `/api/deployment/benchmark`, and frontend **Deployment & Benchmarks** page.
- Add `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, and `.github/workflows/ci.yml` (Ruff lint, pytest, ESLint, Vitest, Vite build, Docker config check).
- Write complete `docs/` (`architecture.md`, `dataset.md`, `model_card.md`, `deployment.md` for desktop, Raspberry Pi, Jetson, Intel NUC — clearly marking untested hardware) and `README.md`.

### Phase 4 — Multimodal Physiological & Live Hardware Extensions *(Optional / Modular)*
- Implement `ml/features/physiological.py` with **NeuroKit2** / SciPy for ECG (HR, RMSSD, SDNN), PPG, EDA (tonic/phasic/SCR), skin temperature, and IMU motion magnitude — automatically disabled when unavailable or below quality/duration thresholds.
- Implement `ml/models/fusion.py` (early, late, attention-based fusion with missing-modality masks), validated with clearly labeled synthetic integration tests until a real multimodal dataset is added.
- Add optional Lab Streaming Layer (`pylsl`) adapter in `ml/inference/streaming.py` so the app remains 100% functional without hardware.

---

## 5. Testing & Empirical Verification Matrix

| Category | Key Automated Tests |
|---|---|
| **Data & Validation** | STEW loader shapes/labels, malformed file rejection, missing-channel handling, Nyquist filter rejection |
| **Signal Processing** | Bandpass/notch output sanity, offline vs. causal streaming difference, window dimensions, Welch band-power non-negativity & zero-denominator safety |
| **Leakage Prevention** | Zero subject overlap across train/val/test in `GroupShuffleSplit`/`StratifiedGroupKFold`/`LOSO`; scaler fitted strictly on train fold |
| **Models & Metrics** | Output shapes for Classical + 1D-CNN + EEGNet + LSTM; CPU training smoke test; metric edge cases (single class guard, bootstrap CI) |
| **API & Streaming** | Upload validation, path traversal rejection, background training job lifecycle, WebSocket replay framing, prediction schema |
| **Deployment** | ONNX export succeeds and matches PyTorch probabilities within tolerance (`atol=1e-4`) |
| **Frontend** | `tsc --noEmit`, ESLint, Vitest component/service tests, `vite build` |

---

## 6. Defaults for the First Run

- Python 3.13.5 with minimal pinned CPU dependencies.
- The bundled MONSTER STEW NPY export with 128 Hz, 2-second epochs, and neutral numeric class names.
- Seed 42, an independent held-out subject set, a separate validation subject set, and grouped CV on training subjects.
- The Phase 1A CLI and report are the first milestone. The CNN, dashboard, WebSocket, and minimal ONNX check follow in Phase 1B.

## 7. Project Completion Estimate

The local Windows MVP meets the 13 acceptance checks in [the brief](NeuroLoad%20AI.txt#17-acceptance-criteria). The checks cover startup, data loading and preprocessing, model training, subject separation, real metrics and dashboard data, replay, limitations, ONNX export, critical-path tests, setup documentation, and disclosure of remaining scope.

The tracked release checklist for **Phases 1–3** is **100% complete** (`10 / 10`). Both Compose images built locally. A Linux container smoke test on Python 3.13.18 verified dependency consistency, Nginx configuration, API forwarding, six dashboard routes, and recorded EEG WebSocket replay. The hosted backend, frontend, and Docker jobs passed on the public repository. Optional Phase 4 foundations were tested with deterministic synthetic data. Live sensors and edge devices remain unverified. [Hosted CI run](https://github.com/Surya070805/-NeuroLoad-AI/actions/runs/52676904168)

| Workstream | Status |
|---|---|
| Bundled EEG ingestion, preprocessing, and subject partitioning | Complete |
| Classical and neural training, tuning, and subject-wise evaluation | Complete (38-subject LOSO completed: `artifacts/reports/stew-loso-20261230T025546941429Z/`) |
| Recorded replay, initial dashboard, and ONNX export parity | Complete |
| EEG explainability dashboard | Complete for logistic regression and Random Forest |
| Session Analysis and per-subject CSV export | Complete |
| Continuous-recording uploads, adapters, and configurable windowing | Complete (`ml/datasets/continuous.py`, `ml/preprocessing/continuous.py`, `ml/features/temporal.py`, `backend/app/uploads.py`) |
| Full Signal Explorer, Dataset and Preprocessing, and Model Laboratory workflows | Complete (`/explorer`, `/datasets`, `/lab` + background training worker + dark/light theme) |
| Edge benchmarking, quantization, and deployment interface | Complete (`ml/deployment/`, `scripts/benchmark.py`, `/deployment`; ONNX FP32 0.386 ms mean vs. PyTorch 4.929 ms; INT8 32.9 KB, -60.9% size) |
| Docker, CI, and packaging | Complete. Docker and CI share Python 3.13 and `requirements-app.txt`. Compose forwards `RUN_DIR`, and the built Nginx image routes API, WebSocket, and dashboard requests. |
| Release documentation and cross-platform verification | Complete for the supported release. Local Windows tests, the Linux Compose smoke test, and hosted GitHub Actions passed. |
