# NeuroLoad AI — System Architecture

NeuroLoad AI is a local-first, CPU-oriented EEG cognitive workload research platform designed around strict subject-wise validation and transparent reporting.

## High-Level Data Flow

```mermaid
flowchart TD
    A["MONSTER STEW NPY (mmap) / Uploaded CSV, Parquet, HDF5 / Synthetic"] --> B["Dataset Adapters & Validation"]
    B --> C["Preprocessing (Causal Streaming or Offline Zero-Phase)"]
    C --> D["Window Segmentation (skipped for pre-windowed STEW)"]
    D --> E["Spectral & Temporal Feature Extraction"]
    D --> F["PyTorch Models (1D-CNN, EEGNet, LSTM)"]
    E --> G["Classical ML Pipelines (Dummy, LR, RF, SVM, HGB)"]
    G --> H["Subject-Wise Evaluation & Explainability (SHAP / RF)"]
    F --> H
    H --> I["Local Artifact Store (artifacts/reports/)"]
    I --> J["ONNX Export, INT8 Quantization & CPU Benchmark"]
    I --> K["FastAPI + WebSocket + Background Training Worker"]
    K --> L["React + TypeScript Dashboard"]
```

## Layer Responsibilities

- **`ml/datasets/`**: Provenance-checked STEW loader (`stew_loader.py`, pickle disabled), continuous-recording validator (`continuous.py` for CSV/Parquet/HDF5), and deterministic synthetic EEG generator (`synthetic.py`).
- **`ml/preprocessing/`**: Nyquist-validated Butterworth bandpass + optional notch filtering, CAR re-referencing, train-only channel scaling, artifact/quality scoring, and subject-bounded sliding windowing (`continuous.py`). Explicitly separates `streaming` (causal SOS) from `offline` (zero-phase `sosfiltfilt`).
- **`ml/features/`**: Fixed per-epoch causal bandpass + Welch band-power features for STEW (`epoch_features.py`), plus vectorized spectral/temporal/PSD extraction and Parquet export (`temporal.py`).
- **`ml/models/` & `ml/training/`**: Classical scikit-learn pipelines (`classical.py`), PyTorch `EpochCNN`, `EpochEEGNet`, and `EpochLSTM`, strict subject-disjoint splits (`validation.py`), inner-CV tuning (`tuning.py`), and leave-one-subject-out validation (`loso.py`).
- **`ml/explainability/`**: Independent-masking linear SHAP for Logistic Regression (`logistic_shap.py`) and impurity + within-subject permutation importance for Random Forest (`forest_importance.py`).
- **`ml/deployment/`**: CPU latency/throughput/memory benchmarking (`benchmark.py`) and dynamic INT8 ONNX quantization with parity checks (`quantization.py`).
- **`ml/evaluation/`**: Subject-level nonparametric bootstrap 95% CIs and ROC/PR curves (`statistics.py`).
- **`ml/features/physiological.py`, `ml/models/fusion.py`, `ml/inference/lsl_adapter.py`**: Optional Phase 4 multimodal physiological extraction (NeuroKit2/SciPy fallback), Early/Late/Attention fusion with missing-modality masks, and optional `pylsl` live hardware adapter.
- **`backend/app/`**: FastAPI REST & WebSocket server (`main.py`), recorded replay (`replay.py`), session/LOSO cross-checking (`sessions.py`), safe upload registry (`uploads.py`), background training worker (`jobs.py`), and deployment endpoints (`deployment.py`).
- **`frontend/src/`**: React 19 + strict TypeScript + Vite dashboard with six views: EEG Replay (`/`), Signal Explorer (`/explorer`), Datasets & Preprocessing (`/datasets`), Model Lab (`/lab`), Session Analysis (`/sessions`), and Deployment & Benchmarks (`/deployment`), plus dark/light theme toggle.

## Security & Integrity Principles

1. **No untrusted pickle loading**: Routine STEW loading uses `allow_pickle=False` and SHA-256 verification.
2. **No path traversal**: Uploaded files receive server-generated IDs confined to the uploads directory with extension allowlists and size limits.
3. **No subject leakage**: Random window-level splits are disallowed; training/validation/test partitions are grouped by `subject_id`, and scalers fit strictly inside training folds.
4. **Loopback default**: The local server binds to `127.0.0.1` by default and exposes no arbitrary filesystem paths via API parameters.
