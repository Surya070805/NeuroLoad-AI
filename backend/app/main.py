"""Local FastAPI endpoints, recorded WebSocket playback, and dashboard."""

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.websockets import WebSocketState
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from backend.app.deployment import (
    export_active_cnn_onnx,
    list_model_artifacts,
    run_api_benchmark,
)
from backend.app.jobs import TrainingJobManager
from backend.app.replay import RecordedReplay
from backend.app.sessions import session_results, sessions_csv
from backend.app.uploads import UploadRegistry
from ml.datasets.stew_loader import SAMPLE_RATE, SIGNAL_SHAPE
from ml.evaluation.statistics import subject_bootstrap_ci
from ml.features.epoch_features import filter_epochs
from ml.features.physiological import available_physiological_backends
from ml.features.temporal import compute_psd_summary
from ml.inference.lsl_adapter import lsl_status
from ml.preprocessing.continuous import (
    PreprocessingConfig,
    filter_signal,
    preprocess_and_window,
    score_window_quality,
)

Subject = Annotated[int, Query(ge=1)]
Offset = Annotated[int, Query(ge=0)]
Speed = Annotated[float, Query(ge=0.5, le=4)]
Channel = Annotated[int, Query(ge=0, le=13)]

SPA_ROUTES = ("/sessions", "/explorer", "/datasets", "/lab", "/deployment")


class PreprocessingRequest(BaseModel):
    dataset_id: str = Field(default="stew-sample", max_length=64)
    subject_id: int | None = Field(default=None, ge=1)
    offset: int = Field(default=0, ge=0)
    channel: int = Field(default=0, ge=0)
    bandpass_low_hz: float = Field(default=1.0, gt=0)
    bandpass_high_hz: float = Field(default=45.0, gt=0)
    notch_frequency_hz: float | None = Field(default=50.0)
    filter_mode: Literal["offline", "streaming"] = "streaming"
    rereference_car: bool = False
    window_seconds: float = Field(default=2.0, gt=0, le=60.0)
    overlap: float = Field(default=0.5, ge=0.0, lt=1.0)


class TrainingRequest(BaseModel):
    model_name: Literal[
        "dummy", "logistic_regression", "random_forest", "rbf_svm", "hist_gradient_boosting"
    ] = "logistic_regression"
    dataset_id: str = Field(default="synthetic", max_length=64)
    window_seconds: float = Field(default=2.0, gt=0, le=30.0)
    overlap: float = Field(default=0.5, ge=0.0, lt=1.0)
    bandpass_low_hz: float = Field(default=1.0, gt=0)
    bandpass_high_hz: float = Field(default=45.0, gt=0)
    notch_frequency_hz: float | None = Field(default=50.0)
    seed: int = Field(default=42, ge=0, le=1_000_000)


class BenchmarkRequest(BaseModel):
    iterations: int = Field(default=40, ge=10, le=300)
    quantize: bool = True


def create_app(
    data_directory: Path, run_directory: Path, frontend_directory: Path | None = None,
    *, baseline_directory: Path | None = None,
    explanation_directory: Path | None = None,
    forest_directory: Path | None = None,
    loso_directory: Path | None = None,
    uploads_directory: Path | None = None,
    benchmarks_directory: Path | None = None,
) -> FastAPI:
    """Load artifacts at startup and serve recorded playback from a local run."""
    max_upload_mb = int(os.environ.get("MAX_UPLOAD_SIZE_MB", "100"))
    uploads_root = uploads_directory or (data_directory.parent / "uploads")
    benchmarks_root = benchmarks_directory or (run_directory.parent.parent / "benchmarks")
    reports_root = run_directory.parent

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(2)
        app.state.replay = await run_in_threadpool(
            RecordedReplay, data_directory, run_directory, baseline_directory,
            explanation_directory, forest_directory, loso_directory,
        )
        app.state.uploads = UploadRegistry(uploads_root, max_upload_bytes=max_upload_mb * 1024 * 1024)
        app.state.jobs = TrainingJobManager(app.state.uploads, max_workers=1)
        app.state.run_directory = run_directory
        app.state.reports_root = reports_root
        app.state.benchmarks_root = benchmarks_root
        yield

    app = FastAPI(title="NeuroLoad AI", version="0.2.0", lifespan=lifespan)

    cors_origins = os.environ.get("CORS_ORIGINS", "")
    if cors_origins:
        origins = [origin.strip() for origin in cors_origins.split(",") if origin.strip()]
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ready"}

    @app.get("/api/overview")
    def overview() -> dict:
        return app.state.replay.summary()

    @app.get("/api/sessions")
    def session_analysis() -> dict:
        replay = app.state.replay
        try:
            result = session_results(replay.models, replay.subject_rows, replay.epochs.labels)
            return result | {"development_loso": replay.development_loso}
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/api/sessions/export.csv")
    def export_sessions() -> Response:
        return Response(
            sessions_csv(session_analysis()),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="stew-held-out-subjects.csv"'},
        )

    @app.get("/api/replay/epoch")
    def recorded_epoch(subject: Subject, offset: Offset = 0) -> dict:
        replay = app.state.replay
        if offset >= len(replay.subject_rows.get(subject, ())):
            raise HTTPException(404, "No recorded epoch at this subject and offset")
        return replay.frame(subject, offset)

    @app.get("/api/signal/explore")
    def signal_explore(
        subject: Subject,
        offset: Offset = 0,
        channel: Channel = 0,
        filter_mode: Literal["offline", "streaming"] = "streaming",
    ) -> dict:
        """Return raw vs. filtered EEG waveform, Welch PSD, band powers, and quality metrics."""
        replay = app.state.replay
        rows = replay.subject_rows.get(subject, ())
        if offset >= len(rows):
            raise HTTPException(404, "No recorded epoch at this subject and offset")
        row = rows[offset]
        raw_epoch = np.asarray(replay.epochs.signal[row], dtype=np.float32)
        cfg = PreprocessingConfig(
            sampling_hz=float(SAMPLE_RATE),
            bandpass_low_hz=1.0,
            bandpass_high_hz=45.0,
            notch_frequency_hz=None,
            filter_mode=filter_mode,
        )
        if filter_mode == "streaming":
            # Exact causal filter matching model training and live replay.
            filtered_epoch = filter_epochs(raw_epoch[None])[0]
        else:
            filtered_t, _ = filter_signal(raw_epoch.T, cfg)
            filtered_epoch = filtered_t.T.astype(np.float32)
        quality_score, flagged, flags = score_window_quality(raw_epoch, cfg)
        raw_ch = raw_epoch[channel]
        flt_ch = filtered_epoch[channel]
        psd_raw = compute_psd_summary(raw_ch, float(SAMPLE_RATE))
        psd_filtered = compute_psd_summary(flt_ch, float(SAMPLE_RATE))
        return {
            "source": "Recorded STEW",
            "subject_id": subject,
            "offset": offset,
            "epoch_count": len(rows),
            "channel": channel,
            "sampling_hz": SAMPLE_RATE,
            "reference_class": int(replay.epochs.labels[row]),
            "filter_mode": filter_mode,
            "raw": [round(float(v), 4) for v in raw_ch],
            "filtered": [round(float(v), 4) for v in flt_ch],
            "psd_raw": psd_raw,
            "psd_filtered": psd_filtered,
            "quality_score": quality_score,
            "artifact_flagged": flagged,
            "artifact_details": flags,
        }

    @app.get("/api/datasets")
    def list_datasets() -> dict:
        replay = app.state.replay
        total, channels, samples = replay.epochs.signal.shape
        builtin = {
            "id": "stew-sample",
            "name": "MONSTER STEW (built-in recorded)",
            "source": "recorded",
            "source_format": "npy_prewindowed",
            "rows": int(total),
            "channels": int(channels),
            "sampling_hz": SAMPLE_RATE,
            "epoch_seconds": samples / SAMPLE_RATE,
            "subject_count": 48,
            "has_labels": True,
            "label_distribution": {"0": int((replay.epochs.labels == 0).sum()), "1": int((replay.epochs.labels == 1).sum())},
        }
        return {"datasets": [builtin, *app.state.uploads.list_datasets()]}

    @app.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: str) -> dict:
        if dataset_id == "stew-sample":
            replay = app.state.replay
            total, channels, samples = replay.epochs.signal.shape
            return {
                "id": "stew-sample",
                "name": "MONSTER STEW (built-in recorded)",
                "source": "recorded",
                "source_format": "npy_prewindowed",
                "rows": int(total),
                "channels": int(channels),
                "sampling_hz": SAMPLE_RATE,
                "epoch_seconds": samples / SAMPLE_RATE,
                "subject_count": 48,
                "held_out_subjects": len(replay.subject_rows),
                "has_labels": True,
                "label_distribution": {"0": int((replay.epochs.labels == 0).sum()), "1": int((replay.epochs.labels == 1).sum())},
                "notes": "Pre-windowed 2-second epochs. Channel names, amplitude units, and class code meaning remain unconfirmed.",
            }
        try:
            return app.state.uploads.get_metadata(dataset_id)
        except KeyError as error:
            raise HTTPException(404, str(error)) from error

    @app.post("/api/datasets/upload")
    async def upload_dataset(
        file: Annotated[UploadFile, File(...)],
        sampling_hz: float | None = Form(default=None),
    ) -> dict:
        if sampling_hz is not None and (sampling_hz <= 0 or sampling_hz > 10000):
            raise HTTPException(422, "sampling_hz must be between 0 and 10000 Hz")
        payload = await file.read()
        try:
            return await run_in_threadpool(
                app.state.uploads.save_upload,
                file.filename or "",
                payload,
                sampling_hz=sampling_hz,
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    @app.post("/api/preprocessing/run")
    def run_preprocessing(req: PreprocessingRequest) -> dict:
        try:
            if req.dataset_id == "stew-sample":
                replay = app.state.replay
                subject = req.subject_id or next(iter(sorted(replay.subject_rows)))
                rows = replay.subject_rows.get(subject, ())
                if not len(rows) or req.offset >= len(rows):
                    raise HTTPException(404, "No held-out STEW epoch at this subject and offset")
                epoch = np.asarray(replay.epochs.signal[rows[req.offset]], dtype=np.float32)
                if req.channel >= epoch.shape[0]:
                    raise HTTPException(400, f"Channel index {req.channel} out of bounds")
                cfg = PreprocessingConfig(
                    sampling_hz=float(SAMPLE_RATE),
                    bandpass_low_hz=req.bandpass_low_hz,
                    bandpass_high_hz=req.bandpass_high_hz,
                    notch_frequency_hz=req.notch_frequency_hz,
                    filter_mode=req.filter_mode,
                    rereference_car=req.rereference_car,
                    window_seconds=epoch.shape[1] / SAMPLE_RATE,
                    overlap=0.0,
                )
                warnings = cfg.validate()
                filtered_t, _ = filter_signal(epoch.T, cfg)
                filtered = filtered_t.T.astype(np.float32)
                score, flagged, details = score_window_quality(filtered, cfg)
                return {
                    "dataset_id": req.dataset_id,
                    "source": "recorded",
                    "mode": "prewindowed_epoch",
                    "sampling_hz": SAMPLE_RATE,
                    "window_count": 1,
                    "artifact_count": int(flagged),
                    "mean_quality_score": score,
                    "artifact_details": details,
                    "warnings": warnings,
                    "channel": req.channel,
                    "before": [round(float(v), 4) for v in epoch[req.channel]],
                    "after": [round(float(v), 4) for v in filtered[req.channel]],
                }

            recording = app.state.uploads.load_recording(req.dataset_id)
            if req.channel >= recording.signals.shape[1]:
                raise HTTPException(400, f"Channel index {req.channel} out of bounds")
            cfg = PreprocessingConfig(
                sampling_hz=recording.sampling_hz,
                bandpass_low_hz=req.bandpass_low_hz,
                bandpass_high_hz=req.bandpass_high_hz,
                notch_frequency_hz=req.notch_frequency_hz,
                filter_mode=req.filter_mode,
                rereference_car=req.rereference_car,
                window_seconds=req.window_seconds,
                overlap=req.overlap,
            )
            segmented = preprocess_and_window(
                recording.signals, cfg, labels=recording.labels, subjects=recording.subject_ids
            )
            preview_len = min(len(recording.signals), int(round(recording.sampling_hz * req.window_seconds)))
            filtered_preview, _ = filter_signal(recording.signals[:preview_len], cfg)
            return {
                "dataset_id": req.dataset_id,
                "source": "uploaded",
                "mode": "continuous_windowed",
                "sampling_hz": recording.sampling_hz,
                "window_count": int(len(segmented.windows)),
                "artifact_count": int(segmented.artifact_flags.sum()),
                "mean_quality_score": round(float(segmented.quality_scores.mean()), 4),
                "warnings": list(segmented.warnings),
                "channel": req.channel,
                "before": [round(float(v), 4) for v in recording.signals[:preview_len, req.channel]],
                "after": [round(float(v), 4) for v in filtered_preview[:, req.channel]],
            }
        except KeyError as error:
            raise HTTPException(404, str(error)) from error
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    @app.get("/api/models")
    def list_models() -> dict:
        replay = app.state.replay
        return {
            "models": [
                {
                    "id": name,
                    "validation": result["validation"],
                    "held_out": result["held_out"],
                }
                for name, result in replay.models.items()
            ],
            "training_history": replay.report.get("history", []),
        }

    @app.get("/api/models/{model_id}/metrics")
    def model_metrics(model_id: str) -> dict:
        replay = app.state.replay
        if model_id not in replay.models:
            raise HTTPException(404, f"Model '{model_id}' not found in active comparison")
        entry = replay.models[model_id]
        return {
            "id": model_id,
            "validation": entry["validation"],
            "held_out": entry["held_out"],
            "held_out_per_subject": entry.get("held_out_per_subject", []),
        }

    @app.get("/api/evaluation/statistics")
    def evaluation_statistics() -> dict:
        """Compute subject-level bootstrap 95% CIs from actual per-subject accuracies."""
        replay = app.state.replay
        held_out_ci: dict[str, dict] = {}
        for name, result in replay.models.items():
            entries = result.get("held_out_per_subject", [])
            if len(entries) >= 2:
                held_out_ci[name] = subject_bootstrap_ci([e["accuracy"] for e in entries])
        loso_ci: dict[str, dict] = {}
        if replay.development_loso is not None:
            for model_name in replay.development_loso["models"]:
                scores = [row["accuracy"][model_name] for row in replay.development_loso["subjects"]]
                if len(scores) >= 2:
                    loso_ci[model_name] = subject_bootstrap_ci(scores)
        return {
            "method": "subject_level_percentile_bootstrap",
            "confidence": 0.95,
            "held_out_subject_accuracy_ci": held_out_ci,
            "development_loso_subject_accuracy_ci": loso_ci or None,
        }

    @app.get("/api/multimodal/status")
    def multimodal_status() -> dict:
        """Report honest availability of optional physiological and LSL hardware adapters."""
        return {
            "dataset_note": "Bundled STEW dataset is EEG-only. Peripheral modalities are optional extensions.",
            "physiological": available_physiological_backends(),
            "lsl": lsl_status(),
            "fusion_architectures": ["EarlyFusionNet", "LateFusionNet", "AttentionFusionNet"],
        }

    @app.post("/api/training/start")
    def start_training(req: TrainingRequest) -> dict:
        try:
            return app.state.jobs.start_job(
                model_name=req.model_name,
                dataset_id=req.dataset_id,
                window_seconds=req.window_seconds,
                overlap=req.overlap,
                bandpass_low_hz=req.bandpass_low_hz,
                bandpass_high_hz=req.bandpass_high_hz,
                notch_frequency_hz=req.notch_frequency_hz,
                seed=req.seed,
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    @app.get("/api/training/jobs")
    def list_training_jobs() -> dict:
        return {"jobs": app.state.jobs.list_jobs()}

    @app.get("/api/training/{job_id}/status")
    def training_status(job_id: str) -> dict:
        try:
            return app.state.jobs.get_job(job_id)
        except KeyError as error:
            raise HTTPException(404, str(error)) from error

    @app.get("/api/deployment/artifacts")
    def deployment_artifacts() -> dict:
        return list_model_artifacts(app.state.reports_root, app.state.benchmarks_root)

    @app.post("/api/deployment/export")
    async def deployment_export() -> dict:
        try:
            return await run_in_threadpool(export_active_cnn_onnx, app.state.run_directory)
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error
        except Exception as error:
            raise HTTPException(500, f"ONNX export failed: {error}") from error

    @app.post("/api/deployment/benchmark")
    async def deployment_benchmark(req: BenchmarkRequest | None = None) -> dict:
        if req is None:
            req = BenchmarkRequest()
        try:
            return await run_in_threadpool(
                run_api_benchmark,
                app.state.run_directory,
                app.state.benchmarks_root,
                iterations=req.iterations,
                quantize=req.quantize,
            )
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error
        except Exception as error:
            raise HTTPException(500, f"Benchmark failed: {error}") from error

    @app.get("/api/explainability/global")
    def global_importance() -> dict:
        importance = app.state.replay.feature_importance
        if importance is None:
            raise HTTPException(404, "Logistic-regression explainability is unavailable")
        return importance

    @app.get("/api/explainability/random-forest")
    def forest_importance() -> dict:
        importance = app.state.replay.forest_importance
        if importance is None:
            raise HTTPException(404, "Random Forest importance is unavailable")
        return importance

    @app.get("/api/explainability/predict")
    def explain_prediction(subject: Subject, offset: Offset = 0) -> dict:
        replay = app.state.replay
        if replay.explainer is None:
            raise HTTPException(404, "Logistic-regression explainability is unavailable")
        if offset >= len(replay.subject_rows.get(subject, ())):
            raise HTTPException(404, "No recorded epoch at this subject and offset")
        return replay.explain_epoch(subject, offset)

    @app.websocket("/ws/stream")
    async def stream(
        websocket: WebSocket, subject: Subject, offset: Offset = 0, speed: Speed = 1,
    ) -> None:
        replay = app.state.replay
        count = len(replay.subject_rows.get(subject, ()))
        await websocket.accept()
        if not count or offset > count:
            await websocket.send_json({"type": "error", "message": "Unknown subject or epoch offset"})
            await websocket.close(code=1008)
            return

        period = SIGNAL_SHAPE[-1] / SAMPLE_RATE / speed
        loop = asyncio.get_running_loop()
        try:
            for index in range(offset, count):
                deadline = loop.time() + period
                frame = await run_in_threadpool(replay.frame, subject, index)
                await websocket.send_json(frame)
                # Waiting for a receive lets pause, stop and page navigation close the stream promptly.
                remaining = max(0, deadline - loop.time())
                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=remaining)
                except TimeoutError:
                    continue
                if message["type"] == "websocket.disconnect":
                    return
                await websocket.close(code=1008, reason="Playback uses query parameters")
                return
            await websocket.send_json({"type": "complete", "offset": count})
        except WebSocketDisconnect:
            return
        finally:
            if (
                websocket.application_state == WebSocketState.CONNECTED
                and websocket.client_state != WebSocketState.DISCONNECTED
            ):
                try:
                    await websocket.close()
                except (WebSocketDisconnect, RuntimeError):
                    pass

    if frontend_directory is not None:
        for route in SPA_ROUTES:
            def _spa_handler() -> FileResponse:
                return FileResponse(frontend_directory / "index.html")
            app.add_api_route(route, _spa_handler, methods=["GET"], include_in_schema=False)

        app.mount("/", StaticFiles(directory=frontend_directory, html=True), name="dashboard")
    return app
