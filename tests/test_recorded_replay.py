"""Integration checks against a real STEW run selected by NEUROLOAD_TEST_RUN."""

import csv
import json
import os
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from fastapi.websockets import WebSocketDisconnect

from backend.app.main import create_app
from backend.app.replay import RecordedReplay


@pytest.fixture(scope="module")
def app_client():
    """Start the app with the trained checkpoint and recorded epochs."""
    run = os.environ.get("NEUROLOAD_TEST_RUN")
    if not run:
        pytest.skip("Set NEUROLOAD_TEST_RUN to the trained CNN run directory")
    baseline = os.environ.get("NEUROLOAD_TEST_BASELINE_RUN")
    explanation = os.environ.get("NEUROLOAD_TEST_EXPLAIN_RUN")
    forest = os.environ.get("NEUROLOAD_TEST_FOREST_RUN")
    loso = os.environ.get("NEUROLOAD_TEST_LOSO_RUN")
    with TestClient(create_app(
        Path("data/stew"), Path(run), baseline_directory=Path(baseline) if baseline else None,
        explanation_directory=Path(explanation) if explanation else None,
        forest_directory=Path(forest) if forest else None,
        loso_directory=Path(loso) if loso else None,
    )) as client:
        yield client


def test_recorded_replay_matches_single_epoch_api_and_resumes(app_client):
    overview = app_client.get("/api/overview").json()
    assert overview["source"] == "Recorded STEW"
    assert len(overview["held_out_subjects"]) == 10
    assert {"dummy", "logistic_regression", "1d_cnn"} <= set(overview["models"])
    subject = overview["held_out_subjects"][0]["id"]
    url = f"/ws/stream?subject={subject}&speed=4"
    expected = app_client.get(f"/api/replay/epoch?subject={subject}").json()
    with app_client.websocket_connect(url) as socket:
        actual = socket.receive_json()
        assert actual["offset"] == 0
        assert actual["reference"] == expected["reference"]
        assert actual["prediction"] == expected["prediction"]
        assert actual["signal"] == expected["signal"]
        assert np.asarray(actual["signal"]).shape == (14, 256)
        np.testing.assert_allclose(actual["probabilities"], expected["probabilities"], atol=1e-7)
        assert socket.receive_json()["offset"] == 1
    with app_client.websocket_connect(f"{url}&offset=2") as socket:
        assert socket.receive_json()["offset"] == 2


def test_end_of_replay_and_invalid_subject(app_client):
    subject = app_client.get("/api/overview").json()["held_out_subjects"][0]
    assert app_client.get("/api/replay/epoch?subject=100").status_code == 404
    assert app_client.get("/api/replay/epoch?subject=1&offset=-1").status_code == 422
    with app_client.websocket_connect("/ws/stream?subject=100") as socket:
        assert socket.receive_json()["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as disconnect:
            socket.receive_json()
        assert disconnect.value.code == 1008
    last = subject["epochs"] - 1
    url = f"/ws/stream?subject={subject['id']}&offset={last}&speed=4"
    with app_client.websocket_connect(url) as socket:
        assert socket.receive_json()["offset"] == last
        assert socket.receive_json() == {"type": "complete", "offset": subject["epochs"]}


def test_overview_matches_extended_report(app_client):
    baseline = os.environ.get("NEUROLOAD_TEST_BASELINE_RUN")
    if not baseline:
        pytest.skip("Set NEUROLOAD_TEST_BASELINE_RUN to the extended baseline run")
    report = json.loads((Path(baseline) / "report.json").read_text(encoding="utf-8"))
    models = app_client.get("/api/overview").json()["models"]
    assert set(models) == set(report["models"]) | {"1d_cnn"}
    assert {"random_forest", "rbf_svm", "hist_gradient_boosting"} <= set(models)
    for name, scores in report["models"].items():
        assert models[name]["validation"] == scores["validation"]
        assert models[name]["held_out"] == scores["held_out"]


def test_dashboard_rejects_different_subject_split(tmp_path):
    run = os.environ.get("NEUROLOAD_TEST_RUN")
    baseline = os.environ.get("NEUROLOAD_TEST_BASELINE_RUN")
    if not (run and baseline):
        pytest.skip("Set both run directories to verify the split compatibility check")
    baseline_dir = Path(baseline)
    split = json.loads((baseline_dir / "split.json").read_text(encoding="utf-8"))
    split["validation"], split["test"] = split["test"], split["validation"]
    (tmp_path / "split.json").write_text(json.dumps(split), encoding="utf-8")
    (tmp_path / "report.json").write_bytes((baseline_dir / "report.json").read_bytes())
    with pytest.raises(ValueError, match="same dataset and saved subject split"):
        RecordedReplay(Path("data/stew"), Path(run), tmp_path)


def test_shap_explains_logistic_prediction_on_the_displayed_epoch(app_client):
    overview = app_client.get("/api/overview").json()
    if not os.environ.get("NEUROLOAD_TEST_EXPLAIN_RUN"):
        assert not overview["explainability"]
        assert app_client.get("/api/explainability/global").status_code == 404
        return

    assert overview["explainability"]
    global_result = app_client.get("/api/explainability/global").json()
    assert global_result["held_out_epochs"] == overview["partitions"]["test"]["epochs"]
    assert global_result["held_out_subjects"] == len(overview["held_out_subjects"])
    assert global_result["background_subjects"] == 38
    importance = [item["mean_abs_shap"] for item in global_result["features"]]
    assert len(importance) == 140
    assert importance == sorted(importance, reverse=True)

    subject = overview["held_out_subjects"][0]["id"]
    offset = 5
    local = app_client.get(
        f"/api/explainability/predict?subject={subject}&offset={offset}"
    ).json()
    assert local["subject_id"] == subject and local["offset"] == offset
    values = [item["shap"] for item in local["contributions"]]
    assert len(values) == 140
    assert sum(values) + local["base_log_odds"] == pytest.approx(local["log_odds"], abs=1e-9)
    assert local["class_one_probability"] == pytest.approx(1 / (1 + np.exp(-local["log_odds"])))
    assert local["prediction"] == (local["log_odds"] > 0)
    assert app_client.get("/api/explainability/predict?subject=100").status_code == 404
    assert app_client.get(f"/api/explainability/predict?subject={subject}&offset=9999").status_code == 404


def test_forest_importance_matches_held_out_report(app_client):
    overview = app_client.get("/api/overview").json()
    response = app_client.get("/api/explainability/random-forest")
    if not os.environ.get("NEUROLOAD_TEST_FOREST_RUN"):
        assert not overview["forest_importance"]
        assert response.status_code == 404
        return

    assert overview["forest_importance"]
    assert response.status_code == 200
    report = response.json()
    assert report["held_out_subjects"] == [subject["id"] for subject in overview["held_out_subjects"]]
    assert report["held_out_epochs"] == overview["partitions"]["test"]["epochs"]
    assert report["baseline_balanced_accuracy"] == overview["models"]["random_forest"]["held_out"]["balanced_accuracy"]
    for name, size in (("features", 140), ("channels", 14), ("bands", 5)):
        ranking = report[name]
        assert len(ranking) == size
        assert sum(item["impurity"] for item in ranking) == pytest.approx(1)
        scores = [item["permutation_mean"] for item in ranking]
        assert scores == sorted(scores, reverse=True)


def test_session_comparison_and_csv_match_saved_subject_results(app_client):
    comparison = app_client.get("/api/sessions")
    assert comparison.status_code == 200
    report = comparison.json()
    overview = app_client.get("/api/overview").json()
    assert report["models"] == list(overview["models"])
    assert [subject["subject_id"] for subject in report["subjects"]] == [
        subject["id"] for subject in overview["held_out_subjects"]
    ]
    saved_run = Path(os.environ["NEUROLOAD_TEST_RUN"])
    saved = json.loads((saved_run / "report.json").read_text(encoding="utf-8"))["models"]
    baseline_run = os.environ.get("NEUROLOAD_TEST_BASELINE_RUN")
    if baseline_run:
        baseline = json.loads((Path(baseline_run) / "report.json").read_text(encoding="utf-8"))
        saved = baseline["models"] | {"1d_cnn": saved["1d_cnn"]}
    expected = {
        (entry["subject_id"], model): entry
        for model, scores in saved.items()
        for entry in scores["held_out_per_subject"]
    }

    download = app_client.get("/api/sessions/export.csv")
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("text/csv")
    assert download.headers["content-disposition"] == 'attachment; filename="stew-held-out-subjects.csv"'
    rows = list(csv.DictReader(StringIO(download.text)))
    exported = {(int(row["subject_id"]), row["model"]): row for row in rows}
    assert len(rows) == len(expected)
    assert exported.keys() == expected.keys()
    for subject in report["subjects"]:
        for model, accuracy in subject["accuracy"].items():
            key = (subject["subject_id"], model)
            row = exported[key]
            entry = expected[key]
            assert accuracy == float(row["accuracy"]) == entry["accuracy"]
            assert subject["epochs"] == int(row["epochs"]) == entry["epochs"]
            assert subject["class_counts"] == [
                int(row["class_0_epochs"]), int(row["class_1_epochs"]),
            ] == entry["class_counts"]


def test_session_loso_cohort_matches_saved_run(app_client):
    report = app_client.get("/api/sessions").json()
    development = report["development_loso"]
    run = os.environ.get("NEUROLOAD_TEST_LOSO_RUN")
    if not run:
        assert development is None
        return
    saved = json.loads((Path(run) / "loso.json").read_text(encoding="utf-8"))
    assert set(development["models"]) == set(saved["models"]) == {
        "dummy", "logistic_regression", "random_forest", "rbf_svm", "hist_gradient_boosting",
    }
    assert [row["subject_id"] for row in development["subjects"]] == saved["development_subjects"]
    assert {row["subject_id"] for row in report["subjects"]}.isdisjoint(saved["development_subjects"])
    actual = {
        (row["subject_id"], model): score
        for row in development["subjects"] for model, score in row["accuracy"].items()
    }
    assert actual == {
        (row["subject_id"], model): row["accuracy"]
        for model, data in saved["models"].items() for row in data["development_per_subject"]
    }
    for row in development["mean_accuracy"]:
        model = saved["models"][row["model"]]
        assert row["development"] == pytest.approx(model["development_mean_subject_accuracy"])
        assert row["held_out"] == pytest.approx(model["held_out_mean_subject_accuracy"])
