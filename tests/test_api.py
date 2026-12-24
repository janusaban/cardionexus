"""Integration tests for the CardioNexus REST API."""

import csv
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cardionexus.api import app

client = TestClient(app)

CLASS_NAMES = ("N", "S", "V", "F")


def test_root():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "CardioNexus"


def test_health():

    response = client.get("/api/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ready"
    assert data["dataset_available"] is True
    assert data["models_available"] == 16


def test_models():

    response = client.get("/api/models")

    assert response.status_code == 200

    models = response.json()

    assert len(models) == 16

    assert all(
        model["available"]
        for model in models
    )

    configurations = {
        (model["model"], model["stage"])
        for model in models
    }

    assert len(configurations) == 16


def test_dataset_summary():

    response = client.get("/api/dataset")

    assert response.status_code == 200

    data = response.json()

    assert data["heartbeats"] == 49686
    assert data["records"] == 22
    assert data["waveform_length"] == 255
    assert data["sampling_frequency"] == 360

    assert data["class_distribution"] == {
        "N": 44241,
        "S": 1837,
        "V": 3220,
        "F": 388,
    }


def test_records():

    response = client.get("/api/records")

    assert response.status_code == 200

    records = response.json()

    assert len(records) == 22

    assert sum(
        record["heartbeats"]
        for record in records
    ) == 49686


def test_record_beats():

    response = client.get(
        "/api/records/100/beats",
        params={"limit": 10},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["record_id"] == "100"
    assert len(data["beats"]) == 10
    assert data["total"] == 2271


def test_record_beat_pagination():

    first_response = client.get(
        "/api/records/100/beats",
        params={"offset": 0, "limit": 10},
    )

    second_response = client.get(
        "/api/records/100/beats",
        params={"offset": 10, "limit": 10},
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    first_ids = {
        beat["beat_uid"]
        for beat in first_response.json()["beats"]
    }

    second_ids = {
        beat["beat_uid"]
        for beat in second_response.json()["beats"]
    }

    assert len(first_ids) == 10
    assert len(second_ids) == 10
    assert first_ids.isdisjoint(second_ids)


def test_record_class_filter():

    response = client.get(
        "/api/records/100/beats",
        params={
            "label": "N",
            "limit": 20,
        },
    )

    assert response.status_code == 200

    beats = response.json()["beats"]

    assert len(beats) > 0

    assert all(
        beat["reference_label"] == "N"
        for beat in beats
    )


def test_invalid_record():

    response = client.get(
        "/api/records/999/beats"
    )

    assert response.status_code == 404


def test_invalid_pagination():

    response = client.get(
        "/api/records/100/beats",
        params={"limit": 1000},
    )

    assert response.status_code == 422


def test_heartbeat():

    response = client.get("/api/beats/0")

    assert response.status_code == 200

    data = response.json()

    assert len(data["waveform"]) == 255
    assert len(data["time_seconds"]) == 255

    assert data["reference_label"] in CLASS_NAMES
    assert data["r_peak_index"] == 128

    assert data["time_seconds"][128] == 0

    assert np.isfinite(
        data["waveform"]
    ).all()

    assert len(
        data["features"]["rr6"]
    ) == 6

    assert len(
        data["features"]["context13"]
    ) == 13

    assert len(
        data["features"]["morphology8"]
    ) == 8

    assert len(
        data["features"]["engineered21"]
    ) == 21


@pytest.mark.parametrize(
    "row_index",
    [-1, 49686, 100000],
)
def test_invalid_heartbeat(row_index):

    response = client.get(
        f"/api/beats/{row_index}"
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "model,stage",
    [
        ("logistic", "S4"),
        ("random_forest", "S4"),
        ("xgboost", "S3"),
        ("cnn", "S3"),
    ],
)
def test_model_prediction(model, stage):

    response = client.get(
        "/api/beats/0/predict",
        params={
            "model": model,
            "stage": stage,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model"] == model
    assert data["stage"] == stage

    assert data["prediction"] in CLASS_NAMES
    assert data["reference_label"] in CLASS_NAMES

    probabilities = data["probabilities"]

    assert set(probabilities) == set(CLASS_NAMES)

    assert all(
        0 <= value <= 1
        for value in probabilities.values()
    )

    assert sum(
        probabilities.values()
    ) == pytest.approx(1.0, abs=1e-5)

    assert data["correct"] == (
        data["prediction"]
        == data["reference_label"]
    )

    prediction_path = (
        Path("results/research/benchmark/heldout")
        / f"{model}_{stage}_predictions.csv"
    )

    with prediction_path.open(newline="") as file:

        saved = next(csv.DictReader(file))

    assert data["beat_uid"] == saved["beat_uid"]

    assert data["prediction"] == saved["y_pred"]

    np.testing.assert_allclose(
        [
            probabilities[label]
            for label in CLASS_NAMES
        ],
        [
            float(saved[f"p_{label}"])
            for label in CLASS_NAMES
        ],
        atol=1e-5,
        rtol=1e-5,
    )


def test_invalid_model():

    response = client.get(
        "/api/beats/0/predict",
        params={"model": "unknown"},
    )

    assert response.status_code == 422


def test_invalid_stage():

    response = client.get(
        "/api/beats/0/predict",
        params={"stage": "S5"},
    )

    assert response.status_code == 422


def test_research_summary():

    response = client.get(
        "/api/research/summary"
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 16

    assert all(
        0 <= row["macro_f1"] <= 1
        for row in data
    )


def test_class_metrics():

    response = client.get(
        "/api/research/class-metrics"
    )

    assert response.status_code == 200
    assert len(response.json()) == 64


def test_paired_contrasts():

    response = client.get(
        "/api/research/paired-contrasts"
    )

    assert response.status_code == 200

    rows = response.json()

    assert len(rows) == 15

    assert all(
        row["ci_low"] <= row["ci_high"]
        for row in rows
    )


def test_model_metrics():

    response = client.get(
        "/api/research/metrics/xgboost/S4"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["macro_f1"] == pytest.approx(
        0.5799,
        abs=0.0001,
    )

    assert data["accuracy"] == pytest.approx(
        0.9410,
        abs=0.0001,
    )

    matrix = np.asarray(
        data["confusion_matrix"]
    )

    assert matrix.shape == (4, 4)
    assert matrix.sum() == 49686