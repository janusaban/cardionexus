"""Integration tests for research artifact downloads."""

import csv
import io
from collections import Counter

import pytest
from fastapi.testclient import TestClient

from cardionexus.api import app
from cardionexus.exports import EXPORT_REGISTRY

client = TestClient(app)


def test_export_registry():

    response = client.get("/api/exports")

    assert response.status_code == 200

    artifacts = response.json()

    assert len(artifacts) == 52

    assert all(
        artifact["available"]
        for artifact in artifacts
    )

    assert len({
        artifact["id"]
        for artifact in artifacts
    }) == 52


def test_export_categories():

    response = client.get("/api/exports")

    assert response.status_code == 200

    categories = Counter(
        artifact["category"]
        for artifact in response.json()
    )

    assert categories == {
        "statistics": 6,
        "figures": 14,
        "predictions": 16,
        "metrics": 16,
    }


@pytest.mark.parametrize(
    "artifact_id",
    [
        "model_summary",
        "class_metrics",
        "paired_contrasts",
        "matched_recall",
        "record_class_metrics",
        "leave_one_record_out",
    ],
)
def test_statistics_download(artifact_id):

    response = client.get(
        f"/api/exports/{artifact_id}"
    )

    assert response.status_code == 200

    assert "text/csv" in response.headers[
        "content-type"
    ]

    assert "attachment" in response.headers[
        "content-disposition"
    ]

    expected = EXPORT_REGISTRY[
        artifact_id
    ]["path"].read_bytes()

    assert response.content == expected


def test_model_summary_download():

    response = client.get(
        "/api/exports/model_summary"
    )

    assert response.status_code == 200

    rows = list(
        csv.DictReader(
            io.StringIO(response.text)
        )
    )

    assert len(rows) == 16

    assert "macro_f1" in rows[0]

    assert "balanced_accuracy" in rows[0]


def test_png_download():

    response = client.get(
        "/api/exports/figure_1_macro_f1_stages_png"
    )

    assert response.status_code == 200

    assert response.headers[
        "content-type"
    ] == "image/png"

    assert response.content.startswith(
        b"\x89PNG\r\n\x1a\n"
    )


def test_pdf_download():

    response = client.get(
        "/api/exports/figure_1_macro_f1_stages_pdf"
    )

    assert response.status_code == 200

    assert response.headers[
        "content-type"
    ] == "application/pdf"

    assert response.content.startswith(
        b"%PDF"
    )


def test_predictions_download():

    response = client.get(
        "/api/exports/cnn_S3_predictions"
    )

    assert response.status_code == 200

    rows = list(
        csv.DictReader(
            io.StringIO(response.text)
        )
    )

    assert len(rows) == 49686

    assert "beat_uid" in rows[0]
    assert "y_true" in rows[0]
    assert "y_pred" in rows[0]

    assert all(
        row["y_pred"] in ("N", "S", "V", "F")
        for row in rows
    )


def test_metrics_download():

    response = client.get(
        "/api/exports/cnn_S3_metrics"
    )

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["macro_f1"] <= 1

    assert "confusion_matrix" in data


def test_unknown_artifact():

    response = client.get(
        "/api/exports/unknown_file"
    )

    assert response.status_code == 404


def test_missing_artifact(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setitem(
        EXPORT_REGISTRY,
        "missing_file",
        {
            "path": tmp_path / "missing.csv",
            "media_type": "text/csv",
        },
    )

    response = client.get(
        "/api/exports/missing_file"
    )

    assert response.status_code == 404