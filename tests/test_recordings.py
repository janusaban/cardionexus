"""Integration tests for continuous ECG recording access."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cardionexus.api import app
from cardionexus.preprocessing import (
    extract_heartbeat_window,
)

client = TestClient(app)


def test_recording_metadata():

    response = client.get(
        "/api/records/100/metadata"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["record_id"] == "100"
    assert data["channel_name"] == "MLII"
    assert data["sampling_frequency"] == 360
    assert data["number_of_samples"] == 650000
    assert data["classified_heartbeats"] == 2271

    assert data["duration_seconds"] == pytest.approx(
        650000 / 360
    )


def test_continuous_signal():

    response = client.get(
        "/api/records/100/signal",
        params={
            "start": 0,
            "duration": 10,
            "kind": "filtered",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["number_of_returned_samples"] == 3600

    assert len(data["signal"]) == 3600
    assert len(data["time_seconds"]) == 3600

    assert np.isfinite(
        data["signal"]
    ).all()

    assert data["start_sample"] == 0
    assert data["end_sample_exclusive"] == 3600

    np.testing.assert_allclose(
        data["time_seconds"],
        np.arange(3600) / 360,
    )


def test_signal_window_navigation():

    response = client.get(
        "/api/records/100/signal",
        params={
            "start": 60,
            "duration": 10,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["start_sample"] == 21600
    assert data["end_sample_exclusive"] == 25200

    assert data["start_seconds"] == 60
    assert data["end_seconds"] == 70

    assert len(data["signal"]) == 3600


def test_raw_and_filtered_signal():

    raw = client.get(
        "/api/records/100/signal",
        params={
            "duration": 10,
            "kind": "raw",
        },
    )

    filtered = client.get(
        "/api/records/100/signal",
        params={
            "duration": 10,
            "kind": "filtered",
        },
    )

    assert raw.status_code == 200
    assert filtered.status_code == 200

    raw_data = raw.json()
    filtered_data = filtered.json()

    assert raw_data["signal_kind"] == "raw"
    assert filtered_data["signal_kind"] == "filtered"

    assert len(raw_data["signal"]) == len(
        filtered_data["signal"]
    )

    assert not np.allclose(
        raw_data["signal"],
        filtered_data["signal"],
    )


def test_recording_annotations():

    response = client.get(
        "/api/records/100/annotations"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2271

    annotations = data["annotations"]

    assert len(annotations) == 2271

    samples = np.asarray([
        annotation["sample_index"]
        for annotation in annotations
    ])

    assert np.all(np.diff(samples) > 0)

    assert np.all(samples >= 0)
    assert np.all(samples < 650000)

    assert all(
        annotation["reference_label"]
        in ("N", "S", "V", "F")
        for annotation in annotations
    )


def test_heartbeat_marker_alignment():

    response = client.get(
        "/api/records/100/signal",
        params={
            "start": 0,
            "duration": 10,
        },
    )

    assert response.status_code == 200

    segment = response.json()

    assert len(segment["annotations"]) > 0

    for marker in segment["annotations"]:

        sample = marker["sample_index"]

        assert (
            segment["start_sample"]
            <= sample
            < segment["end_sample_exclusive"]
        )

        local_index = (
            sample - segment["start_sample"]
        )

        assert marker["amplitude"] == pytest.approx(
            segment["signal"][local_index]
        )

        assert marker["time_seconds"] == pytest.approx(
            sample / 360
        )


def test_marker_processed_heartbeat_alignment():

    response = client.get(
        "/api/records/100/signal",
        params={
            "start": 0,
            "duration": 10,
            "kind": "filtered",
        },
    )

    assert response.status_code == 200

    segment = response.json()

    signal = np.asarray(
        segment["signal"]
    )

    marker = next(
        item
        for item in segment["annotations"]
        if 128 <= item["sample_index"] < len(signal) - 126
    )

    row_index = marker["row_index"]

    response = client.get(
        f"/api/beats/{row_index}"
    )

    assert response.status_code == 200

    processed = response.json()

    assert processed["beat_uid"] == marker["beat_uid"]

    assert processed["reference_label"] == (
        marker["reference_label"]
    )

    reconstructed = extract_heartbeat_window(
        signal,
        marker["sample_index"],
    )

    assert reconstructed is not None

    np.testing.assert_allclose(
        reconstructed,
        processed["waveform"],
        rtol=1e-5,
        atol=1e-5,
    )


def test_recording_overview():

    response = client.get(
        "/api/records/100/overview",
        params={"bins": 1000},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["bins"] == 1000

    assert len(data["time_seconds"]) == 1000
    assert len(data["minimum_values"]) == 1000
    assert len(data["maximum_values"]) == 1000

    minimum_values = np.asarray(
        data["minimum_values"]
    )

    maximum_values = np.asarray(
        data["maximum_values"]
    )

    assert np.all(
        minimum_values <= maximum_values
    )

    assert np.all(
        np.diff(data["time_seconds"]) > 0
    )


def test_overview_preserves_extrema():

    overview_response = client.get(
        "/api/records/100/overview",
        params={"bins": 1000},
    )

    signal_response = client.get(
        "/api/records/100/signal",
        params={"duration": 10},
    )

    assert overview_response.status_code == 200
    assert signal_response.status_code == 200

    overview = overview_response.json()
    segment = signal_response.json()

    first_bin = np.asarray(
        segment["signal"][:650]
    )

    assert overview["minimum_values"][0] == (
        pytest.approx(first_bin.min())
    )

    assert overview["maximum_values"][0] == (
        pytest.approx(first_bin.max())
    )


def test_recording_end_boundary():

    response = client.get(
        "/api/records/100/signal",
        params={
            "start": 1805,
            "duration": 10,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["end_sample_exclusive"] == 650000
    assert len(data["signal"]) == 200


def test_invalid_recording():

    response = client.get(
        "/api/records/999/metadata"
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "params",
    [
        {"start": -1},
        {"duration": 0},
        {"duration": 61},
        {"start": 99999},
        {"kind": "unknown"},
    ],
)
def test_invalid_signal_request(params):

    response = client.get(
        "/api/records/100/signal",
        params=params,
    )

    assert response.status_code == 422


def test_all_recording_alignment():

    response = client.get(
        "/api/records"
    )

    assert response.status_code == 200

    records = response.json()

    total_heartbeats = 0

    for record in records:

        record_id = record["record_id"]

        response = client.get(
            f"/api/records/{record_id}/metadata"
        )

        assert response.status_code == 200

        metadata = response.json()

        assert metadata["classified_heartbeats"] == (
            record["heartbeats"]
        )

        total_heartbeats += metadata[
            "classified_heartbeats"
        ]

    assert total_heartbeats == 49686