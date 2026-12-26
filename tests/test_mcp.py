"""Tests for the CardioNexus MCP server."""

import httpx
import pytest
from fastapi.testclient import TestClient

from cardionexus import mcp_server
from cardionexus.api import app


@pytest.fixture
def api_bridge(monkeypatch):
    """Connect MCP tools to the FastAPI test client."""

    with TestClient(app) as client:

        def request(path, params=None):

            response = client.get(
                path,
                params=params,
            )

            response.raise_for_status()

            return response.json()

        monkeypatch.setattr(
            mcp_server,
            "get_json",
            request,
        )

        yield client


def test_dataset_summary(api_bridge):

    result = mcp_server.get_dataset_summary()

    assert result["heartbeats"] == 49686
    assert result["records"] == 22
    assert result["sampling_frequency"] == 360
    assert result["waveform_length"] == 255


@pytest.mark.parametrize(
    "model",
    [
        "logistic",
        "random_forest",
        "xgboost",
        "cnn",
    ],
)
def test_model_performance(api_bridge, model):

    result = mcp_server.get_model_performance(
        model=model,
        stage="S3",
    )

    assert result["model"] == model
    assert result["stage"] == "S3"
    assert 0 <= result["macro_f1"] <= 1
    assert result["test_heartbeats"] == 49686


def test_recording_information(api_bridge):

    result = mcp_server.get_recording_information(
        record_id="100",
    )

    assert result["record_id"] == "100"
    assert result["channel_name"] == "MLII"
    assert result["number_of_samples"] == 650000

    assert result["duration_seconds"] == pytest.approx(
        650000 / 360
    )


def test_heartbeat_prediction(api_bridge):

    result = mcp_server.get_heartbeat_prediction(
        row_index=0,
        model="cnn",
        stage="S3",
    )

    assert result["row_index"] == 0
    assert result["record_id"] == "100"
    assert result["prediction"] in ["N", "S", "V", "F"]

    assert sum(
        result["probabilities"].values()
    ) == pytest.approx(1.0, abs=1e-6)


def test_heartbeat_explanation(api_bridge):

    result = mcp_server.explain_heartbeat_prediction(
        row_index=0,
        model="cnn",
        stage="S3",
    )

    assert result["method"] == "local_input_perturbation"
    assert len(result["waveform_importance"]) == 15
    assert len(result["auxiliary_importance"]) == 13
    assert result["perturbations_evaluated"] == 28


def test_statistical_contrasts(api_bridge):

    result = mcp_server.get_statistical_contrasts()

    expected = api_bridge.get(
        "/api/research/paired-contrasts"
    ).json()

    assert result["results"] == expected


def test_research_artifacts(api_bridge):

    result = mcp_server.get_research_artifacts()

    expected = api_bridge.get(
        "/api/exports"
    ).json()

    assert result["artifacts"] == expected


@pytest.mark.parametrize(
    "record_id",
    [
        "",
        "abc",
        "../",
        "1000",
    ],
)
def test_invalid_record_id(record_id):

    with pytest.raises(ValueError):

        mcp_server.get_recording_information(
            record_id
        )


def test_api_connection_failure(monkeypatch):

    def mock_handler(request):

        raise httpx.ConnectError(
            "Connection refused",
            request=request,
        )

    transport = httpx.MockTransport(mock_handler)

    original_client = httpx.Client

    def mock_client(**kwargs):

        return original_client(
            transport=transport,
            **kwargs,
        )

    monkeypatch.setattr(
        mcp_server.httpx,
        "Client",
        mock_client,
    )

    with pytest.raises(
        RuntimeError,
        match="CardioNexus API request failed",
    ):

        mcp_server.get_json("/api/dataset")


def test_feature_stages(api_bridge):

    result = mcp_server.get_feature_stages()

    stages = result["stages"]

    assert len(stages) == 4

    assert [
        stage["stage"] for stage in stages
    ] == ["S1", "S2", "S3", "S4"]

    assert [
        stage["auxiliary_features"] for stage in stages
    ] == [0, 6, 13, 21]

    assert all(
        stage["waveform_samples"] == 255
        for stage in stages
    )