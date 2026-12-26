"""Tests for class-specific ECG performance retrieval."""

from unittest.mock import Mock

import pytest

from cardionexus import mcp_server


@pytest.fixture
def classification_report():
    """CNN Stage 3 held-out classification report."""

    return {
        "N": {
            "precision": 0.9674513627710452,
            "recall": 0.9419316923216021,
            "f1-score": 0.9545209872301438,
            "support": 44241.0,
        },
        "S": {
            "precision": 0.22161529457666795,
            "recall": 0.30919978225367445,
            "f1-score": 0.2581818181818182,
            "support": 1837.0,
        },
        "V": {
            "precision": 0.9058891454965358,
            "recall": 0.9745341614906833,
            "f1-score": 0.9389587073608617,
            "support": 3220.0,
        },
        "F": {
            "precision": 0.25811965811965815,
            "recall": 0.38917525773195877,
            "f1-score": 0.3103802672147996,
            "support": 388.0,
        },
    }


@pytest.mark.parametrize(
    "heartbeat_class",
    ["N", "S", "V", "F"],
)
def test_class_performance(
    monkeypatch,
    classification_report,
    heartbeat_class,
):
    """Retrieve exact metrics for every supported class."""

    backend = Mock(
        return_value={
            "classification_report": classification_report,
        }
    )

    monkeypatch.setattr(
        mcp_server,
        "get_model_performance",
        backend,
    )

    result = mcp_server.get_class_performance(
        model="cnn",
        stage="S3",
        heartbeat_class=heartbeat_class,
    )

    expected = classification_report[heartbeat_class]

    assert result["model"] == "cnn"
    assert result["stage"] == "S3"
    assert result["heartbeat_class"] == heartbeat_class

    assert result["precision"] == expected["precision"]
    assert result["recall"] == expected["recall"]
    assert result["f1_score"] == expected["f1-score"]
    assert result["support"] == expected["support"]

    assert result["evaluation"] == "Held-out benchmark DS2"

    backend.assert_called_once_with(
        model="cnn",
        stage="S3",
    )


def test_invalid_heartbeat_class(monkeypatch):
    """Reject unsupported heartbeat classes."""

    backend = Mock()

    monkeypatch.setattr(
        mcp_server,
        "get_model_performance",
        backend,
    )

    with pytest.raises(
        ValueError,
        match="Invalid heartbeat class",
    ):
        mcp_server.get_class_performance(
            model="cnn",
            stage="S3",
            heartbeat_class="Q",
        )

    backend.assert_not_called()


def test_missing_class_metrics(monkeypatch):
    """Reject missing class metrics."""

    monkeypatch.setattr(
        mcp_server,
        "get_model_performance",
        Mock(
            return_value={
                "classification_report": {},
            }
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="Metrics unavailable",
    ):
        mcp_server.get_class_performance(
            model="cnn",
            stage="S3",
            heartbeat_class="S",
        )


def test_invalid_class_metrics_format(monkeypatch):
    """Reject malformed classification reports."""

    monkeypatch.setattr(
        mcp_server,
        "get_model_performance",
        Mock(
            return_value={
                "classification_report": {
                    "S": [],
                },
            }
        ),
    )

    with pytest.raises(
        TypeError,
        match="Invalid metrics format",
    ):
        mcp_server.get_class_performance(
            model="cnn",
            stage="S3",
            heartbeat_class="S",
        )


def test_incomplete_class_metrics(monkeypatch):
    """Never invent missing class-specific metrics."""

    monkeypatch.setattr(
        mcp_server,
        "get_model_performance",
        Mock(
            return_value={
                "classification_report": {
                    "S": {
                        "precision": 0.2216,
                    }
                },
            }
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="Incomplete metrics",
    ):
        mcp_server.get_class_performance(
            model="cnn",
            stage="S3",
            heartbeat_class="S",
        )


def test_class_performance_backend_failure(monkeypatch):
    """Propagate backend failures without fabricating results."""

    monkeypatch.setattr(
        mcp_server,
        "get_model_performance",
        Mock(
            side_effect=RuntimeError(
                "Backend unavailable"
            ),
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="Backend unavailable",
    ):
        mcp_server.get_class_performance(
            model="cnn",
            stage="S3",
            heartbeat_class="S",
        )