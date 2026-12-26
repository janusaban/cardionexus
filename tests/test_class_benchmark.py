"""Regression tests for class-specific benchmark ranking."""

from unittest.mock import Mock

import pytest

from cardionexus import mcp_server


def make_result(model, stage, heartbeat_class):
    """Generate synthetic metrics with different metric winners."""

    scores = {
        ("xgboost", "S4"): (0.90, 0.20),
        ("cnn", "S4"): (0.30, 0.80),
        ("cnn", "S3"): (0.65, 0.65),
    }

    precision, recall = scores.get(
        (model, stage),
        (0.20, 0.10),
    )

    f1_score = (
        2 * precision * recall
        / (precision + recall)
    )

    return {
        "evaluation": "Held-out benchmark DS2",
        "model": model,
        "stage": stage,
        "heartbeat_class": heartbeat_class,
        "class_description": "Test heartbeat class",
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "support": 1000.0,
    }


@pytest.fixture
def mock_class_performance(monkeypatch):
    """Mock retrieval without requiring live servers."""

    backend = Mock(
        side_effect=make_result,
    )

    monkeypatch.setattr(
        mcp_server,
        "get_class_performance",
        backend,
    )

    return backend


@pytest.mark.parametrize(
    "metric, model, stage, score",
    [
        ("precision", "xgboost", "S4", 0.90),
        ("recall", "cnn", "S4", 0.80),
        ("f1_score", "cnn", "S3", 0.65),
    ],
)
def test_class_benchmark_ranking(
    mock_class_performance,
    metric,
    model,
    stage,
    score,
):
    """Rank all configurations using the requested metric."""

    result = mcp_server.get_class_benchmark(
        heartbeat_class="S",
        metric=metric,
    )

    assert result["configurations_evaluated"] == 16
    assert result["ranking_metric"] == metric
    assert result["heartbeat_class"] == "S"

    assert result["best_score"] == pytest.approx(score)

    assert result["best_configurations"] == [
        {
            "model": model,
            "stage": stage,
        }
    ]

    values = [
        item[metric]
        for item in result["results"]
    ]

    assert values == sorted(
        values,
        reverse=True,
    )

    assert mock_class_performance.call_count == 16


def test_default_class_ranking_metric(
    mock_class_performance,
):
    """Default to class-specific F1, not macro F1."""

    result = mcp_server.get_class_benchmark(
        heartbeat_class="S",
    )

    assert result["ranking_metric"] == "f1_score"
    assert result["best_score"] == pytest.approx(0.65)


def test_class_benchmark_ties(
    mock_class_performance,
):
    """Preserve all configurations tied for the best score."""

    def tied_result(model, stage, heartbeat_class):

        result = make_result(
            model,
            stage,
            heartbeat_class,
        )

        if (model, stage) == ("xgboost", "S4"):
            result["recall"] = 0.80

        return result

    mock_class_performance.side_effect = tied_result

    result = mcp_server.get_class_benchmark(
        heartbeat_class="S",
        metric="recall",
    )

    assert len(result["best_configurations"]) == 2

    assert {"model": "cnn", "stage": "S4"} in (
        result["best_configurations"]
    )

    assert {"model": "xgboost", "stage": "S4"} in (
        result["best_configurations"]
    )


def test_invalid_class(mock_class_performance):
    """Reject unsupported classes before retrieving metrics."""

    with pytest.raises(
        ValueError,
        match="Invalid heartbeat class",
    ):
        mcp_server.get_class_benchmark(
            heartbeat_class="Q",
        )

    mock_class_performance.assert_not_called()


def test_invalid_metric(mock_class_performance):
    """Reject aggregate metrics for class-specific rankings."""

    with pytest.raises(
        ValueError,
        match="Invalid class ranking metric",
    ):
        mcp_server.get_class_benchmark(
            heartbeat_class="S",
            metric="macro_f1",
        )

    mock_class_performance.assert_not_called()


def test_inconsistent_class_support(
    mock_class_performance,
):
    """Reject comparisons with inconsistent class support."""

    def inconsistent_result(model, stage, heartbeat_class):

        result = make_result(
            model,
            stage,
            heartbeat_class,
        )

        if model == "cnn":
            result["support"] = 999.0

        return result

    mock_class_performance.side_effect = inconsistent_result

    with pytest.raises(
        RuntimeError,
        match="Inconsistent class support",
    ):
        mcp_server.get_class_benchmark(
            heartbeat_class="S",
        )


@pytest.mark.parametrize(
    "value, exception",
    [
        (float("nan"), ValueError),
        (1.1, ValueError),
        (True, ValueError),
        ("invalid", TypeError),
    ],
)
def test_invalid_metric_values(
    mock_class_performance,
    value,
    exception,
):
    """Reject invalid numerical values before ranking."""

    def invalid_result(model, stage, heartbeat_class):

        result = make_result(
            model,
            stage,
            heartbeat_class,
        )

        result["recall"] = value

        return result

    mock_class_performance.side_effect = invalid_result

    with pytest.raises(
        exception,
        match="Invalid",
    ):
        mcp_server.get_class_benchmark(
            heartbeat_class="S",
            metric="recall",
        )


def test_class_benchmark_backend_failure(
    mock_class_performance,
):
    """Do not report partial rankings as complete benchmarks."""

    mock_class_performance.side_effect = RuntimeError(
        "Backend unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Backend unavailable",
    ):
        mcp_server.get_class_benchmark(
            heartbeat_class="S",
        )