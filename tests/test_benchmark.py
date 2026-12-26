"""Tests for model benchmarking and evidence preparation."""

import json
from copy import deepcopy

import pytest

from cardionexus import agent, mcp_server


@pytest.fixture
def benchmark_api(monkeypatch):
    """Simulate benchmark API responses."""

    calls = []

    def fake_get_json(path):

        calls.append(path)

        _, model, stage = path.rsplit("/", 2)

        metrics = {
            "macro_f1": 0.4,
            "accuracy": 0.8,
            "balanced_accuracy": 0.4,
            "weighted_f1": 0.8,
            "macro_precision": 0.4,
            "macro_recall": 0.4,
            "mcc": 0.3,
        }

        if (model, stage) == ("cnn", "S3"):

            metrics.update({
                "macro_f1": 0.6155104,
                "accuracy": 0.9163345,
                "balanced_accuracy": 0.6537102,
                "macro_recall": 0.6537102,
            })

        elif (model, stage) == ("random_forest", "S2"):

            metrics.update({
                "accuracy": 0.9443706,
                "macro_f1": 0.4747662,
            })

        elif (model, stage) == ("xgboost", "S4"):

            metrics.update({
                "weighted_f1": 0.9335540,
                "macro_f1": 0.5799133,
            })

        return metrics

    monkeypatch.setattr(
        mcp_server,
        "get_json",
        fake_get_json,
    )

    return calls


@pytest.mark.parametrize(
    "metric, model, stage, score",
    [
        ("macro_f1", "cnn", "S3", 0.6155104),
        ("accuracy", "random_forest", "S2", 0.9443706),
        ("balanced_accuracy", "cnn", "S3", 0.6537102),
        ("weighted_f1", "xgboost", "S4", 0.9335540),
    ],
)
def test_benchmark_ranking(
    benchmark_api,
    metric,
    model,
    stage,
    score,
):

    result = mcp_server.get_model_benchmark(
        metric=metric
    )

    assert result["ranking_metric"] == metric
    assert result["configurations_evaluated"] == 16
    assert result["best_score"] == pytest.approx(score)

    assert result["best_configurations"] == [
        {
            "model": model,
            "stage": stage,
        }
    ]

    assert len(result["results"]) == 16
    assert len(benchmark_api) == 16
    assert len(set(benchmark_api)) == 16

    scores = [
        item[metric]
        for item in result["results"]
    ]

    assert scores == sorted(
        scores,
        reverse=True,
    )


def test_default_benchmark_metric(benchmark_api):

    result = mcp_server.get_model_benchmark()

    assert result["ranking_metric"] == "macro_f1"

    assert result["best_configurations"] == [
        {
            "model": "cnn",
            "stage": "S3",
        }
    ]

    assert len(benchmark_api) == 16


def test_benchmark_ties(benchmark_api):

    result = mcp_server.get_model_benchmark(
        metric="mcc"
    )

    # All simulated MCC values are identical.

    assert result["best_score"] == pytest.approx(0.3)

    assert len(result["best_configurations"]) == 16

    assert len(benchmark_api) == 16


def test_invalid_benchmark_metric():

    with pytest.raises(
        ValueError,
        match="Unsupported benchmark metric",
    ):

        mcp_server.get_model_benchmark(
            metric="invalid_metric"
        )


def test_prepare_benchmark_evidence(benchmark_api):

    original = mcp_server.get_model_benchmark(
        metric="macro_f1"
    )

    original_copy = deepcopy(original)

    compact = agent.prepare_tool_evidence(
        "get_model_benchmark",
        original,
    )

    assert compact["ranking_metric"] == "macro_f1"
    assert compact["configurations_evaluated"] == 16
    assert compact["best_score"] == 0.6155

    winner = compact["best_results"][0]

    assert winner["model"] == "cnn"
    assert winner["stage"] == "S3"
    assert winner["macro_f1"] == 0.6155
    assert winner["accuracy"] == 0.9163
    assert winner["balanced_accuracy"] == 0.6537

    assert len(
        compact["ranked_configurations"]
    ) == 16

    assert len(json.dumps(compact)) < len(
        json.dumps(original)
    )

    # Original research evidence remains unchanged.

    assert original == original_copy

    assert len(benchmark_api) == 16


def test_non_benchmark_evidence():

    original = {
        "accuracy": 0.9163345,
        "macro_f1": 0.6155104,
    }

    result = agent.prepare_tool_evidence(
        "get_model_performance",
        original,
    )

    assert result == original