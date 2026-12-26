"""Tests for targeted benchmarks and fast agent execution."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from cardionexus import agent, mcp_server


@pytest.fixture
def mock_metrics(monkeypatch):

    def get_metrics(path, params=None):

        scores = {
            "macro_f1": 0.5,
            "accuracy": 0.8,
            "balanced_accuracy": 0.5,
            "weighted_f1": 0.8,
            "macro_precision": 0.5,
            "macro_recall": 0.5,
            "mcc": 0.5,
        }

        if path.endswith("/cnn/S3"):
            scores["macro_f1"] = 0.6155
            scores["accuracy"] = 0.9163

        elif path.endswith("/xgboost/S3"):
            scores["macro_f1"] = 0.5694
            scores["accuracy"] = 0.9392

        return scores

    mock = Mock(side_effect=get_metrics)

    monkeypatch.setattr(
        mcp_server,
        "get_json",
        mock,
    )

    return mock


def selected_configurations():

    return [
        {"model": "cnn", "stage": "S3"},
        {"model": "xgboost", "stage": "S3"},
    ]


@pytest.mark.parametrize(
    "metric, expected",
    [
        ("macro_f1", "cnn"),
        ("accuracy", "xgboost"),
    ],
)
def test_targeted_benchmark(
    mock_metrics,
    metric,
    expected,
):

    result = mcp_server.get_model_benchmark(
        metric=metric,
        configurations=selected_configurations(),
    )

    assert result["configurations_evaluated"] == 2

    assert result["best_configurations"] == [
        {
            "model": expected,
            "stage": "S3",
        },
    ]

    assert mock_metrics.call_count == 2


@pytest.mark.parametrize(
    "configurations",
    [None, []],
)
def test_unfiltered_benchmark(
    mock_metrics,
    configurations,
):

    result = mcp_server.get_model_benchmark(
        configurations=configurations,
    )

    assert result["configurations_evaluated"] == 16

    assert len(result["results"]) == 16

    assert mock_metrics.call_count == 16


def test_duplicate_configurations(mock_metrics):

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        mcp_server.get_model_benchmark(
            configurations=[
                {"model": "cnn", "stage": "S3"},
                {"model": "cnn", "stage": "S3"},
            ],
        )

    mock_metrics.assert_not_called()


def test_benchmark_skips_second_agent_round(
    monkeypatch,
    mock_metrics,
):

    benchmark = mcp_server.get_model_benchmark(
        configurations=selected_configurations(),
    )

    tool = SimpleNamespace(
        name="get_model_benchmark",
        description="Compare model configurations.",
        inputSchema={"type": "object"},
    )

    session = SimpleNamespace(
        initialize=AsyncMock(),
        list_tools=AsyncMock(
            return_value=SimpleNamespace(
                tools=[tool],
            ),
        ),
        call_tool=AsyncMock(
            return_value=SimpleNamespace(
                isError=False,
                structuredContent=benchmark,
            ),
        ),
    )

    chat = AsyncMock(
        return_value=SimpleNamespace(
            message=SimpleNamespace(
                content="",
                tool_calls=[
                    SimpleNamespace(
                        function=SimpleNamespace(
                            name="get_model_benchmark",
                            arguments={
                                "configurations": (
                                    selected_configurations()
                                ),
                            },
                        ),
                    ),
                ],
            ),
        ),
    )

    @asynccontextmanager
    async def mock_stdio(*args, **kwargs):
        yield None, None

    @asynccontextmanager
    async def mock_session(*args, **kwargs):
        yield session

    monkeypatch.setattr(
        agent,
        "classify_intent",
        AsyncMock(return_value="research"),
    )

    monkeypatch.setattr(
        agent,
        "AsyncClient",
        lambda **kwargs: SimpleNamespace(chat=chat),
    )

    monkeypatch.setattr(
        agent,
        "stdio_client",
        mock_stdio,
    )

    monkeypatch.setattr(
        agent,
        "ClientSession",
        mock_session,
    )

    result = asyncio.run(
        agent.run_agent(
            "Compare CNN and XGBoost Stage 3."
        )
    )

    assert "0.6155" in result["answer"]
    assert "0.9392" in result["answer"]

    assert len(result["tool_calls"]) == 1

    chat.assert_awaited_once()
    session.call_tool.assert_awaited_once()