"""Tests for contextual benchmark follow-up routing."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cardionexus import agent
from cardionexus.agent_followup import (
    resolve_benchmark_followup,
)


def comparison_history(
    previous="Compare CNN Stage 3 and XGBoost Stage 3 by macro F1.",
):
    return [
        {
            "role": "user",
            "content": previous,
        },
        {
            "role": "assistant",
            "content": "Previous unverified score: 0.9999.",
        },
    ]


@pytest.mark.parametrize(
    ("question", "metric"),
    [
        (
            "Which one has the higher macro F1?",
            "macro_f1",
        ),
        (
            "Which one has higher accuracy?",
            "accuracy",
        ),
        (
            "Which model has the highest weighted F1?",
            "weighted_f1",
        ),
    ],
)
def test_resolve_benchmark_followup(question, metric):
    result = resolve_benchmark_followup(
        question,
        comparison_history(),
    )

    assert result == {
        "metric": metric,
        "configurations": [
            {"model": "cnn", "stage": "S3"},
            {"model": "xgboost", "stage": "S3"},
        ],
    }


@pytest.mark.parametrize(
    ("question", "previous"),
    [
        (
            "Which one has higher accuracy?",
            None,
        ),
        (
            "Which one has higher accuracy?",
            "Compare CNN and XGBoost.",
        ),
        (
            "Which one has higher recall for S beats?",
            "Compare CNN S3 and XGBoost S3.",
        ),
        (
            "Why is CNN better?",
            "Compare CNN S3 and XGBoost S3.",
        ),
        (
            "Which one has higher accuracy?",
            "Compare CNN S3 and CNN S3.",
        ),
    ],
)
def test_ambiguous_followup_not_resolved(question, previous):
    history = (
        comparison_history(previous)
        if previous is not None
        else []
    )

    assert resolve_benchmark_followup(
        question,
        history,
    ) is None


@pytest.mark.parametrize(
    "wrong_metric",
    [False, True],
)
def test_contextual_benchmark_fast_path(
    monkeypatch,
    wrong_metric,
):
    benchmark = {
        "evaluation": "Held-out benchmark DS2",
        "ranking_metric": (
            "accuracy" if wrong_metric else "macro_f1"
        ),
        "configurations_evaluated": 2,
        "best_score": 0.6155,
        "best_configurations": [
            {"model": "cnn", "stage": "S3"},
        ],
        "results": [
            {
                "model": "cnn",
                "stage": "S3",
                "macro_f1": 0.6155,
            },
            {
                "model": "xgboost",
                "stage": "S3",
                "macro_f1": 0.5694,
            },
        ],
    }

    tool = SimpleNamespace(
        name="get_model_benchmark",
        description="Retrieve verified benchmark results.",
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

    chat = AsyncMock()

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

    question = "Which one has the higher macro F1?"

    if wrong_metric:
        with pytest.raises(
            RuntimeError,
            match="Unexpected contextual benchmark result",
        ):
            asyncio.run(
                agent.run_agent(
                    question,
                    history=comparison_history(),
                )
            )

    else:
        result = asyncio.run(
            agent.run_agent(
                question,
                history=comparison_history(),
            )
        )

        assert "0.6155" in result["answer"]
        assert "0.5694" in result["answer"]

        # Earlier assistant text is not trusted evidence.
        assert "0.9999" not in result["answer"]

        assert len(result["tool_calls"]) == 1

    session.call_tool.assert_awaited_once_with(
        "get_model_benchmark",
        arguments={
            "metric": "macro_f1",
            "configurations": [
                {"model": "cnn", "stage": "S3"},
                {"model": "xgboost", "stage": "S3"},
            ],
        },
    )

    chat.assert_not_called()