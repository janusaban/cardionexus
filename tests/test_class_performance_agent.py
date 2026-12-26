"""Tests for class-specific agent routing and numerical grounding."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cardionexus import agent


def make_class_result():
    """Simulate verified CNN Stage 3 class S metrics."""

    return {
        "evaluation": "Held-out benchmark DS2",
        "model": "cnn",
        "stage": "S3",
        "heartbeat_class": "S",
        "class_description": "Supraventricular ectopic beats",
        "precision": 0.22161529457666795,
        "recall": 0.30919978225367445,
        "f1_score": 0.2581818181818182,
        "support": 1837.0,
    }


def make_evidence():
    """Construct a simulated executed MCP tool call."""

    return {
        "tool": "get_class_performance",
        "arguments": {
            "model": "cnn",
            "stage": "S3",
            "heartbeat_class": "S",
        },
        "result": make_class_result(),
    }


def test_class_performance_table():
    """Preserve verified numerical values and Markdown formatting."""

    answer = agent.format_class_performance_table(
        [make_evidence()]
    )

    assert "\n| Model" in answer

    assert "\\n" not in answer

    assert (
        "| CNN | S3 | S | 0.2216 | 0.3092 | 0.2582 | 1,837 |"
        in answer
    )

    assert "Held-out class-specific performance (DS2)" in answer


def test_multiple_class_results():
    """Support tables containing multiple heartbeat classes."""

    first = make_evidence()

    second = make_evidence()

    second["result"].update({
        "heartbeat_class": "V",
        "precision": 0.9058891454965358,
        "recall": 0.9745341614906833,
        "f1_score": 0.9389587073608617,
        "support": 3220.0,
    })

    answer = agent.format_class_performance_table(
        [first, second]
    )

    assert "| CNN | S3 | S |" in answer

    assert (
        "| CNN | S3 | V | 0.9059 | 0.9745 | 0.9390 | 3,220 |"
        in answer
    )


@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "What is the recall of S beats for CNN Stage 3?",
            True,
        ),
        (
            "What is the precision of V beats for XGBoost S4?",
            True,
        ),
        (
            "Why is the recall of S beats low?",
            False,
        ),
        (
            "Compare CNN and XGBoost.",
            False,
        ),
    ],
)
def test_simple_class_metric_question(question, expected):
    """Use the fast path only for eligible questions."""

    assert (
        agent.is_simple_class_metric_question(question)
        is expected
    )


def test_class_tool_permissions():
    """Expose the class tool only to permitted intents."""

    tool = SimpleNamespace(
        name="get_class_performance",
    )

    assert tool in agent.select_mcp_tools(
        [tool],
        "research",
    )

    assert tool in agent.select_mcp_tools(
        [tool],
        "hybrid",
    )

    assert tool not in agent.select_mcp_tools(
        [tool],
        "article",
    )


def test_class_response_finalization():
    """Preserve verified metrics alongside interpretation."""

    answer = agent.finalize_routed_answer(
        "research",
        "Class S recall remains relatively low.",
        [make_evidence()],
    )

    assert "0.3092" in answer
    assert "### Interpretation" in answer
    assert "Class S recall remains relatively low." in answer


def test_class_performance_fast_path(monkeypatch):
    """Skip unnecessary answer-generation inference."""

    evidence = make_evidence()

    tool = SimpleNamespace(
        name="get_class_performance",
        description="Retrieve class-specific metrics.",
        inputSchema={"type": "object"},
    )

    response = SimpleNamespace(
        message=SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="get_class_performance",
                        arguments=evidence["arguments"],
                    )
                )
            ],
        )
    )

    chat = AsyncMock(
        side_effect=[response]
    )

    session = SimpleNamespace(
        initialize=AsyncMock(),
        list_tools=AsyncMock(
            return_value=SimpleNamespace(
                tools=[tool],
            )
        ),
        call_tool=AsyncMock(
            return_value=SimpleNamespace(
                isError=False,
                structuredContent=evidence["result"],
            )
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
        lambda **kwargs: SimpleNamespace(
            chat=chat,
        ),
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
            "What is the recall of S beats for CNN Stage 3?"
        )
    )

    assert chat.await_count == 1
    assert session.call_tool.await_count == 1

    assert result["tool_calls"][0]["tool"] == (
        "get_class_performance"
    )

    assert "0.3092" in result["answer"]

    assert "\\n" not in result["answer"]

    session.call_tool.assert_awaited_once_with(
        "get_class_performance",
        arguments=evidence["arguments"],
    )


def make_class_benchmark_evidence():
    """Generate a simulated 16-configuration class benchmark."""

    results = []

    for model in (
        "logistic",
        "random_forest",
        "xgboost",
        "cnn",
    ):
        for stage in ("S1", "S2", "S3", "S4"):

            row = make_class_result()

            row.update({
                "model": model,
                "stage": stage,
            })

            if (model, stage) == ("cnn", "S4"):

                row.update({
                    "precision": 0.2767744645107098,
                    "recall": 0.3587370713119216,
                    "f1_score": 0.31247036510194404,
                })

            elif (model, stage) != ("cnn", "S3"):

                row.update({
                    "precision": 0.20,
                    "recall": 0.10,
                    "f1_score": 2 * 0.20 * 0.10 / 0.30,
                })

            results.append(row)

    results.sort(
        key=lambda item: item["recall"],
        reverse=True,
    )

    return {
        "tool": "get_class_benchmark",
        "arguments": {
            "heartbeat_class": "S",
            "metric": "recall",
        },
        "result": {
            "evaluation": "Held-out benchmark DS2",
            "heartbeat_class": "S",
            "class_description": "Supraventricular ectopic beats",
            "ranking_metric": "recall",
            "configurations_evaluated": 16,
            "best_score": results[0]["recall"],
            "best_configurations": [
                {
                    "model": "cnn",
                    "stage": "S4",
                },
            ],
            "results": results,
        },
    }


def test_class_benchmark_table():
    """Render verified class rankings with valid Markdown."""

    answer = agent.format_class_benchmark_answer(
        [make_class_benchmark_evidence()]
    )

    assert "16 configurations" in answer
    assert "**0.3587**" in answer
    assert "**CNN S4**" in answer
    assert "\\n" not in answer

    assert (
        "| CNN | S4 | S | 0.2768 | 0.3587 | 0.3125 | 1,837 |"
        in answer
    )

    rows = [
        line
        for line in answer.splitlines()
        if line.startswith("| ")
    ]

    assert len(rows) == 18


def test_compact_class_benchmark_evidence():
    """Reduce redundant evidence without altering metric values."""

    evidence = make_class_benchmark_evidence()["result"]

    compact = agent.prepare_tool_evidence(
        "get_class_benchmark",
        evidence,
    )

    assert compact["configurations_evaluated"] == 16
    assert compact["best_score"] == evidence["best_score"]
    assert len(compact["results"]) == 16

    assert "class_description" not in compact["results"][0]

    assert (
        compact["results"][0]["recall"]
        == evidence["results"][0]["recall"]
    )


@pytest.mark.parametrize(
    "question, expected",
    [
        (
            (
                "Which model has the highest recall for S beats "
                "across all 16 configurations?"
            ),
            True,
        ),
        (
            "Rank all models by precision for V beats.",
            True,
        ),
        (
            "Compare CNN and XGBoost Stage 3.",
            False,
        ),
        (
            "Why is S-class recall low?",
            False,
        ),
    ],
)
def test_simple_class_ranking_question(question, expected):
    """Restrict ranking fast paths to eligible questions."""

    assert (
        agent.is_simple_class_ranking_question(question)
        is expected
    )


def test_class_benchmark_tool_permissions():
    """Permit rankings only in research and hybrid modes."""

    tool = SimpleNamespace(
        name="get_class_benchmark",
    )

    assert tool in agent.select_mcp_tools(
        [tool],
        "research",
    )

    assert tool in agent.select_mcp_tools(
        [tool],
        "hybrid",
    )

    assert tool not in agent.select_mcp_tools(
        [tool],
        "article",
    )


def test_class_benchmark_finalization():
    """Preserve the deterministic ranking during finalization."""

    answer = agent.finalize_routed_answer(
        "research",
        "",
        [make_class_benchmark_evidence()],
    )

    assert "**CNN S4**" in answer
    assert "**0.3587**" in answer


def test_class_benchmark_fast_path(monkeypatch):
    """Skip redundant LLM generation after benchmark retrieval."""

    evidence = make_class_benchmark_evidence()

    tool = SimpleNamespace(
        name="get_class_benchmark",
        description="Rank class-specific metrics.",
        inputSchema={"type": "object"},
    )

    response = SimpleNamespace(
        message=SimpleNamespace(
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="get_class_benchmark",
                        arguments=evidence["arguments"],
                    )
                )
            ],
        )
    )

    chat = AsyncMock(
        side_effect=[response]
    )

    session = SimpleNamespace(
        initialize=AsyncMock(),
        list_tools=AsyncMock(
            return_value=SimpleNamespace(
                tools=[tool],
            )
        ),
        call_tool=AsyncMock(
            return_value=SimpleNamespace(
                isError=False,
                structuredContent=evidence["result"],
            )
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
            "Which model has the highest recall for S beats "
            "across all 16 configurations?"
        )
    )

    assert chat.await_count == 1
    assert session.call_tool.await_count == 1

    assert "**0.3587**" in result["answer"]

    session.call_tool.assert_awaited_once_with(
        "get_class_benchmark",
        arguments=evidence["arguments"],
    )