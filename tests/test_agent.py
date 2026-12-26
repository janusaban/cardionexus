"""Automated tests for the CardioNexus AI agent."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cardionexus import agent


def make_response(content="", calls=()):
    """Create a simulated LLM response."""

    return SimpleNamespace(
        message=SimpleNamespace(
            content=content,
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name=name,
                        arguments=arguments,
                    )
                )
                for name, arguments in calls
            ],
        )
    )


@pytest.fixture
def mock_agent(monkeypatch):
    """Simulate Ollama and MCP without running live servers."""

    def setup(
        responses,
        tool_error=False,
        intent="research",
    ):

        tool = SimpleNamespace(
            name="get_model_performance",
            description="Retrieve model performance.",
            inputSchema={
                "type": "object",
                "properties": {
                    "model": {"type": "string"},
                    "stage": {"type": "string"},
                },
                "required": ["model", "stage"],
            },
        )

        chat = AsyncMock(side_effect=responses)

        monkeypatch.setattr(
            agent,
            "classify_intent",
            AsyncMock(return_value=intent),
        )

        session = SimpleNamespace(
            initialize=AsyncMock(),
            list_tools=AsyncMock(
                return_value=SimpleNamespace(
                    tools=[tool]
                )
            ),
            call_tool=AsyncMock(
                return_value=SimpleNamespace(
                    isError=tool_error,
                    structuredContent={
                        "macro_f1": 0.6155,
                    },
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
            "AsyncClient",
            lambda **kwargs: SimpleNamespace(
                chat=chat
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

        return session, chat

    return setup


def test_convert_mcp_tools():

    tool = SimpleNamespace(
        name="example",
        description="Example tool",
        inputSchema={"type": "object"},
    )

    result = agent.convert_mcp_tools([tool])

    assert result[0]["type"] == "function"

    assert result[0]["function"]["name"] == "example"

    assert result[0]["function"]["parameters"] == {
        "type": "object"
    }


def test_single_tool_call(mock_agent):

    session, chat = mock_agent([
        make_response(
            calls=[
                (
                    "get_model_performance",
                    {"model": "cnn", "stage": "S3"},
                ),
            ]
        ),
        make_response(content="Macro F1 is 0.6155."),
    ])

    result = asyncio.run(
        agent.run_agent("What is CNN S3 macro F1?")
    )

    assert result["answer"] == "Macro F1 is 0.6155."
    assert len(result["tool_calls"]) == 1
    assert session.call_tool.await_count == 1
    assert chat.await_count == 2


def test_multiple_tool_calls(mock_agent):

    session, _chat = mock_agent([
        make_response(
            calls=[
                (
                    "get_model_performance",
                    {"model": "cnn", "stage": "S3"},
                ),
                (
                    "get_model_performance",
                    {"model": "xgboost", "stage": "S3"},
                ),
            ]
        ),
        make_response(content="Comparison completed."),
    ])

    result = asyncio.run(
        agent.run_agent("Compare both models.")
    )

    assert len(result["tool_calls"]) == 2

    assert session.call_tool.await_count == 2

    assert (
        result["tool_calls"][0]["arguments"]["model"]
        == "cnn"
    )

    assert (
        result["tool_calls"][1]["arguments"]["model"]
        == "xgboost"
    )


def test_missing_tool_call(mock_agent):

    mock_agent([
        make_response(content="An unsupported answer.")
    ])

    with pytest.raises(
        RuntimeError,
        match="No research tools were used",
    ):

        asyncio.run(
            agent.run_agent("What is the macro F1?")
        )


def test_unknown_tool(mock_agent):

    mock_agent([
        make_response(
            calls=[("unknown_tool", {})]
        ),
    ])

    with pytest.raises(
        RuntimeError,
        match="Unknown tool",
    ):

        asyncio.run(
            agent.run_agent("Retrieve results.")
        )


def test_tool_execution_failure(mock_agent):

    mock_agent(
        [
            make_response(
                calls=[
                    (
                        "get_model_performance",
                        {"model": "cnn", "stage": "S3"},
                    )
                ]
            )
        ],
        tool_error=True,
    )

    with pytest.raises(
        RuntimeError,
        match="Tool execution failed",
    ):

        asyncio.run(
            agent.run_agent("Get CNN results.")
        )


def test_maximum_rounds(mock_agent, monkeypatch):

    monkeypatch.setattr(agent, "MAX_ROUNDS", 1)

    mock_agent([
        make_response(
            calls=[
                (
                    "get_model_performance",
                    {"model": "cnn", "stage": "S3"},
                )
            ]
        ),
    ])

    with pytest.raises(
        RuntimeError,
        match="maximum number of rounds",
    ):

        asyncio.run(
            agent.run_agent("Get CNN results.")
        )


def test_empty_question():

    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):

        asyncio.run(
            agent.run_agent("")
        )


@pytest.mark.parametrize(
    "greeting",
    ["Hello", "Hi!", "Good morning"],
)
def test_greeting(greeting):

    result = asyncio.run(
        agent.run_agent(greeting)
    )

    assert "CardioNexus" in result["answer"]
    assert result["tool_calls"] == []


@pytest.mark.parametrize(
    "content, expected",
    [
        (
            '{"intent":"general","needs_clarification":false}',
            "general",
        ),
        (
            '{"intent":"research","needs_clarification":false}',
            "research",
        ),
        (
            '{"intent":"out_of_scope","needs_clarification":false}',
            "out_of_scope",
        ),
        (
            '{"intent":"clarification","needs_clarification":true}',
            "clarification",
        ),
        (
            '{"intent":"research","needs_clarification":true}',
            "clarification",
        ),
        (
            '{"intent":"unknown","needs_clarification":false}',
            "clarification",
        ),
        (
            '{"intent":"research"}',
            "clarification",
        ),
        (
            "invalid JSON",
            "clarification",
        ),
        (
            "[]",
            "clarification",
        ),
    ],
)
def test_intent_classifier(content, expected):

    client = SimpleNamespace(
        chat=AsyncMock(
            return_value=make_response(
                content=content,
            )
        )
    )

    result = asyncio.run(
        agent.classify_intent(
            client,
            "Example question",
            agent.DEFAULT_MODEL,
        )
    )

    assert result == expected

def test_general_conversation(mock_agent):

    session, chat = mock_agent(
        [
            make_response(
                content=(
                    "Machine learning learns "
                    "patterns from data."
                )
            ),
        ],
        intent="general",
    )

    result = asyncio.run(
        agent.run_agent(
            "What is machine learning?"
        )
    )

    assert "Machine learning" in result["answer"]
    assert result["tool_calls"] == []
    assert session.call_tool.await_count == 0
    assert chat.await_count == 1


def test_out_of_scope_question(mock_agent):

    session, chat = mock_agent(
        [],
        intent="out_of_scope",
    )

    result = asyncio.run(
        agent.run_agent(
            "What is the capital of Japan?"
        )
    )

    assert "CardioNexus" in result["answer"]
    assert result["tool_calls"] == []

    assert session.initialize.await_count == 0
    assert session.call_tool.await_count == 0
    assert chat.await_count == 0


def test_clarification_question(mock_agent):

    session, chat = mock_agent(
        [
            make_response(
                content=(
                    "Which models or feature stages "
                    "would you like to compare?"
                )
            ),
        ],
        intent="clarification",
    )

    result = asyncio.run(
        agent.run_agent(
            "Which one is better?"
        )
    )

    assert "would you like to compare" in result["answer"]
    assert result["tool_calls"] == []

    assert session.initialize.await_count == 0
    assert session.call_tool.await_count == 0
    assert chat.await_count == 1

@pytest.mark.parametrize(
    "question, proposed_metric, expected_metric",
    [
        (
            ("Compare CNN Stage 3 and XGBoost Stage 3 "
            "and explain why our study used macro F1."),
            "macro_f1",
            None,
        ),
        (
            ("Which model performs best overall and "
            "why did our study choose macro F1?"),
            "macro_f1",
            "macro_f1",
        ),
        (
            ("Which model has the highest accuracy overall "
            "and why did our study choose macro F1?"),
            "accuracy",
            "accuracy",
        ),
        (
            ("Which model has the highest accuracy overall "
            "and why did our study choose macro F1?"),
            "macro_f1",
            None,
        ),
    ],
)
def test_classifier_validates_hybrid_plan(
    question,
    proposed_metric,
    expected_metric,
):

    content = (
        '{"intent":"hybrid",'
        '"needs_clarification":false,'
        f'"overall_benchmark_metric":"{proposed_metric}"'
        '}'
    )

    client = SimpleNamespace(
        chat=AsyncMock(
            return_value=make_response(content=content)
        )
    )

    result = asyncio.run(
        agent.classify_intent(
            client,
            question,
            agent.DEFAULT_MODEL,
            include_plan=True,
        )
    )

    assert result["intent"] == "hybrid"

    assert (
        result["overall_benchmark_metric"]
        == expected_metric
    )
