"""Regression tests for CardioNexus hybrid agent routing."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cardionexus import agent


def make_response(content="", calls=()):
    """Simulate an Ollama response."""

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


def make_article_result():
    """Simulate approved article knowledge retrieval."""

    return {
        "source": "research_article",
        "collection": "knowledge",
        "result_count": 1,
        "passages": [
            {
                "id": "knowledge-6-1",
                "document": "cardionexus_article.pdf",
                "version": "test-version",
                "category": "evaluation_methodology",
                "section": "2.7 Outcomes and Statistical Scope",
                "page_start": 6,
                "page_end": 6,
                "similarity": 0.85,
                "text": (
                    "The primary outcome was DS2 macro F1, "
                    "the unweighted mean of the four class F1 scores."
                ),
            }
        ],
    }


def make_benchmark_result():
    """Simulate verified current benchmark evidence."""

    return {
        "evaluation": "Held-out benchmark DS2",
        "ranking_metric": "macro_f1",
        "configurations_evaluated": 1,
        "best_score": 0.6155104449969058,
        "best_configurations": [
            {
                "model": "cnn",
                "stage": "S3",
            }
        ],
        "results": [
            {
                "model": "cnn",
                "stage": "S3",
                "macro_f1": 0.6155104449969058,
                "accuracy": 0.916334581169746,
                "balanced_accuracy": 0.6537102234494796,
                "weighted_f1": 0.9227371407927808,
                "macro_precision": 0.5882688652409768,
                "macro_recall": 0.6537102234494797,
                "mcc": 0.625986845584299,
            }
        ],
    }


@pytest.fixture
def mock_agent(monkeypatch):
    """Mock Ollama and MCP without using live servers."""

    def setup(intent, responses, article_result=None):

        if article_result is None:
            article_result = make_article_result()

        available_tools = [
            SimpleNamespace(
                name=name,
                description=f"Test tool: {name}",
                inputSchema={"type": "object"},
            )
            for name in [
                "search_research_article",
                "get_model_benchmark",
                "get_research_artifacts",
                "get_feature_stages",
            ]
        ]

        async def execute_tool(name, arguments=None):

            if name == "search_research_article":
                result = article_result

            elif name == "get_model_benchmark":
                result = make_benchmark_result()

            else:
                raise AssertionError(
                    f"Unexpected tool call: {name}"
                )

            return SimpleNamespace(
                isError=False,
                structuredContent=result,
            )

        chat = AsyncMock(side_effect=responses)

        session = SimpleNamespace(
            initialize=AsyncMock(),
            list_tools=AsyncMock(
                return_value=SimpleNamespace(
                    tools=available_tools,
                )
            ),
            call_tool=AsyncMock(
                side_effect=execute_tool,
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
            AsyncMock(return_value=intent),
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

        return session, chat

    return setup


def test_article_mandatory_retrieval(mock_agent):
    """Article questions must retrieve approved article passages."""

    session, chat = mock_agent(
        intent="article",
        responses=[
            make_response(
                content="Macro F1 weights every class equally."
            )
        ],
    )

    result = asyncio.run(
        agent.run_agent(
            "How was macro F1 defined in our study?"
        )
    )

    assert session.call_tool.await_count == 1

    assert result["tool_calls"][0]["tool"] == (
        "search_research_article"
    )

    assert "cardionexus_article.pdf" in result["answer"]
    assert chat.await_count == 1


def test_hybrid_requires_both_sources(mock_agent):
    """Hybrid questions must retrieve article and benchmark evidence."""

    session, chat = mock_agent(
        intent="hybrid",
        responses=[
            make_response(
                calls=[
                    (
                        "get_model_benchmark",
                        {"metric": "macro_f1"},
                    ),
                ]
            ),
            make_response(
                content="Macro F1 assigns equal weight to each class."
            ),
        ],
    )

    result = asyncio.run(
        agent.run_agent(
            "Which model performs best overall and "
            "why did our study choose macro F1?"
        )
    )

    assert session.call_tool.await_count == 2

    assert [
        call["tool"]
        for call in result["tool_calls"]
    ] == [
        "search_research_article",
        "get_model_benchmark",
    ]

    assert "Current benchmark" in result["answer"]
    assert "Article context" in result["answer"]
    assert "0.6155" in result["answer"]
    assert "cardionexus_article.pdf" in result["answer"]

    assert chat.await_count == 2


def test_research_does_not_retrieve_article(mock_agent):
    """Current benchmark questions must not use article results."""

    session, chat = mock_agent(
        intent="research",
        responses=[
            make_response(
                calls=[
                    (
                        "get_model_benchmark",
                        {"metric": "macro_f1"},
                    ),
                ]
            ),
        ],
    )

    result = asyncio.run(
        agent.run_agent(
            "Which model performs best overall?"
        )
    )

    assert session.call_tool.await_count == 1

    assert result["tool_calls"][0]["tool"] == (
        "get_model_benchmark"
    )

    assert "0.6155" in result["answer"]
    assert chat.await_count == 1


def test_empty_article_evidence(mock_agent):
    """Do not generate unsupported article answers."""

    session, chat = mock_agent(
        intent="article",
        responses=[],
        article_result={
            "source": "research_article",
            "collection": "knowledge",
            "result_count": 0,
            "passages": [],
        },
    )

    result = asyncio.run(
        agent.run_agent(
            "What are the limitations of our research?"
        )
    )

    assert session.call_tool.await_count == 1
    assert chat.await_count == 0

    assert "sufficient" in result["answer"].lower()


def test_hybrid_benchmark_fast_path(mock_agent):
    """Hybrid fast path must skip redundant LLM tool selection."""

    session, chat = mock_agent(
        intent={
            "intent": "hybrid",
            "overall_benchmark_metric": "macro_f1",
        },
        responses=[
            make_response(
                content="Macro F1 gives equal weight to each class."
            )
        ],
    )

    result = asyncio.run(
        agent.run_agent(
            "Which model performs best overall and "
            "why did our study choose macro F1?"
        )
    )

    assert session.call_tool.await_count == 2

    assert chat.await_count == 1

    assert [
        call["tool"]
        for call in result["tool_calls"]
    ] == [
        "search_research_article",
        "get_model_benchmark",
    ]

    assert result["tool_calls"][0]["arguments"]["query"] == (
        "why did our study choose macro F1?"
    )

    assert result["tool_calls"][1]["arguments"] == {
        "metric": "macro_f1"
    }

    assert not chat.await_args.kwargs.get("tools")

    assert "Current benchmark" in result["answer"]
    assert "Article context" in result["answer"]
    assert "0.6155" in result["answer"]
    assert "cardionexus_article.pdf" in result["answer"]


@pytest.mark.parametrize(
    "question, metric, expected",
    [
        (
            ("Which model performs best overall and "
            "why did our study choose macro F1?"),
            "macro_f1",
            True,
        ),
        (
            ("Which model has the highest accuracy overall and "
            "why did our study choose macro F1?"),
            "accuracy",
            True,
        ),
        (
            ("Which model has the highest accuracy overall and "
            "why did our study choose macro F1?"),
            "macro_f1",
            False,
        ),
        (
            ("Compare CNN and XGBoost Stage 3 and "
            "why did our study choose macro F1?"),
            "macro_f1",
            False,
        ),
        (
            ("Which model performs best overall and "
            "what is the recall of S beats?"),
            "macro_f1",
            False,
        ),
    ],
)
def test_validate_overall_plan(
    question,
    metric,
    expected,
):
    """Only eligible research questions use the fast path."""

    plan = agent.validate_overall_plan(
        question,
        metric,
    )

    assert (plan is not None) is expected


def test_fast_path_preserves_conversation_context():
    """Questions with history retain the regular agent workflow."""

    history = [
        {
            "role": "user",
            "content": "Compare CNN and XGBoost Stage 3.",
        },
        {
            "role": "assistant",
            "content": "Here is the comparison.",
        },
    ]

    result = agent.validate_overall_plan(
        "Which model performs best overall and "
        "why did our study choose macro F1?",
        "macro_f1",
        history=history,
    )

    assert result is None