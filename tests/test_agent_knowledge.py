"""Tests for deterministic research knowledge routing."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from cardionexus import agent, mcp_server
from cardionexus.agent_knowledge import (
    FAQ_TOOL,
    render_verified_faq_answer,
    resolve_article_faq,
    select_verified_faq_passages,
)


@pytest.fixture
def passages():
    return [
        {
            "id": "knowledge-6-15",
            "document": "cardionexus_article.pdf",
            "section": "2.7 Outcomes and Statistical Scope",
            "version": "test-version",
            "page_start": 6,
            "page_end": 6,
            "text": (
                "The primary outcome was DS2 macro F1, "
                "the unweighted mean of the four class F1 scores."
            ),
        },
        {
            "id": "knowledge-5-9",
            "document": "cardionexus_article.pdf",
            "section": "2.4 Development and Evaluation Procedure",
            "version": "test-version",
            "page_start": 5,
            "page_end": 5,
            "text": (
                "One configuration per stage was selected by "
                "mean validation macro F1, with mean balanced "
                "accuracy as a secondary criterion. "
                "CNN checkpoints used validation macro F1, "
                "with balanced accuracy as a tie-breaker."
            ),
        },
    ]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "Why did our study choose macro F1?",
            "macro_f1_rationale",
        ),
        (
            "Why did our study use macro F1?",
            "macro_f1_rationale",
        ),
        (
            "What is macro F1?",
            None,
        ),
        (
            "Critically evaluate macro F1 and our study limitations.",
            None,
        ),
    ],
)
def test_verified_question_routing(question, expected):
    assert resolve_article_faq(question) == expected


def test_missing_article_evidence(passages):
    with pytest.raises(ValueError, match="evidence unavailable"):
        select_verified_faq_passages(
            "macro_f1_rationale",
            passages[:1],
        )


def test_changed_article_evidence(passages):
    passages[0]["text"] = "Unrelated methodology."

    with pytest.raises(ValueError, match="evidence has changed"):
        render_verified_faq_answer(
            "macro_f1_rationale",
            passages,
        )


def test_verified_tool_without_semantic_search(monkeypatch, passages):
    loader = Mock(return_value=(passages, "test-hash"))
    search = Mock()

    monkeypatch.setattr(
        mcp_server.rag_embeddings, "load_knowledge", loader
    )

    monkeypatch.setattr(
        mcp_server.rag_retrieval, "search_research_article", search
    )

    result = mcp_server.get_verified_article_faq(
        "macro_f1_rationale"
    )

    assert result["result_count"] == 2
    assert result["retrieval_method"] == "verified_source_lookup"

    loader.assert_called_once()
    search.assert_not_called()


def test_verified_route_without_llm(monkeypatch, passages):
    client_factory = Mock()
    classifier = AsyncMock()

    monkeypatch.setattr(agent, "AsyncClient", client_factory)
    monkeypatch.setattr(agent, "classify_intent", classifier)

    tool = SimpleNamespace(name=FAQ_TOOL)

    data = {
        "source": "research_article",
        "collection": "knowledge",
        "topic": "macro_f1_rationale",
        "retrieval_method": "verified_source_lookup",
        "passages": passages,
    }

    session = SimpleNamespace(
        initialize=AsyncMock(),
        list_tools=AsyncMock(
            return_value=SimpleNamespace(tools=[tool])
        ),
        call_tool=AsyncMock(
            return_value=SimpleNamespace(
                isError=False,
                structuredContent=data,
            )
        ),
    )

    @asynccontextmanager
    async def mock_stdio(*args, **kwargs):
        yield None, None

    @asynccontextmanager
    async def mock_session(*args, **kwargs):
        yield session

    monkeypatch.setattr(agent, "stdio_client", mock_stdio)
    monkeypatch.setattr(agent, "ClientSession", mock_session)

    result = asyncio.run(
        agent.run_agent("Why did our study choose macro F1?")
    )

    assert "Equal class weighting" in result["answer"]
    assert "Retrieved article sources" in result["answer"]
    assert "2.7 Outcomes and Statistical Scope" in result["answer"]
    assert "2.4 Development and Evaluation Procedure" in result["answer"]

    assert result["tool_calls"][0]["tool"] == FAQ_TOOL

    client_factory.assert_not_called()
    classifier.assert_not_awaited()

    session.call_tool.assert_awaited_once_with(
        FAQ_TOOL,
        arguments={"topic": "macro_f1_rationale"},
    )
