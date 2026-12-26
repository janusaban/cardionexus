"""Tests for the research article MCP tool."""

from unittest.mock import Mock

import pytest

from cardionexus import mcp_server


def test_search_research_article(monkeypatch):

    passage = {
        "id": "knowledge-test-1",
        "document": "cardionexus_article.pdf",
        "version": "test-version",
        "category": "limitations",
        "section": "4.4 Limitations of the Study",
        "page_start": 16,
        "page_end": 17,
        "similarity": 0.69211,
        "text": "External validation is required.",
    }

    retrieve = Mock(
        return_value=[passage]
    )

    monkeypatch.setattr(
        mcp_server.rag_retrieval,
        "search_research_article",
        retrieve,
    )

    result = mcp_server.search_research_article(
        query="What are the study limitations?",
        top_k=2,
        categories=["limitations"],
    )

    assert result["source"] == "research_article"

    assert result["collection"] == "knowledge"

    assert result["result_count"] == 1

    assert result["passages"][0] == passage

    retrieve.assert_called_once_with(
        query="What are the study limitations?",
        top_k=2,
        categories=["limitations"],
    )


def test_empty_retrieval_results(monkeypatch):

    monkeypatch.setattr(
        mcp_server.rag_retrieval,
        "search_research_article",
        Mock(return_value=[]),
    )

    result = mcp_server.search_research_article(
        query="Missing evidence",
    )

    assert result["result_count"] == 0

    assert result["passages"] == []


def test_invalid_top_k():

    with pytest.raises(
        ValueError,
        match="top_k must be",
    ):

        mcp_server.search_research_article(
            query="Research methodology",
            top_k=10,
        )


def test_historical_results_rejected():

    with pytest.raises(
        ValueError,
        match="Only approved knowledge categories",
    ):

        mcp_server.search_research_article(
            query="Which model performed best?",
            categories=["historical_results"],
        )