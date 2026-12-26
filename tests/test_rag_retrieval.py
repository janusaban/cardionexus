"""Regression tests for research knowledge embeddings and retrieval."""

import json

import httpx
import numpy as np
import pytest

from cardionexus import rag_embeddings, rag_ingest, rag_retrieval


@pytest.fixture
def mock_rag(tmp_path, monkeypatch):
    """Create a simulated knowledge index without a live Ollama server."""

    records = [
        {
            "id": "knowledge-1",
            "document": "cardionexus_article.pdf",
            "version": rag_ingest.ARTICLE_VERSION,
            "sha256": rag_ingest.ARTICLE_SHA256,
            "collection": "knowledge",
            "category": "feature_engineering",
            "section": "Feature engineering",
            "page_start": 4,
            "page_end": 4,
            "chunk": 1,
            "text": "RR intervals and waveform context.",
        },
        {
            "id": "knowledge-2",
            "document": "cardionexus_article.pdf",
            "version": rag_ingest.ARTICLE_VERSION,
            "sha256": rag_ingest.ARTICLE_SHA256,
            "collection": "knowledge",
            "category": "preprocessing",
            "section": "ECG preprocessing",
            "page_start": 3,
            "page_end": 4,
            "chunk": 1,
            "text": "Butterworth filtering and standardization.",
        },
        {
            "id": "knowledge-3",
            "document": "cardionexus_article.pdf",
            "version": rag_ingest.ARTICLE_VERSION,
            "sha256": rag_ingest.ARTICLE_SHA256,
            "collection": "knowledge",
            "category": "limitations",
            "section": "Study limitations",
            "page_start": 16,
            "page_end": 17,
            "chunk": 1,
            "text": "The study requires external validation.",
        },
    ]

    source = tmp_path / "knowledge.jsonl"

    source.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )

    state = {
        "digest": "mock-model-digest",
    }

    def handler(request):

        if request.url.path == "/api/tags":

            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": (
                                rag_embeddings.EMBEDDING_MODEL
                            ),
                            "digest": state["digest"],
                        }
                    ]
                },
            )

        if request.url.path == "/api/embed":

            payload = json.loads(
                request.content
            )

            texts = payload["input"]

            assert payload["truncate"] is False

            if texts[0].startswith(
                "search_document:"
            ):
                vectors = [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]

            else:

                assert texts[0].startswith(
                    "search_query:"
                )

                vectors = [
                    [0.0, 2.0, 0.0],
                ]

            return httpx.Response(
                200,
                json={
                    "embeddings": vectors,
                },
            )

        return httpx.Response(404)

    real_client = httpx.Client

    def make_client(**kwargs):

        return real_client(
            **kwargs,
            transport=httpx.MockTransport(
                handler
            ),
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        make_client,
    )

    index = (
        tmp_path
        / "knowledge_index.npz"
    )

    rag_embeddings.build_index(
        source,
        index,
    )

    return tmp_path, state


def test_index_dimensions(mock_rag):

    directory, _state = mock_rag

    with np.load(
        directory / "knowledge_index.npz",
        allow_pickle=False,
    ) as index:

        assert index["vectors"].shape == (3, 3)

        assert np.allclose(
            np.linalg.norm(
                index["vectors"],
                axis=1,
            ),
            1.0,
        )


def test_semantic_ranking(mock_rag):

    directory, _state = mock_rag

    results = rag_retrieval.search_research_article(
        "How were the signals filtered?",
        directory=directory,
        top_k=1,
    )

    assert len(results) == 1

    assert (
        results[0]["category"]
        == "preprocessing"
    )

    assert results[0]["similarity"] == 1.0


def test_metadata_filtering(mock_rag):

    directory, _state = mock_rag

    results = rag_retrieval.search_research_article(
        "What are the limitations?",
        categories=["limitations"],
        directory=directory,
    )

    assert len(results) == 1

    assert all(
        record["category"] == "limitations"
        for record in results
    )


def test_source_citations(mock_rag):

    directory, _state = mock_rag

    results = rag_retrieval.search_research_article(
        "Explain preprocessing.",
        top_k=1,
        directory=directory,
    )

    record = results[0]

    assert record["page_start"] == 3

    assert record["page_end"] == 4

    assert record["version"]

    assert record["document"]


def test_historical_category_rejected():

    with pytest.raises(
        ValueError,
        match="Only approved knowledge categories",
    ):

        rag_retrieval.search_research_article(
            "Which model performed best?",
            categories=["historical_results"],
        )


def test_historical_index_rejected(
    tmp_path,
):

    source = tmp_path / "historical.jsonl"

    source.write_text(
        json.dumps(
            {
                "collection": "historical",
                "category": "historical_results",
                "text": "Historical results",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Unapproved knowledge record",
    ):

        rag_embeddings.load_knowledge(
            source
        )


def test_empty_query():

    with pytest.raises(
        ValueError,
        match="Query must contain",
    ):

        rag_retrieval.search_research_article(
            ""
        )


def test_invalid_top_k():

    with pytest.raises(
        ValueError,
        match="top_k must be",
    ):

        rag_retrieval.search_research_article(
            "ECG research",
            top_k=100,
        )


def test_similarity_filtering(mock_rag):

    directory, _state = mock_rag

    results = rag_retrieval.search_research_article(
        "Explain preprocessing.",
        top_k=3,
        min_score=0.5,
        directory=directory,
    )

    assert len(results) == 1

    assert results[0]["similarity"] == 1.0


def test_model_digest_mismatch(mock_rag):

    directory, state = mock_rag

    state["digest"] = "different-model-digest"

    with pytest.raises(
        ValueError,
        match="Embedding model changed",
    ):

        rag_retrieval.search_research_article(
            "Explain preprocessing.",
            directory=directory,
        )


def test_stale_index(mock_rag):

    directory, _state = mock_rag

    path = directory / "knowledge.jsonl"

    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]

    records[0]["text"] = (
        "Updated feature engineering methodology."
    )

    path.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Stale or mismatched knowledge index",
    ):

        rag_retrieval.load_index(
            directory
        )