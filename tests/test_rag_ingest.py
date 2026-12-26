"""Automated tests for research article ingestion."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cardionexus import rag_ingest


def read_jsonl(path):
    """Read records from a JSON Lines file."""

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]


def test_clean_page():
    """Repeated PDF footers should be removed."""

    text = (
        "Research methodology\n"
        "3\n"
        "All rights reserved. "
        "No reuse allowed without permission."
    )

    result = rag_ingest.clean_page(
        text,
        3,
    )

    assert result == "Research methodology"


def test_passage():
    """Only the requested section should be extracted."""

    text = (
        "Introduction "
        "Methods ECG preprocessing "
        "Results model performance"
    )

    result = rag_ingest.passage(
        text,
        start="Methods",
        end="Results",
    )

    assert result == "Methods ECG preprocessing"


def test_missing_boundary():
    """Missing section boundaries must fail safely."""

    with pytest.raises(ValueError):

        rag_ingest.passage(
            "Research article",
            start="Missing section",
        )


def test_chunk_overlap():
    """Adjacent chunks should preserve overlapping context."""

    chunks = list(
        rag_ingest.chunk_text(
            "one two three four five six seven",
            size=4,
            overlap=1,
        )
    )

    assert chunks == [
        "one two three four",
        "four five six seven",
    ]


def test_reject_unreviewed_pdf(tmp_path):
    """An unknown article version must not be indexed."""

    pdf = tmp_path / "unknown.pdf"

    pdf.write_bytes(
        b"Unreviewed document"
    )

    output = tmp_path / "rag"

    with pytest.raises(
        ValueError,
        match="Unreviewed PDF version",
    ):

        rag_ingest.ingest_article(
            pdf,
            output,
        )

    assert not output.exists()


def test_collection_separation(
    tmp_path,
    monkeypatch,
):
    """Historical benchmark scores must remain isolated."""

    pdf = tmp_path / "article.pdf"

    pdf.write_bytes(
        b"Simulated research article"
    )

    digest = hashlib.sha256(
        pdf.read_bytes()
    ).hexdigest()

    monkeypatch.setattr(
        rag_ingest,
        "ARTICLE_SHA256",
        digest,
    )

    pages = {
        1: "Historical abstract",
        2: "Introduction and research objectives",
        3: (
            "2.1 Dataset and Classification Targets "
            "Dataset selection methodology "
            "Table 1: Historical dataset statistics "
            "2.2 Signal Preprocessing"
        ),
        4: (
            "total of 255 samples. "
            "This procedure yielded historical data. "
            "2.3 Cumulative Input Stages"
        ),
        5: (
            "2.4 Development and Evaluation Procedure "
            "2.5 Classical Classifiers "
            "2.6 Convolutional Neural Network"
        ),
        6: (
            "CNN training procedure "
            "2.7 Outcomes and Statistical Scope"
        ),
        7: (
            "Historical results: "
            "CNN S3 0.5579, "
            "CNN S4 0.5740, "
            "XGBoost S4 0.5799."
        ),
        16: (
            "Historical discussion "
            "4.4 Limitations of the Study"
        ),
        17: (
            "External validation is required. "
            "5 Conclusion Historical findings"
        ),
        22: (
            "Historical confusion matrix "
            "E Feature Definitions"
        ),
        23: (
            "Mathematical feature definitions "
            "As an illustration of overfitting "
            "Historical learning curve "
            "References"
        ),
    }

    reader = SimpleNamespace(
        pages=[
            SimpleNamespace(
                extract_text=lambda page=page: pages.get(
                    page,
                    "Historical article content",
                )
            )
            for page in range(1, 26)
        ]
    )

    monkeypatch.setattr(
        rag_ingest,
        "PdfReader",
        lambda path: reader,
    )

    output = tmp_path / "rag"

    rag_ingest.ingest_article(
        pdf,
        output,
    )

    knowledge = read_jsonl(
        output / "knowledge.jsonl"
    )

    historical = read_jsonl(
        output / "historical.jsonl"
    )

    assert knowledge
    assert historical

    assert all(
        item["collection"] == "knowledge"
        for item in knowledge
    )

    assert all(
        item["collection"] == "historical"
        for item in historical
    )

    knowledge_text = " ".join(
        item["text"]
        for item in knowledge
    )

    historical_text = " ".join(
        item["text"]
        for item in historical
    )

    for score in [
        "0.5579",
        "0.5740",
        "0.5799",
    ]:

        assert score not in knowledge_text

        assert score in historical_text

    for item in knowledge + historical:

        assert item["sha256"] == digest

        assert item["version"]

        assert item["section"]

        assert item["page_start"] >= 1

        assert (
            item["page_end"]
            >= item["page_start"]
        )


def test_actual_article(tmp_path):
    """Verify separation using the actual research article."""

    pdf = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "documents"
        / "cardionexus_article.pdf"
    )

    if not pdf.exists():
        pytest.skip(
            "Local research article is unavailable."
        )

    output = tmp_path / "rag"

    rag_ingest.ingest_article(
        pdf,
        output,
    )

    knowledge = read_jsonl(
        output / "knowledge.jsonl"
    )

    historical = read_jsonl(
        output / "historical.jsonl"
    )

    knowledge_text = " ".join(
        item["text"]
        for item in knowledge
    )

    historical_text = " ".join(
        item["text"]
        for item in historical
    )

    for score in [
        "0.5579",
        "0.5740",
        "0.5799",
    ]:

        assert score not in knowledge_text

        assert score in historical_text

    expected_categories = {
        "background",
        "dataset_design",
        "preprocessing",
        "feature_engineering",
        "experimental_design",
        "model_methodology",
        "evaluation_methodology",
        "limitations",
    }

    assert {
        item["category"]
        for item in knowledge
    } == expected_categories