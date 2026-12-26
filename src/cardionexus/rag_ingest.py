"""Prepare versioned research article passages for CardioNexus RAG."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from pypdf import PdfReader

ARTICLE_SHA256 = (
    "cb6a8eedeeaa95b9225e2ca3344fb10326004a5db82e9976e568ec0d7505309c"
)

ARTICLE_VERSION = "medRxiv:2026.10.04.26364683v1"


def clean_page(text, page):
    """Remove the repeated preprint footer and page number."""

    text = text.split(
        "All rights reserved.", 1
    )[0].strip()

    text = re.sub(
        rf"(?m)^\s*{page}\s*$",
        "",
        text,
    )

    return re.sub(
        r"T\s+able\s+(\d+):",
        r"Table \1:",
        text,
    ).strip()


def passage(text, start=None, end=None):
    """Extract a reviewed section using explicit boundaries."""

    if start:
        text = text[text.index(start):]

    if end:
        text = text[:text.index(end)]

    return text.strip()


def chunk_text(text, size=200, overlap=30):
    """Create overlapping chunks while preserving source text."""

    words = list(re.finditer(r"\S+", text))

    for i in range(0, len(words), size - overlap):

        first = words[i].start()

        last = words[
            min(i + size, len(words)) - 1
        ].end()

        yield text[first:last]

        if i + size >= len(words):
            break


def ingest_article(path: Path, output_dir: Path):
    """Build separate knowledge and historical collections."""

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if digest != ARTICLE_SHA256:
        raise ValueError(
            "Unreviewed PDF version. "
            "Review section boundaries first."
        )

    reader = PdfReader(path)

    p = {
        page: clean_page(
            pdf_page.extract_text(),
            page,
        )
        for page, pdf_page in enumerate(
            reader.pages,
            start=1,
        )
    }

    knowledge = [
        (
            "background",
            "1 Introduction",
            2,
            2,
            p[2],
        ),
        (
            "dataset_design",
            "2.1 Dataset and Classification Targets",
            3,
            3,
            passage(
                p[3],
                "2.1 Dataset",
                "Table 1:",
            ),
        ),
        (
            "preprocessing",
            "2.2 Signal Preprocessing and Beat Construction",
            3,
            4,
            passage(
                p[3],
                "2.2 Signal",
            )
            + " "
            + passage(
                p[4],
                "total of 255 samples.",
                "This procedure yielded",
            ),
        ),
        (
            "feature_engineering",
            "2.3 Cumulative Input Stages",
            4,
            4,
            passage(
                p[4],
                "2.3 Cumulative",
            ),
        ),
        (
            "experimental_design",
            "2.4 Development and Evaluation Procedure",
            5,
            5,
            passage(
                p[5],
                "2.4 Development",
                "2.5 Classical",
            ),
        ),
        (
            "model_methodology",
            "2.5 Classical Classifiers",
            5,
            5,
            passage(
                p[5],
                "2.5 Classical",
                "2.6 Convolutional",
            ),
        ),
        (
            "model_methodology",
            "2.6 CNN Classifier",
            5,
            6,
            passage(
                p[5],
                "2.6 Convolutional",
            )
            + " "
            + passage(
                p[6],
                end="2.7 Outcomes",
            ),
        ),
        (
            "evaluation_methodology",
            "2.7 Outcomes and Statistical Scope",
            6,
            6,
            passage(
                p[6],
                "2.7 Outcomes",
            ),
        ),
        (
            "limitations",
            "4.4 Limitations of the Study",
            16,
            17,
            passage(
                p[16],
                "4.4 Limitations",
            )
            + "\n"
            + passage(
                p[17],
                end="5 Conclusion",
            ),
        ),
        (
            "feature_engineering",
            "Appendix E: Feature Definitions",
            22,
            23,
            passage(
                p[22],
                "E Feature Definitions",
            )
            + "\n"
            + passage(
                p[23],
                end="As an illustration of overfitting",
            ),
        ),
    ]

    historical = [
        (
            "historical_results",
            f"Article page {page}",
            page,
            page,
            p[page],
        )
        for page in [
            1,
            3,
            4,
            *range(7, 23),
        ]
    ]

    historical.append(
        (
            "historical_results",
            "Appendix E: Training example",
            23,
            23,
            passage(
                p[23],
                "As an illustration of overfitting",
                "References",
            ),
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for collection, sections in [
        ("knowledge", knowledge),
        ("historical", historical),
    ]:

        records = []

        for category, section, first, last, content in sections:

            for part, chunk in enumerate(
                chunk_text(content),
                start=1,
            ):

                records.append(
                    {
                        "id": (
                            f"{collection}-{first}-"
                            f"{len(records) + 1}"
                        ),
                        "document": path.name,
                        "version": ARTICLE_VERSION,
                        "sha256": digest,
                        "collection": collection,
                        "category": category,
                        "section": section,
                        "page_start": first,
                        "page_end": last,
                        "chunk": part,
                        "text": chunk,
                    }
                )

        target = output_dir / f"{collection}.jsonl"

        target.write_text(
            "".join(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
                for record in records
            ),
            encoding="utf-8",
        )

        print(
            f"{collection}: {len(records)} chunks "
            f"-> {target}"
        )


def main():
    """Run article ingestion from the command line."""

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path(
            "data/documents/cardionexus_article.pdf"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/rag"),
    )

    args = parser.parse_args()

    ingest_article(
        args.pdf,
        args.output,
    )


if __name__ == "__main__":
    main()