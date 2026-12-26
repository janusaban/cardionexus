"""Retrieve relevant passages from the CardioNexus knowledge index."""

import argparse
import json
import os
from pathlib import Path

import httpx
import numpy as np

from cardionexus.rag_embeddings import (
    EMBEDDING_MODEL,
    KNOWLEDGE_CATEGORIES,
    OLLAMA_URL,
    embed_texts,
    get_model_digest,
    load_knowledge,
)

RAG_DIR = Path(
    os.getenv(
        "CARDIONEXUS_RAG_DIR",
        "data/rag",
    )
)


def load_index(directory: Path):
    """Validate the index against the reviewed knowledge collection."""

    records, source_hash = load_knowledge(
        directory / "knowledge.jsonl"
    )

    with np.load(
        directory / "knowledge_index.npz",
        allow_pickle=False,
    ) as index:

        vectors = index["vectors"]

        saved_records = json.loads(
            str(index["records"].item())
        )

        model = str(
            index["model"].item()
        )

        digest = str(
            index["model_digest"].item()
        )

        saved_hash = str(
            index["source_sha256"].item()
        )

    if (
        model != EMBEDDING_MODEL
        or saved_hash != source_hash
        or saved_records != records
    ):
        raise ValueError(
            "Stale or mismatched knowledge index. "
            "Rebuild embeddings."
        )

    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(records)
        or vectors.shape[1] == 0
        or not np.isfinite(vectors).all()
        or not np.allclose(
            np.linalg.norm(
                vectors,
                axis=1,
            ),
            1.0,
            atol=1e-5,
        )
    ):
        raise ValueError(
            "Invalid knowledge index vectors."
        )

    return records, vectors, digest


def search_research_article(
    query: str,
    top_k: int = 3,
    categories: list[str] | None = None,
    *,
    directory: Path = RAG_DIR,
    min_score: float | None = None,
):
    """Search research knowledge without historical results."""

    query = query.strip()

    if not query or len(query) > 2000:
        raise ValueError(
            "Query must contain 1 to 2000 characters."
        )

    if not 1 <= top_k <= 5:
        raise ValueError(
            "top_k must be between 1 and 5."
        )

    if (
        min_score is not None
        and not -1 <= min_score <= 1
    ):
        raise ValueError(
            "min_score must be between -1 and 1."
        )

    selected = (
        KNOWLEDGE_CATEGORIES
        if categories is None
        else set(categories)
    )

    if (
        not selected
        or not selected <= KNOWLEDGE_CATEGORIES
    ):
        raise ValueError(
            "Only approved knowledge categories "
            "are searchable."
        )

    records, vectors, digest = load_index(
        directory
    )

    candidates = [
        i
        for i, record in enumerate(records)
        if record["category"] in selected
    ]

    if not candidates:
        return []

    with httpx.Client(
        base_url=OLLAMA_URL,
        timeout=60.0,
    ) as client:

        if (
            get_model_digest(
                client,
                EMBEDDING_MODEL,
            )
            != digest
        ):
            raise ValueError(
                "Embedding model changed. "
                "Rebuild the index."
            )

        query_vector = embed_texts(
            client,
            [query],
            prefix="search_query",
        )[0]

    if (
        query_vector.shape[0]
        != vectors.shape[1]
    ):
        raise ValueError(
            "Query and index dimensions do not match."
        )

    scores = np.clip(
        vectors[candidates] @ query_vector,
        -1,
        1,
    )

    ordered = np.argsort(
        -scores,
        kind="stable",
    )

    results = []

    for position in ordered[:top_k]:

        score = float(scores[position])

        if (
            min_score is not None
            and score < min_score
        ):
            continue

        record = records[
            candidates[position]
        ]

        results.append(
            {
                **record,
                "similarity": round(
                    score,
                    6,
                ),
            }
        )

    return results


def main():
    """Test semantic retrieval from the command line."""

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--query",
        required=True,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--category",
        action="append",
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=RAG_DIR,
    )

    parser.add_argument(
        "--min-score",
        type=float,
    )

    args = parser.parse_args()

    results = search_research_article(
        args.query,
        args.top_k,
        args.category,
        directory=args.directory,
        min_score=args.min_score,
    )

    print(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
