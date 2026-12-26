"""Build the local CardioNexus research knowledge vector index."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import httpx
import numpy as np

from cardionexus.rag_ingest import (
    ARTICLE_SHA256,
    ARTICLE_VERSION,
)

OLLAMA_URL = os.getenv(
    "CARDIONEXUS_OLLAMA_URL",
    "http://127.0.0.1:11434",
)

EMBEDDING_MODEL = "nomic-embed-text:v1.5"

KNOWLEDGE_CATEGORIES = {
    "background",
    "dataset_design",
    "preprocessing",
    "feature_engineering",
    "experimental_design",
    "model_methodology",
    "evaluation_methodology",
    "limitations",
}


def load_knowledge(path):
    """Load only reviewed knowledge records."""

    raw = path.read_bytes()

    records = [
        json.loads(line)
        for line in raw.decode(
            "utf-8"
        ).splitlines()
        if line.strip()
    ]

    if not records:
        raise ValueError(
            "Knowledge collection is empty."
        )

    seen = set()

    for record in records:

        if (
            record["collection"] != "knowledge"
            or record["category"] not in KNOWLEDGE_CATEGORIES
            or record["sha256"] != ARTICLE_SHA256
            or record["version"] != ARTICLE_VERSION
        ):
            raise ValueError(
                "Unapproved knowledge record."
            )

        if (
            not record["text"].strip()
            or record["id"] in seen
        ):
            raise ValueError(
                "Empty or duplicate knowledge record."
            )

        seen.add(record["id"])

    return (
        records,
        hashlib.sha256(raw).hexdigest(),
    )


def get_model_digest(client, model):
    """Identify the installed embedding model."""

    response = client.get("/api/tags")

    response.raise_for_status()

    for item in response.json()["models"]:

        if item["name"] == model:
            return item["digest"]

    raise RuntimeError(
        f"Embedding model is not installed: {model}"
    )


def embed_texts(
    client,
    texts,
    prefix,
    model=EMBEDDING_MODEL,
):
    """Generate normalized document or query vectors."""

    if prefix not in {
        "search_document",
        "search_query",
    }:
        raise ValueError(
            "Invalid embedding task."
        )

    if not texts or any(
        not text.strip()
        for text in texts
    ):
        raise ValueError(
            "Embedding input must not be empty."
        )

    response = client.post(
        "/api/embed",
        json={
            "model": model,
            "input": [
                f"{prefix}: {text}"
                for text in texts
            ],
            "truncate": False,
        },
    )

    response.raise_for_status()

    vectors = np.asarray(
        response.json()["embeddings"],
        dtype=np.float32,
    )

    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(texts)
        or vectors.shape[1] == 0
        or not np.isfinite(vectors).all()
    ):
        raise ValueError(
            "Invalid embedding response."
        )

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )

    if (
        not np.isfinite(norms).all()
        or np.any(norms == 0)
    ):
        raise ValueError(
            "Invalid embedding vector magnitude."
        )

    return vectors / norms


def build_index(
    source: Path,
    output: Path,
):
    """Encode approved passages and save a local index."""

    records, source_hash = load_knowledge(
        source
    )

    texts = [
        f"{record['section']}\n{record['text']}"
        for record in records
    ]

    with httpx.Client(
        base_url=OLLAMA_URL,
        timeout=180.0,
    ) as client:

        model_digest = get_model_digest(
            client,
            EMBEDDING_MODEL,
        )

        vectors = embed_texts(
            client,
            texts,
            prefix="search_document",
        )

        if (
            get_model_digest(
                client,
                EMBEDDING_MODEL,
            )
            != model_digest
        ):
            raise RuntimeError(
                "Embedding model changed during indexing."
            )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = output.with_suffix(
        ".tmp.npz"
    )

    with temporary.open("wb") as handle:

        np.savez_compressed(
            handle,
            vectors=vectors,
            records=json.dumps(
                records,
                ensure_ascii=False,
            ),
            model=EMBEDDING_MODEL,
            model_digest=model_digest,
            source_sha256=source_hash,
        )

    temporary.replace(output)

    return vectors.shape


def main():
    """Build the research knowledge vector index."""

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "data/rag/knowledge.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/rag/knowledge_index.npz"
        ),
    )

    args = parser.parse_args()

    count, dimensions = build_index(
        args.input,
        args.output,
    )

    print(f"Model: {EMBEDDING_MODEL}")

    print(f"Indexed chunks: {count}")

    print(f"Vector dimensions: {dimensions}")

    print(f"Saved index: {args.output}")


if __name__ == "__main__":
    main()