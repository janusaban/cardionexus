"""CardioNexus Model Context Protocol server."""

from typing import Any, Literal

import httpx
from mcp.server.fastmcp import FastMCP

API_BASE_URL = "http://127.0.0.1:8000"

mcp = FastMCP("CardioNexus")


ModelName = Literal[
    "logistic",
    "random_forest",
    "xgboost",
    "cnn",
]

StageName = Literal[
    "S1",
    "S2",
    "S3",
    "S4",
]


def get_json(
    path: str,
    params: dict | None = None,
) -> Any:
    """Retrieve data from the CardioNexus backend."""

    try:

        with httpx.Client(timeout=30.0) as client:

            response = client.get(
                f"{API_BASE_URL}{path}",
                params=params,
            )

            response.raise_for_status()

            return response.json()

    except httpx.HTTPError as error:

        raise RuntimeError(
            f"CardioNexus API request failed: {error}"
        ) from error


@mcp.tool()
def get_dataset_summary() -> dict[str, Any]:
    """Retrieve the held-out ECG evaluation dataset summary."""

    return get_json("/api/dataset")


@mcp.tool()
def get_model_performance(
    model: ModelName,
    stage: StageName,
) -> dict[str, Any]:
    """Retrieve held-out evaluation metrics for a trained model."""

    return get_json(
        f"/api/research/metrics/{model}/{stage}"
    )


@mcp.tool()
def get_recording_information(
    record_id: str,
) -> dict[str, Any]:
    """Retrieve ECG recording duration, channel and sample count."""

    if (
        len(record_id) != 3
        or not record_id.isascii()
        or not record_id.isdigit()
    ):
        raise ValueError("Invalid MIT-BIH record ID.")

    return get_json(
        f"/api/records/{record_id}/metadata"
    )


@mcp.tool()
def get_heartbeat_prediction(
    row_index: int,
    model: ModelName = "cnn",
    stage: StageName = "S3",
) -> dict[str, Any]:
    """Classify a retained heartbeat from the evaluation dataset."""

    return get_json(
        f"/api/beats/{row_index}/predict",
        params={
            "model": model,
            "stage": stage,
        },
    )


@mcp.tool()
def explain_heartbeat_prediction(
    row_index: int,
    model: ModelName = "cnn",
    stage: StageName = "S3",
) -> dict[str, Any]:
    """Explain model predictions using local input perturbations.

    These explanations describe model sensitivity and are
    intended for research, not clinical diagnosis.
    """

    return get_json(
        f"/api/beats/{row_index}/explain",
        params={
            "model": model,
            "stage": stage,
        },
    )


@mcp.tool()
def get_statistical_contrasts() -> dict[str, Any]:
    """Retrieve paired statistical comparisons between models."""

    return {
        "results": get_json(
            "/api/research/paired-contrasts"
        )
    }


@mcp.tool()
def get_research_artifacts() -> dict[str, Any]:
    """Retrieve available research figures and downloadable results."""

    return {
        "artifacts": get_json("/api/exports")
    }


def main():
    """Start the MCP server using standard input/output."""

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()