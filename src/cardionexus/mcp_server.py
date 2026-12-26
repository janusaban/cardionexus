"""CardioNexus Model Context Protocol server."""

import os
from typing import Any, Literal, get_args

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict

from cardionexus import rag_embeddings, rag_retrieval
from cardionexus.agent_knowledge import select_verified_faq_passages

API_BASE_URL = os.getenv(
    "CARDIONEXUS_API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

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

MetricName = Literal[
    "macro_f1",
    "accuracy",
    "balanced_accuracy",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
    "mcc",
]


class BenchmarkConfiguration(BaseModel):
    """A specific trained model and feature stage."""

    model_config = ConfigDict(extra="forbid")

    model: ModelName
    stage: StageName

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



@mcp.tool()
def get_feature_stages() -> dict[str, Any]:
    """Explain the four ECG feature stages S1, S2, S3 and S4.

    Retrieve waveform dimensions, auxiliary feature counts,
    and the purpose of each feature stage.
    """

    descriptions = {
        "S1": "ECG waveform only.",
        "S2": "Waveform plus 6 RR features.",
        "S3": "Waveform plus 13 contextual features.",
        "S4": "Waveform plus 21 engineered features.",
    }

    configurations = get_json("/api/models")

    stages = {}

    for item in configurations:

        stage = item["stage"]

        stages[stage] = {
            "stage": stage,
            "description": descriptions[stage],
            "waveform_samples": item["waveform_samples"],
            "auxiliary_features": item["auxiliary_features"],
        }

    return {
        "stages": [
            stages[stage]
            for stage in descriptions
            if stage in stages
        ]
    }


@mcp.tool()
def get_model_benchmark(
    metric: MetricName = "macro_f1",
    configurations: list[BenchmarkConfiguration] | None = None,
) -> dict[str, Any]:
    """Compare and rank held-out CardioNexus model configurations.

    Use this tool for overall model rankings and aggregate
    numerical comparisons between specific model configurations.

    When comparing specific configurations, supply each model
    and stage explicitly in the configurations list.

    For example, to compare CNN Stage 3 and XGBoost Stage 3:

    configurations=[
        {"model": "cnn", "stage": "S3"},
        {"model": "xgboost", "stage": "S3"}
    ]

    Omit configurations or supply an empty list only when
    the user requests an overall ranking across all 16
    trained model-stage combinations.

    For targeted comparisons, always supply the specific
    model-stage configurations.

    The default ranking metric is macro F1.
    """

    metrics = get_args(MetricName)

    if metric not in metrics:
        raise ValueError(
            f"Unsupported benchmark metric: {metric}"
        )

    if not configurations:

        selected_configurations = [
            (model, stage)
            for model in get_args(ModelName)
            for stage in get_args(StageName)
        ]

    else:

        if not 1 <= len(configurations) <= 16:
            raise ValueError(
                "Select between 1 and 16 configurations."
            )

        validated = [
            BenchmarkConfiguration.model_validate(item)
            for item in configurations
        ]

        selected_configurations = [
            (item.model, item.stage)
            for item in validated
        ]

        if len(set(selected_configurations)) != len(
            selected_configurations
        ):
            raise ValueError(
                "Duplicate model configurations are not allowed."
            )

    results = []

    for model, stage in selected_configurations:

        performance = get_json(
            f"/api/research/metrics/{model}/{stage}"
        )

        results.append({
            "model": model,
            "stage": stage,
            **{
                name: float(performance[name])
                for name in metrics
            },
        })

    ranked_results = sorted(
        results,
        key=lambda item: item[metric],
        reverse=True,
    )

    best_score = ranked_results[0][metric]

    best_configurations = [
        {
            "model": item["model"],
            "stage": item["stage"],
        }
        for item in ranked_results
        if item[metric] == best_score
    ]

    return {
        "evaluation": "Held-out benchmark DS2",
        "ranking_metric": metric,
        "configurations_evaluated": len(ranked_results),
        "best_score": best_score,
        "best_configurations": best_configurations,
        "results": ranked_results,
    }


@mcp.tool()
def search_research_article(
    query: str,
    top_k: int = 3,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Retrieve article passages about research methodology.

    Use this tool for questions about the research background,
    dataset design, ECG preprocessing, feature engineering,
    experimental design, model methodology, evaluation
    methodology, and research limitations.

    This tool retrieves article knowledge only.

    Do not use this tool to retrieve current model performance,
    numerical benchmark results, or model rankings.

    Use the existing benchmark and model performance tools
    for current experimental results.

    Results include the article version, section, page numbers,
    and supporting evidence.
    """

    if not 1 <= top_k <= 3:
        raise ValueError(
            "top_k must be between 1 and 3."
        )

    passages = rag_retrieval.search_research_article(
        query=query,
        top_k=top_k,
        categories=categories or None,
    )

    return {
        "source": "research_article",
        "collection": "knowledge",
        "result_count": len(passages),
        "passages": [
            {
                "id": passage["id"],
                "document": passage["document"],
                "version": passage["version"],
                "category": passage["category"],
                "section": passage["section"],
                "page_start": passage["page_start"],
                "page_end": passage["page_end"],
                "similarity": passage["similarity"],
                "text": passage["text"],
            }
            for passage in passages
        ],
    }


@mcp.tool()
def get_verified_article_faq(
    topic: Literal["macro_f1_rationale"],
) -> dict[str, Any]:
    """Retrieve reviewed evidence for a verified methodology topic."""

    records, _ = rag_embeddings.load_knowledge(
        rag_retrieval.RAG_DIR / "knowledge.jsonl"
    )

    passages = select_verified_faq_passages(
        topic,
        records,
    )

    return {
        "source": "research_article",
        "collection": "knowledge",
        "topic": topic,
        "retrieval_method": "verified_source_lookup",
        "result_count": len(passages),
        "passages": passages,
    }


HeartbeatClass = Literal[
    "N",
    "S",
    "V",
    "F",
]


@mcp.tool()
def get_class_performance(
    model: ModelName,
    stage: StageName,
    heartbeat_class: HeartbeatClass,
) -> dict[str, Any]:
    """Retrieve held-out performance for a specific heartbeat class.

    Returns class-specific precision, recall, F1 score,
    and support for a selected model and feature stage.

    Classes:
    N: Normal-type, non-ectopic beats.
    S: Supraventricular ectopic beats.
    V: Ventricular ectopic beats.
    F: Fusion beats.

    These results are intended for research, not clinical diagnosis.
    """

    class_descriptions = {
        "N": "Normal-type, non-ectopic beats",
        "S": "Supraventricular ectopic beats",
        "V": "Ventricular ectopic beats",
        "F": "Fusion beats",
    }

    if heartbeat_class not in class_descriptions:
        raise ValueError(
            f"Invalid heartbeat class: {heartbeat_class}"
        )

    metrics = get_model_performance(
        model=model,
        stage=stage,
    )

    report = metrics.get(
        "classification_report",
        {},
    )

    class_metrics = report.get(heartbeat_class)

    required_metrics = {
        "precision",
        "recall",
        "f1-score",
        "support",
    }

    if class_metrics is None:
        raise RuntimeError(
            f"Metrics unavailable for class {heartbeat_class}."
        )

    if not isinstance(class_metrics, dict):
        raise TypeError(
            f"Invalid metrics format for class {heartbeat_class}."
        )

    if not required_metrics.issubset(class_metrics):
        raise RuntimeError(
            f"Incomplete metrics for class {heartbeat_class}."
        )

    return {
        "evaluation": "Held-out benchmark DS2",
        "model": model,
        "stage": stage,
        "heartbeat_class": heartbeat_class,
        "class_description": class_descriptions[
            heartbeat_class
        ],
        "precision": class_metrics["precision"],
        "recall": class_metrics["recall"],
        "f1_score": class_metrics["f1-score"],
        "support": class_metrics["support"],
    }


ClassRankingMetric = Literal[
    "precision",
    "recall",
    "f1_score",
]


@mcp.tool()
def get_class_benchmark(
    heartbeat_class: HeartbeatClass,
    metric: ClassRankingMetric = "f1_score",
) -> dict[str, Any]:
    """Rank all 16 configurations for a specific heartbeat class.

    Supported ranking metrics are precision, recall, and
    class-specific F1 score.

    Use this tool for explicit overall class-specific rankings
    across all models and feature stages.

    Results are held-out DS2 research metrics.
    """

    if heartbeat_class not in {"N", "S", "V", "F"}:
        raise ValueError(
            f"Invalid heartbeat class: {heartbeat_class}"
        )

    if metric not in {
        "precision",
        "recall",
        "f1_score",
    }:
        raise ValueError(
            f"Invalid class ranking metric: {metric}"
        )

    models = (
        "logistic",
        "random_forest",
        "xgboost",
        "cnn",
    )

    stages = (
        "S1",
        "S2",
        "S3",
        "S4",
    )

    results = []

    for model in models:

        for stage in stages:

            data = get_class_performance(
                model=model,
                stage=stage,
                heartbeat_class=heartbeat_class,
            )

            for name in (
                "precision",
                "recall",
                "f1_score",
            ):

                value = data[name]

                if not isinstance(value, (int, float)):
                    raise TypeError(
                        f"Invalid value for {name}: {value}"
                    )

                if isinstance(value, bool) or not 0 <= value <= 1:
                    raise ValueError(
                        f"Invalid metric value for {name}: {value}"
                    )

            results.append(data)

    support_values = {
        item["support"]
        for item in results
    }

    if len(support_values) != 1:
        raise RuntimeError(
            "Inconsistent class support across configurations."
        )

    ranked = sorted(
        results,
        key=lambda item: item[metric],
        reverse=True,
    )

    best_score = ranked[0][metric]

    best_configurations = [
        {
            "model": item["model"],
            "stage": item["stage"],
        }
        for item in ranked
        if item[metric] == best_score
    ]

    return {
        "evaluation": "Held-out benchmark DS2",
        "heartbeat_class": heartbeat_class,
        "class_description": ranked[0]["class_description"],
        "ranking_metric": metric,
        "configurations_evaluated": len(ranked),
        "best_score": best_score,
        "best_configurations": best_configurations,
        "results": ranked,
    }

def main():
    """Start the MCP server using standard input/output."""

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()