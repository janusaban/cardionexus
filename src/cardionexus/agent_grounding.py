"""Context resolution and deterministic research output grounding."""

import re

BENCHMARK_COLUMNS = (
    ("macro_f1", "Macro F1"),
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Balanced Accuracy"),
    ("weighted_f1", "Weighted F1"),
    ("macro_precision", "Macro Precision"),
    ("macro_recall", "Macro Recall"),
    ("mcc", "MCC"),
)

MODEL_LABELS = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "cnn": "CNN",
}


def is_unresolved_reference(
    question: str,
) -> bool:
    """Detect common context-dependent requests without a subject."""

    words = set(
        re.findall(
            r"[a-z0-9]+",
            question.casefold(),
        )
    )

    references = {
        "it",
        "its",
        "them",
        "they",
        "this",
        "that",
        "these",
        "those",
        "one",
        "ones",
        "their",
    }

    allowed_words = references | {
        "compare",
        "explain",
        "describe",
        "show",
        "tell",
        "me",
        "please",
        "which",
        "what",
        "why",
        "how",
        "about",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "the",
        "a",
        "of",
        "on",
        "in",
        "with",
        "and",
        "other",
        "better",
        "best",
        "more",
        "higher",
        "highest",
        "lower",
        "lowest",
        "accurate",
        "accuracy",
        "precision",
        "recall",
        "macro",
        "weighted",
        "balanced",
        "f1",
        "score",
        "performance",
        "prediction",
        "result",
        "results",
        "model",
        "models",
        "table",
        "has",
        "have",
    }

    return bool(
        words & references
    ) and words <= allowed_words


def format_benchmark_table(
    results: list[dict],
) -> str:
    """Generate a Markdown table from verified research metrics."""

    headers = [
        "Model",
        "Stage",
        *[
            label
            for _, label in BENCHMARK_COLUMNS
        ],
    ]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(
            ["---"] * len(headers)
        ) + " |",
    ]

    for result in results:

        model = result["model"]

        row = [
            MODEL_LABELS.get(model, model),
            result["stage"],
        ]

        for metric, _ in BENCHMARK_COLUMNS:

            value = result.get(metric)

            row.append(
                f"{value:.4f}"
                if value is not None
                else "N/A"
            )

        lines.append(
            "| " + " | ".join(row) + " |"
        )

    return "\n".join(lines)


def format_benchmark_answer(
    data: dict,
) -> str:
    """Construct an evidence-grounded benchmark response."""

    metric = data["ranking_metric"]

    metric_label = dict(
        BENCHMARK_COLUMNS
    ).get(metric, metric)

    winners = [
        (
            f"{MODEL_LABELS.get(item['model'], item['model'])} "
            f"{item['stage']}"
        )
        for item in data["best_configurations"]
    ]

    winner_names = ", ".join(winners)

    best_score = data["best_score"]

    count = data["configurations_evaluated"]

    table = format_benchmark_table(
        data["results"]
    )

    return "\n\n".join([
        f"### {data['evaluation']}",
        (
            f"Across **{count} configurations**, "
            f"the highest **{metric_label}** "
            f"is **{best_score:.4f}**, "
            f"achieved by **{winner_names}**."
        ),
        table,
        (
            f"Configurations are ranked by {metric_label}. "
            "These are held-out research results, "
            "not evidence of clinical validation."
        ),
    ])


def finalize_research_answer(
    generated_answer: str,
    executed_tools: list[dict],
) -> str:
    """Use deterministic output for benchmark-only responses."""

    if executed_tools and all(
        call["tool"] == "get_model_benchmark"
        for call in executed_tools
    ):
        return "\n\n".join(
            format_benchmark_answer(
                call["result"]
            )
            for call in executed_tools
        )

    return generated_answer