"""Deterministic benchmark request resolution."""

import re

from cardionexus.agent_grounding import (
    BENCHMARK_COLUMNS,
    MODEL_LABELS,
)

METRICS = {
    label.casefold(): key
    for key, label in BENCHMARK_COLUMNS
}

MODELS = {
    label.casefold(): key
    for key, label in MODEL_LABELS.items()
}

METRIC_NAMES = "|".join(
    re.escape(name) for name in METRICS
)

MODEL_NAMES = "|".join(
    re.escape(name) for name in MODELS
)


def normalize_question(question: str) -> str:
    """Normalize comparison language."""

    return " ".join(
        question.casefold()
        .strip()
        .rstrip("?.!")
        .split()
    )


def resolve_benchmark_comparison(
    question: str,
) -> dict | None:
    """Resolve explicit comparisons without using an LLM."""

    comparison = re.fullmatch(
        rf"compare ({MODEL_NAMES}) "
        r"(?:stage\s*|s)([1-4]) "
        r"(?:and|with|versus|vs\.?) "
        rf"({MODEL_NAMES}) "
        r"(?:stage\s*|s)([1-4])"
        rf"(?: (?:by|using) ({METRIC_NAMES}))?",
        normalize_question(question),
    )

    if comparison is None:
        return None

    (
        first_model,
        first_stage,
        second_model,
        second_stage,
        metric_name,
    ) = comparison.groups()

    configurations = [
        {
            "model": MODELS[first_model],
            "stage": f"S{first_stage}",
        },
        {
            "model": MODELS[second_model],
            "stage": f"S{second_stage}",
        },
    ]

    if configurations[0] == configurations[1]:
        return None

    return {
        "metric": METRICS.get(metric_name, "macro_f1"),
        "configurations": configurations,
    }


def resolve_benchmark_followup(
    question: str,
    history: list[dict[str, str]],
) -> dict | None:
    """Resolve explicit metric rankings from a prior comparison."""

    if len(history) < 2:
        return None

    if history[-2]["role"] != "user":
        return None

    if history[-1]["role"] != "assistant":
        return None

    followup = re.fullmatch(
        r"which (?:one|model|configuration) "
        r"(?:has|achieves) (?:the )?"
        rf"(?:higher|highest) ({METRIC_NAMES})",
        normalize_question(question),
    )

    if followup is None:
        return None

    comparison = resolve_benchmark_comparison(
        history[-2]["content"]
    )

    if comparison is None:
        return None

    return {
        "metric": METRICS[followup.group(1)],
        "configurations": comparison["configurations"],
    }
