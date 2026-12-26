"""Deterministic resolution of benchmark follow-up questions."""

import re

from cardionexus.agent_grounding import (
    BENCHMARK_COLUMNS,
    MODEL_LABELS,
)


def normalize_question(question: str) -> str:
    """Normalize comparison language."""

    return " ".join(
        question.casefold()
        .strip()
        .rstrip("?.!")
        .split()
    )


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

    metrics = {
        label.casefold(): key
        for key, label in BENCHMARK_COLUMNS
    }

    models = {
        label.casefold(): key
        for key, label in MODEL_LABELS.items()
    }

    metric_names = "|".join(
        re.escape(name) for name in metrics
    )

    model_names = "|".join(
        re.escape(name) for name in models
    )

    followup = re.fullmatch(
        r"which (?:one|model|configuration) "
        r"(?:has|achieves) (?:the )?"
        rf"(?:higher|highest) ({metric_names})",
        normalize_question(question),
    )

    if followup is None:
        return None

    previous = normalize_question(
        history[-2]["content"]
    )

    comparison = re.fullmatch(
        rf"compare ({model_names}) "
        r"(?:stage\s*|s)([1-4]) "
        r"(?:and|with|versus|vs\.?) "
        rf"({model_names}) "
        r"(?:stage\s*|s)([1-4])"
        rf"(?: (?:by|using) (?:{metric_names}))?",
        previous,
    )

    if comparison is None:
        return None

    first_model, first_stage, second_model, second_stage = (
        comparison.groups()
    )

    configurations = [
        {
            "model": models[first_model],
            "stage": f"S{first_stage}",
        },
        {
            "model": models[second_model],
            "stage": f"S{second_stage}",
        },
    ]

    if configurations[0] == configurations[1]:
        return None

    return {
        "metric": metrics[followup.group(1)],
        "configurations": configurations,
    }