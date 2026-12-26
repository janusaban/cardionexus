"""Regression tests for research grounding and ambiguity handling."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cardionexus import agent
from cardionexus.agent_grounding import (
    finalize_research_answer,
    format_benchmark_table,
    is_unresolved_reference,
)


@pytest.fixture
def benchmark_data():
    """Simulated held-out benchmark evidence."""

    return {
        "evaluation": "Held-out benchmark DS2",
        "ranking_metric": "macro_f1",
        "configurations_evaluated": 2,
        "best_score": 0.6155104449969058,
        "best_configurations": [
            {
                "model": "cnn",
                "stage": "S3",
            },
        ],
        "results": [
            {
                "model": "cnn",
                "stage": "S3",
                "macro_f1": 0.6155104449969058,
                "accuracy": 0.916334581169746,
            },
            {
                "model": "xgboost",
                "stage": "S3",
                "macro_f1": 0.5693730188472748,
                "accuracy": 0.9391981644728897,
            },
        ],
    }


@pytest.mark.parametrize(
    "question",
    [
        "Compare them.",
        "Which one is better?",
        "Explain it.",
        "Which one has higher accuracy?",
        "Show me their performance.",
    ],
)
def test_unresolved_references(question):

    assert is_unresolved_reference(question)


@pytest.mark.parametrize(
    "question",
    [
        "Compare CNN and XGBoost Stage 3.",
        "Which model performs best overall?",
        "What is machine learning?",
        "What is macro F1?",
    ],
)
def test_clear_questions(question):

    assert not is_unresolved_reference(question)


def test_contextless_comparison_requires_clarification():

    client = SimpleNamespace(
        chat=AsyncMock(),
    )

    intent = asyncio.run(
        agent.classify_intent(
            client,
            "Compare them.",
            agent.DEFAULT_MODEL,
        )
    )

    assert intent == "clarification"

    client.chat.assert_not_awaited()


def test_comparison_with_conversation_history():

    client = SimpleNamespace(
        chat=AsyncMock(
            return_value=SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"intent":"research",'
                        '"needs_clarification":false}'
                    )
                )
            )
        )
    )

    history = [
        {
            "role": "user",
            "content": "CNN and XGBoost Stage 3.",
        },
        {
            "role": "assistant",
            "content": "I can compare those configurations.",
        },
    ]

    intent = asyncio.run(
        agent.classify_intent(
            client,
            "Compare them.",
            agent.DEFAULT_MODEL,
            history=history,
        )
    )

    assert intent == "research"

    client.chat.assert_awaited_once()


def test_missing_metrics_are_not_invented(benchmark_data):

    table = format_benchmark_table(
        benchmark_data["results"]
    )

    assert "N/A" in table
    assert "0.6155" in table
    assert "0.9392" in table


def test_benchmark_hallucination_is_replaced(
    benchmark_data,
):

    generated_answer = (
        "XGBoost Stage 3 has an accuracy of 0.8920."
    )

    executed_tools = [
        {
            "tool": "get_model_benchmark",
            "arguments": {
                "metric": "macro_f1",
            },
            "result": benchmark_data,
        },
    ]

    answer = finalize_research_answer(
        generated_answer,
        executed_tools,
    )

    assert "0.8920" not in answer

    assert "CNN S3" in answer

    assert "| CNN | S3 | 0.6155 | 0.9163 |" in answer

    assert "| XGBoost | S3 | 0.5694 | 0.9392 |" in answer


def test_non_benchmark_response_remains_unchanged():

    answer = "The ECG contains 255 waveform samples."

    executed_tools = [
        {
            "tool": "get_feature_stages",
            "arguments": {},
            "result": {},
        },
    ]

    result = finalize_research_answer(
        answer,
        executed_tools,
    )

    assert result == answer


def test_complete_benchmark_evidence(benchmark_data):

    evidence = agent.prepare_tool_evidence(
        "get_model_benchmark",
        benchmark_data,
    )

    table = evidence["comparison_table"]

    assert "0.9163" in table

    assert "0.9392" in table

    assert "0.6155" in table

    assert "0.5694" in table