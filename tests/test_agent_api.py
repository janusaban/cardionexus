"""Tests for the CardioNexus research agent API."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from cardionexus import agent_api
from cardionexus.api import app


@pytest.fixture
def client():

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture
def mock_agent(monkeypatch):

    mock = AsyncMock(
        return_value={
            "answer": (
                "The held-out dataset contains "
                "49,686 heartbeats."
            ),
            "model": "qwen3:4b-instruct",
            "tool_calls": [
                {
                    "tool": "get_dataset_summary",
                    "arguments": {},
                    "result": {
                        "heartbeats": 49686,
                        "records": 22,
                    },
                }
            ],
        }
    )

    monkeypatch.setattr(
        agent_api,
        "run_agent",
        mock,
    )

    return mock


def test_agent_chat(client, mock_agent):

    response = client.post(
        "/api/agent/chat",
        json={
            "question": "How many heartbeats?",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model"] == "qwen3:4b-instruct"

    assert "49,686" in data["answer"]

    assert len(data["tool_calls"]) == 1

    assert (
        data["tool_calls"][0]["tool"]
        == "get_dataset_summary"
    )

    mock_agent.assert_awaited_once_with(
        question="How many heartbeats?"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 1001},
    ],
)
def test_invalid_question(
    client,
    mock_agent,
    payload,
):

    response = client.post(
        "/api/agent/chat",
        json=payload,
    )

    assert response.status_code == 422

    mock_agent.assert_not_awaited()


def test_agent_failure(client, mock_agent):

    mock_agent.side_effect = RuntimeError(
        "Agent execution failed."
    )

    response = client.post(
        "/api/agent/chat",
        json={"question": "Get research results."},
    )

    assert response.status_code == 502


def test_agent_timeout(client, mock_agent):

    mock_agent.side_effect = TimeoutError()

    response = client.post(
        "/api/agent/chat",
        json={"question": "Get research results."},
    )

    assert response.status_code == 504


def test_agent_busy(
    client,
    mock_agent,
    monkeypatch,
):

    monkeypatch.setattr(
        agent_api,
        "AGENT_LOCK",
        SimpleNamespace(
            locked=lambda: True,
        ),
    )

    response = client.post(
        "/api/agent/chat",
        json={"question": "Get research results."},
    )

    assert response.status_code == 429

    mock_agent.assert_not_awaited()


def test_empty_agent_answer(client, mock_agent):

    mock_agent.return_value = {
        "answer": "",
        "model": "qwen3:4b-instruct",
        "tool_calls": [],
    }

    response = client.post(
        "/api/agent/chat",
        json={"question": "Get research results."},
    )

    assert response.status_code == 502


def test_agent_cors_preflight(client):

    response = client.options(
        "/api/agent/chat",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200

    assert (
        response.headers["access-control-allow-origin"]
        == "http://localhost:5173"
    )

    assert "POST" in response.headers[
        "access-control-allow-methods"
    ]


def test_disallowed_cors_origin(client):

    response = client.options(
        "/api/agent/chat",
        headers={
            "Origin": "https://unknown.example",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 400

    assert (
        "access-control-allow-origin"
        not in response.headers
    )