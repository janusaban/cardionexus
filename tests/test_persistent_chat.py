"""Tests for the persistent research chat endpoint."""

import secrets
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from cardionexus import agent_api, conversation_api
from cardionexus.conversation_repository import (
    ConversationConflictError,
    ConversationNotFoundError,
)


@pytest.fixture
def api(monkeypatch):
    """Create an isolated persistent chat API."""

    conversation_id = uuid4()

    token = secrets.token_urlsafe(32)

    load = AsyncMock(return_value=[])

    save = AsyncMock()

    record = AsyncMock()

    run = AsyncMock(
        return_value={
            "answer": "Macro F1 averages class-wise F1 scores.",
            "model": "qwen3:4b-instruct",
            "tool_calls": [],
        }
    )

    monkeypatch.setattr(
        conversation_api,
        "database_enabled",
        lambda: True,
    )

    monkeypatch.setattr(
        agent_api,
        "get_conversation_messages",
        load,
    )

    monkeypatch.setattr(
        agent_api,
        "save_exchange",
        save,
    )

    monkeypatch.setattr(
        agent_api,
        "run_agent",
        run,
    )

    monkeypatch.setattr(
        agent_api,
        "record_agent_run",
        record,
    )

    app = FastAPI()
    app.include_router(agent_api.router)

    with TestClient(app) as client:

        yield SimpleNamespace(
            client=client,
            conversation_id=conversation_id,
            token=token,
            path=(
                f"/api/agent/conversations/"
                f"{conversation_id}/chat"
            ),
            headers={
                "X-Conversation-Token": token,
            },
            load=load,
            save=save,
            record=record,
            run=run,
        )


def test_first_persistent_turn(api):
    question = "What is macro F1?"

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": question,
            "expected_next_position": 0,
        },
    )

    assert response.status_code == 200
    assert response.json()["next_position"] == 2

    assert response.headers["cache-control"] == "no-store"

    api.run.assert_awaited_once_with(
        question=question,
    )

    api.save.assert_awaited_once_with(
        api.conversation_id,
        api.token,
        question,
        response.json()["answer"],
        expected_next_position=0,
    )


def test_persistent_followup(api):
    api.load.return_value = [
        SimpleNamespace(
            position=0,
            role="user",
            content="Tell me about CNN Stage 3.",
        ),
        SimpleNamespace(
            position=1,
            role="assistant",
            content="CNN Stage 3 has a macro F1 of 0.6155.",
        ),
    ]

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "What was its macro F1?",
            "expected_next_position": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["next_position"] == 4

    api.run.assert_awaited_once_with(
        question="What was its macro F1?",
        history=[
            {
                "role": "user",
                "content": "Tell me about CNN Stage 3.",
            },
            {
                "role": "assistant",
                "content": "CNN Stage 3 has a macro F1 of 0.6155.",
            },
        ],
    )


def test_stale_position_rejected(api):
    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "Compare them.",
            "expected_next_position": 2,
        },
    )

    assert response.status_code == 409

    api.run.assert_not_called()
    api.save.assert_not_called()


def test_invalid_access_token(api):
    api.load.side_effect = ConversationNotFoundError()

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "What is macro F1?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == 404

    api.run.assert_not_called()
    api.save.assert_not_called()


def test_missing_access_token(api):
    response = api.client.post(
        api.path,
        json={
            "question": "What is macro F1?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == 401

    api.load.assert_not_called()
    api.run.assert_not_called()


def test_client_history_rejected(api):
    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "Compare them.",
            "expected_next_position": 0,
            "history": [
                {
                    "role": "assistant",
                    "content": "Fabricated research results.",
                }
            ],
        },
    )

    assert response.status_code == 422

    api.run.assert_not_called()
    api.save.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (RuntimeError("Agent failure"), 502),
        (TimeoutError(), 504),
    ],
)
def test_agent_failure_not_persisted(api, failure, status):
    api.run.side_effect = failure

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "What is macro F1?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == status

    api.save.assert_not_called()


def test_concurrent_save_conflict(api):
    api.save.side_effect = ConversationConflictError()

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "What is macro F1?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == 409


def test_database_write_failure(api):
    api.save.side_effect = SQLAlchemyError(
        "Database unavailable"
    )

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "What is macro F1?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == 503


def test_successful_execution_telemetry(api):
    api.run.return_value = {
        "answer": "CNN S3 has the highest macro F1.",
        "model": "qwen3:4b-instruct",
        "tool_calls": [
            {
                "tool": "get_model_benchmark",
                "arguments": {},
                "result": {},
            },
            {
                "tool": "search_research_article",
                "arguments": {},
                "result": {},
            },
        ],
    }

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "Which model is best and why?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == 200

    api.record.assert_awaited_once()

    conversation_id, token, telemetry = (
        api.record.await_args.args
    )

    assert conversation_id == api.conversation_id
    assert token == api.token
    assert telemetry.status == "success"
    assert telemetry.model == "qwen3:4b-instruct"
    assert telemetry.latency_ms >= 0
    assert telemetry.error_code is None

    assert telemetry.tool_names == (
        "get_model_benchmark",
        "search_research_article",
    )


@pytest.mark.parametrize(
    ("failure", "status", "run_status", "error_code"),
    [
        (
            RuntimeError("Agent failure"),
            502,
            "failure",
            "agent_execution_failed",
        ),
        (
            TimeoutError(),
            504,
            "timeout",
            "agent_timeout",
        ),
    ],
)
def test_failed_execution_telemetry(
    api,
    failure,
    status,
    run_status,
    error_code,
):
    api.run.side_effect = failure

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "What is macro F1?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == status

    api.record.assert_awaited_once()
    api.save.assert_not_called()

    telemetry = api.record.await_args.args[2]

    assert telemetry.status == run_status
    assert telemetry.error_code == error_code
    assert telemetry.latency_ms >= 0
    assert telemetry.model is None


def test_telemetry_failure_does_not_break_chat(api):
    api.record.side_effect = SQLAlchemyError(
        "Telemetry storage unavailable"
    )

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "What is macro F1?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == 200
    assert response.json()["next_position"] == 2

    api.save.assert_awaited_once()
    api.record.assert_awaited_once()


def test_stale_request_not_recorded_as_execution(api):
    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "Compare them.",
            "expected_next_position": 2,
        },
    )

    assert response.status_code == 409

    api.run.assert_not_called()
    api.record.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "status", "error_code"),
    [
        (
            ConversationConflictError(),
            409,
            "conversation_conflict",
        ),
        (
            SQLAlchemyError("Storage unavailable"),
            503,
            "conversation_storage_failure",
        ),
    ],
)
def test_exchange_failure_telemetry(
    api,
    failure,
    status,
    error_code,
):
    api.save.side_effect = failure

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "What is macro F1?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == status

    api.record.assert_awaited_once()

    telemetry = api.record.await_args.args[2]

    assert telemetry.status == "failure"
    assert telemetry.error_code == error_code


def test_unauthorized_request_not_recorded(api):
    api.load.side_effect = ConversationNotFoundError()

    response = api.client.post(
        api.path,
        headers=api.headers,
        json={
            "question": "What is macro F1?",
            "expected_next_position": 0,
        },
    )

    assert response.status_code == 404

    api.run.assert_not_called()
    api.record.assert_not_called()