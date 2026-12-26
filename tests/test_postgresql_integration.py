"""Opt-in integration tests against PostgreSQL."""

import asyncio
import os
import unittest
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select

from cardionexus.conversation_repository import (
    ConversationConflictError,
    ConversationNotFoundError,
    create_conversation,
    delete_conversation,
    get_conversation_messages,
    hash_access_token,
    save_exchange,
)
from cardionexus.database import (
    get_engine,
    get_session_factory,
)
from cardionexus.db_models import (
    AgentRun,
    Conversation,
    Message,
    ToolCall,
)
from cardionexus.telemetry_repository import (
    RunTelemetry,
    record_agent_run,
)


@unittest.skipUnless(
    os.getenv("CARDIONEXUS_RUN_DATABASE_TESTS") == "1",
    "PostgreSQL integration tests require explicit opt-in.",
)
class TestPostgreSQLRepository(
    unittest.IsolatedAsyncioTestCase
):
    """Verify the complete conversation lifecycle."""

    async def test_conversation_lifecycle(self):
        try:
            conversation_id, token = (
                await create_conversation()
            )

            try:
                async with get_session_factory()() as session:
                    conversation = await session.get(
                        Conversation,
                        conversation_id,
                    )

                    assert conversation is not None

                    assert (
                        conversation.access_token_hash
                        == hash_access_token(token)
                    )

                    assert (
                        conversation.access_token_hash != token
                    )

                await save_exchange(
                    conversation_id,
                    token,
                    "What is macro F1?",
                    "The mean of class-wise F1 scores.",
                    expected_next_position=0,
                )

                messages = await get_conversation_messages(
                    conversation_id,
                    token,
                )

                assert len(messages) == 2

                assert [
                    message.role for message in messages
                ] == ["user", "assistant"]

                try:
                    await get_conversation_messages(
                        conversation_id,
                        "invalid-token",
                    )
                except ConversationNotFoundError:
                    pass
                else:
                    raise AssertionError(
                        "Unauthorized access allowed."
                    )

                # Two concurrent requests attempt to append
                # to the same conversation position.

                results = await asyncio.gather(
                    save_exchange(
                        conversation_id,
                        token,
                        "Question A",
                        "Answer A",
                        expected_next_position=2,
                    ),
                    save_exchange(
                        conversation_id,
                        token,
                        "Question B",
                        "Answer B",
                        expected_next_position=2,
                    ),
                    return_exceptions=True,
                )

                assert sum(
                    result is None for result in results
                ) == 1

                assert sum(
                    isinstance(
                        result,
                        ConversationConflictError,
                    )
                    for result in results
                ) == 1

                messages = await get_conversation_messages(
                    conversation_id,
                    token,
                )

                assert [
                    message.position for message in messages
                ] == [0, 1, 2, 3]

            finally:
                await delete_conversation(
                    conversation_id,
                    token,
                )

            async with get_session_factory()() as session:
                count = await session.scalar(
                    select(func.count())
                    .select_from(Message)
                    .where(
                        Message.conversation_id
                        == conversation_id
                    )
                )

                assert count == 0

                assert await session.get(
                    Conversation,
                    conversation_id,
                ) is None

        finally:
            await get_engine().dispose()

    async def test_agent_run_lifecycle(self):
        """Verify execution telemetry and cascade deletion."""

        try:
            conversation_id, token = await create_conversation()

            run_ids = []

            try:
                started_at = datetime.now(UTC)

                await save_exchange(
                    conversation_id,
                    token,
                    "Which model performs best overall?",
                    "CNN S3 has the highest macro F1.",
                    expected_next_position=0,
                )

                records = [
                    RunTelemetry(
                        requested_position=0,
                        status="success",
                        model="qwen3:4b-instruct",
                        latency_ms=1200,
                        started_at=started_at,
                        completed_at=started_at + timedelta(
                            milliseconds=1200
                        ),
                        tool_names=(
                            "search_research_article",
                            "get_model_benchmark",
                        ),
                    ),
                    RunTelemetry(
                        requested_position=2,
                        status="timeout",
                        model=None,
                        latency_ms=240000,
                        started_at=started_at,
                        completed_at=started_at + timedelta(
                            milliseconds=240000
                        ),
                        error_code="agent_timeout",
                    ),
                    RunTelemetry(
                        requested_position=2,
                        status="failure",
                        model=None,
                        latency_ms=500,
                        started_at=started_at,
                        completed_at=started_at + timedelta(
                            milliseconds=500
                        ),
                        error_code="agent_execution_failed",
                    ),
                ]

                for telemetry in records:
                    run_ids.append(
                        await record_agent_run(
                            conversation_id,
                            token,
                            telemetry,
                        )
                    )

                with self.assertRaises(
                    ConversationNotFoundError
                ):
                    await record_agent_run(
                        conversation_id,
                        "invalid-token",
                        records[0],
                    )

                async with get_session_factory()() as session:
                    count = await session.scalar(
                        select(func.count())
                        .select_from(AgentRun)
                        .where(
                            AgentRun.conversation_id
                            == conversation_id
                        )
                    )

                    assert count == 3

                    for run_id, expected in zip(
                        run_ids,
                        records,
                        strict=True,
                    ):
                        run = await session.get(
                            AgentRun,
                            run_id,
                        )

                        assert run is not None
                        assert run.conversation_id == conversation_id

                        for field in (
                            "requested_position",
                            "status",
                            "model",
                            "latency_ms",
                            "error_code",
                            "started_at",
                            "completed_at",
                        ):
                            assert getattr(run, field) == getattr(
                                expected, field
                            )

                        result = await session.scalars(
                            select(ToolCall)
                            .where(ToolCall.agent_run_id == run_id)
                            .order_by(ToolCall.position)
                        )

                        calls = result.all()

                        assert [
                            call.tool_name for call in calls
                        ] == list(expected.tool_names)

                        assert [
                            call.position for call in calls
                        ] == list(range(len(expected.tool_names)))

            finally:
                await delete_conversation(
                    conversation_id,
                    token,
                )

            async with get_session_factory()() as session:
                for run_id in run_ids:
                    assert await session.get(
                        AgentRun,
                        run_id,
                    ) is None

                remaining = await session.scalar(
                    select(func.count())
                    .select_from(ToolCall)
                    .where(
                        ToolCall.agent_run_id.in_(run_ids)
                    )
                )

                assert remaining == 0

        finally:
            await get_engine().dispose()
