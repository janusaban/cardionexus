"""Agent execution telemetry repository."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

from cardionexus.conversation_repository import (
    get_authenticated_conversation,
)
from cardionexus.database import get_session_factory
from cardionexus.db_models import AgentRun, ToolCall

RunStatus = Literal["success", "timeout", "failure"]


@dataclass(frozen=True, slots=True)
class RunTelemetry:
    """Measured metadata from a completed agent execution."""

    requested_position: int
    status: RunStatus
    model: str | None
    latency_ms: int
    started_at: datetime
    completed_at: datetime

    error_code: str | None = None

    tool_names: tuple[str, ...] = ()


async def record_agent_run(
    conversation_id: UUID,
    access_token: str,
    telemetry: RunTelemetry,
) -> UUID:
    """Persist an authenticated agent run and observed tool calls."""

    async with get_session_factory().begin() as session:

        await get_authenticated_conversation(
            session,
            conversation_id,
            access_token,
            lock=True,
        )

        run = AgentRun(
            conversation_id=conversation_id,
            requested_position=telemetry.requested_position,
            status=telemetry.status,
            model=telemetry.model,
            latency_ms=telemetry.latency_ms,
            error_code=telemetry.error_code,
            started_at=telemetry.started_at,
            completed_at=telemetry.completed_at,
        )

        session.add(run)

        await session.flush()

        run_id = run.id

        session.add_all(
            [
                ToolCall(
                    agent_run_id=run_id,
                    position=position,
                    tool_name=name,
                )
                for position, name in enumerate(
                    telemetry.tool_names
                )
            ]
        )

    return run_id