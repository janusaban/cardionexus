"""REST API endpoints for the CardioNexus research agent."""

import asyncio
import logging
from dataclasses import replace
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Response
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)
from sqlalchemy.exc import SQLAlchemyError

from cardionexus.agent import (
    MAX_HISTORY_MESSAGE_CHARS,
    MAX_HISTORY_MESSAGES,
    run_agent,
)
from cardionexus.conversation_api import (
    ConversationToken,
    require_access_token,
    require_database,
)
from cardionexus.conversation_api import router as conversation_router
from cardionexus.conversation_repository import (
    ConversationConflictError,
    ConversationNotFoundError,
    get_conversation_messages,
    save_exchange,
)
from cardionexus.telemetry_repository import (
    RunTelemetry,
    record_agent_run,
)

router = APIRouter(
    prefix="/api/agent",
    tags=["AI Research Copilot"],
)

logger = logging.getLogger(__name__)

AGENT_LOCK = asyncio.Lock()

REQUEST_TIMEOUT = 240


class HistoryMessage(BaseModel):
    """A previous user or assistant message."""

    role: Literal["user", "assistant"]

    content: str = Field(
        min_length=1,
        max_length=MAX_HISTORY_MESSAGE_CHARS,
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("History message cannot be empty.")
        return value


class ChatRequest(BaseModel):
    """Request schema for a research question."""

    question: str = Field(
        min_length=1,
        max_length=1000,
    )

    history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_MESSAGES,
    )

    @field_validator("history")
    @classmethod
    def validate_history(
        cls,
        value: list[HistoryMessage],
    ) -> list[HistoryMessage]:
        if len(value) % 2 or any(
            item.role != ("user" if index % 2 == 0 else "assistant")
            for index, item in enumerate(value)
        ):
            raise ValueError(
                "History must contain completed user-assistant exchanges."
            )
        return value

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        value = value.strip()

        if not value:

            raise ValueError(
                "Question cannot be empty."
            )

        return value


class ToolEvidence(BaseModel):
    """Evidence retrieved through an MCP tool."""

    tool: str

    arguments: dict[str, Any]

    result: Any


class ChatResponse(BaseModel):
    """Research agent response schema."""

    answer: str

    model: str

    tool_calls: list[ToolEvidence]


class PersistentChatRequest(BaseModel):
    """Question for a persistent research conversation."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=1000,
    )

    expected_next_position: int = Field(
        ge=0,
        strict=True,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value


class PersistentChatResponse(ChatResponse):
    """Response from a persistent research conversation."""

    next_position: int


def ensure_agent_available() -> None:
    """Reject requests while the local agent is busy."""

    if AGENT_LOCK.locked():
        raise HTTPException(
            status_code=429,
            detail=(
                "The research agent is currently busy. "
                "Please try again shortly."
            ),
        )


async def execute_chat(
    question: str,
    history: list[dict[str, str]],
) -> ChatResponse:
    """Execute the shared research agent."""

    try:
        async with asyncio.timeout(REQUEST_TIMEOUT):

            if history:
                result = await run_agent(
                    question=question,
                    history=history,
                )
            else:
                result = await run_agent(
                    question=question,
                )

        if not result["answer"].strip():
            raise RuntimeError(
                "The agent returned an empty answer."
            )

        return ChatResponse(**result)

    except TimeoutError as error:
        raise HTTPException(
            status_code=504,
            detail=(
                "The research agent exceeded "
                "the response time limit."
            ),
        ) from error

    except Exception as error:
        logger.exception(
            "Research agent execution failed."
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "The research agent could not "
                "complete the request."
            ),
        ) from error


async def record_telemetry_safely(
    conversation_id: UUID,
    access_token: str,
    telemetry: RunTelemetry,
) -> None:
    """Record monitoring data without interrupting chat."""

    try:
        async with asyncio.timeout(3):

            await record_agent_run(
                conversation_id,
                access_token,
                telemetry,
            )

    except Exception as error:  # noqa: BLE001
        logger.warning(
            "Agent telemetry could not be recorded (%s).",
            type(error).__name__,
        )


async def execute_persistent_exchange(
    conversation_id: UUID,
    access_token: str,
    question: str,
    history: list[dict[str, str]],
    *,
    expected_next_position: int,
) -> ChatResponse:
    """Execute, persist and monitor a research exchange."""

    started_at = datetime.now(UTC)

    started = perf_counter()

    try:

        result = await execute_chat(
            question,
            history,
        )

    except HTTPException as error:

        latency = round(
            (perf_counter() - started) * 1000
        )

        timed_out = error.status_code == 504

        await record_telemetry_safely(
            conversation_id,
            access_token,
            RunTelemetry(
                requested_position=expected_next_position,
                status="timeout" if timed_out else "failure",
                model=None,
                latency_ms=latency,
                started_at=started_at,
                completed_at=datetime.now(UTC),
                error_code=(
                    "agent_timeout"
                    if timed_out
                    else "agent_execution_failed"
                ),
            ),
        )

        raise

    telemetry = RunTelemetry(
        requested_position=expected_next_position,
        status="success",
        model=result.model,
        latency_ms=round(
            (perf_counter() - started) * 1000
        ),
        started_at=started_at,
        completed_at=datetime.now(UTC),
        tool_names=tuple(
            call.tool for call in result.tool_calls
        ),
    )

    try:

        await save_exchange(
            conversation_id,
            access_token,
            question,
            result.answer,
            expected_next_position=expected_next_position,
        )

    except ConversationConflictError:

        await record_telemetry_safely(
            conversation_id,
            access_token,
            replace(
                telemetry,
                status="failure",
                error_code="conversation_conflict",
            ),
        )

        raise

    except SQLAlchemyError:

        await record_telemetry_safely(
            conversation_id,
            access_token,
            replace(
                telemetry,
                status="failure",
                error_code="conversation_storage_failure",
            ),
        )

        raise

    await record_telemetry_safely(
        conversation_id,
        access_token,
        telemetry,
    )

    return result


@router.post(
    "/chat",
    response_model=ChatResponse,
)
async def chat(request: ChatRequest):
    """Answer a question using client-provided history."""

    ensure_agent_available()

    async with AGENT_LOCK:

        return await execute_chat(
            request.question,
            [
                message.model_dump()
                for message in request.history
            ],
        )


@router.post(
    "/conversations/{conversation_id}/chat",
    response_model=PersistentChatResponse,
)
async def persistent_chat(
    conversation_id: UUID,
    request: PersistentChatRequest,
    response: Response,
    token: ConversationToken = None,
) -> PersistentChatResponse:
    """Answer a question using database-managed history."""

    require_database()

    access_token = require_access_token(token)

    ensure_agent_available()

    async with AGENT_LOCK:

        try:
            messages = await get_conversation_messages(
                conversation_id,
                access_token,
                limit=MAX_HISTORY_MESSAGES,
            )

            next_position = (
                messages[-1].position + 1
                if messages
                else 0
            )

            if next_position != request.expected_next_position:
                raise ConversationConflictError(
                    "Conversation changed."
                )

            history = [
                {
                    "role": message.role,
                    "content": (
                        message.content.strip()
                        [:MAX_HISTORY_MESSAGE_CHARS]
                    ),
                }
                for message in messages
            ]

            result = await execute_persistent_exchange(
                conversation_id,
                access_token,
                request.question,
                history,
                expected_next_position=next_position,
            )

        except ConversationNotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail="Conversation unavailable.",
            ) from error

        except ConversationConflictError as error:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Conversation changed. "
                    "Refresh the conversation and retry."
                ),
            ) from error

        except SQLAlchemyError as error:
            raise HTTPException(
                status_code=503,
                detail="Conversation storage is unavailable.",
            ) from error

    response.headers["Cache-Control"] = "no-store"

    return PersistentChatResponse(
        **result.model_dump(),
        next_position=next_position + 2,
    )


router.include_router(conversation_router)
