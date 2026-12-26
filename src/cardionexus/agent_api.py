"""REST API endpoints for the CardioNexus research agent."""

import asyncio
import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from cardionexus.agent import (
    MAX_HISTORY_MESSAGE_CHARS,
    MAX_HISTORY_MESSAGES,
    run_agent,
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


@router.post(
    "/chat",
    response_model=ChatResponse,
)
async def chat(request: ChatRequest):
    """Answer a research question using MCP and Ollama."""

    if AGENT_LOCK.locked():

        raise HTTPException(
            status_code=429,
            detail=(
                "The research agent is currently busy. "
                "Please try again shortly."
            ),
        )

    async with AGENT_LOCK:

        try:

            async with asyncio.timeout(
                REQUEST_TIMEOUT
            ):

                if request.history:
                    result = await run_agent(
                        question=request.question,
                        history=[
                            message.model_dump()
                            for message in request.history
                        ],
                    )
                else:
                    result = await run_agent(
                        question=request.question,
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
