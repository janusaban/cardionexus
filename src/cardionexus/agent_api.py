"""REST API endpoints for the CardioNexus research agent."""

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from cardionexus.agent import run_agent

router = APIRouter(
    prefix="/api/agent",
    tags=["AI Research Copilot"],
)

logger = logging.getLogger(__name__)

AGENT_LOCK = asyncio.Lock()

REQUEST_TIMEOUT = 240


class ChatRequest(BaseModel):
    """Request schema for a research question."""

    question: str = Field(
        min_length=1,
        max_length=1000,
    )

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