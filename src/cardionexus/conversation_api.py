"""REST API for persistent research conversations."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from cardionexus.conversation_repository import (
    ConversationNotFoundError,
    create_conversation,
    delete_conversation,
    get_conversation_messages,
)
from cardionexus.database import database_enabled

router = APIRouter(prefix="/conversations")

MAX_TOKEN_LENGTH = 128

ConversationToken = Annotated[
    str | None,
    Header(alias="X-Conversation-Token"),
]


class ConversationCredentials(BaseModel):
    """Credentials returned when a conversation is created."""

    conversation_id: UUID
    access_token: str


class StoredMessage(BaseModel):
    """A persistent conversation message."""

    position: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class ConversationHistory(BaseModel):
    """Recent conversation history."""

    conversation_id: UUID
    messages: list[StoredMessage]
    next_position: int


def require_database() -> None:
    """Ensure persistence has been configured."""

    if not database_enabled():
        raise HTTPException(
            status_code=503,
            detail="Conversation persistence is unavailable.",
        )


def require_access_token(token: str | None) -> str:
    """Require a conversation access token."""

    if not token or len(token) > MAX_TOKEN_LENGTH:
        raise HTTPException(
            status_code=401,
            detail="Conversation access token required.",
        )

    return token


@router.post(
    "",
    response_model=ConversationCredentials,
    status_code=201,
)
async def create_session(
    response: Response,
) -> ConversationCredentials:
    """Create a persistent research conversation."""

    require_database()

    try:
        conversation_id, token = (
            await create_conversation()
        )

    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503,
            detail="Conversation storage is unavailable.",
        ) from error

    response.headers["Cache-Control"] = "no-store"

    return ConversationCredentials(
        conversation_id=conversation_id,
        access_token=token,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationHistory,
)
async def retrieve_session(
    conversation_id: UUID,
    response: Response,
    token: ConversationToken = None,
) -> ConversationHistory:
    """Retrieve an authenticated conversation."""

    require_database()

    access_token = require_access_token(token)

    try:
        messages = await get_conversation_messages(
            conversation_id,
            access_token,
        )

    except ConversationNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Conversation unavailable.",
        ) from error

    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503,
            detail="Conversation storage is unavailable.",
        ) from error

    response.headers["Cache-Control"] = "no-store"

    return ConversationHistory(
        conversation_id=conversation_id,
        messages=[
            StoredMessage(
                position=message.position,
                role=message.role,
                content=message.content,
                created_at=message.created_at,
            )
            for message in messages
        ],
        next_position=(
            messages[-1].position + 1
            if messages
            else 0
        ),
    )


@router.delete(
    "/{conversation_id}",
    status_code=204,
)
async def remove_session(
    conversation_id: UUID,
    token: ConversationToken = None,
) -> Response:
    """Delete an authenticated conversation."""

    require_database()

    access_token = require_access_token(token)

    try:
        await delete_conversation(
            conversation_id,
            access_token,
        )

    except ConversationNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Conversation unavailable.",
        ) from error

    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503,
            detail="Conversation storage is unavailable.",
        ) from error

    return Response(
        status_code=204,
        headers={"Cache-Control": "no-store"},
    )