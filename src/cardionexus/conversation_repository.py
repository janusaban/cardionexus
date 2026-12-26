"""Persistent conversation operations for CardioNexus."""

import hashlib
import secrets
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from cardionexus.database import get_session_factory
from cardionexus.db_models import Conversation, Message

DEFAULT_MESSAGE_LIMIT = 100
MAX_MESSAGE_LIMIT = 500


class ConversationNotFoundError(Exception):
    """Conversation unavailable or access denied."""


class ConversationConflictError(Exception):
    """Conversation changed during request processing."""


def hash_access_token(token: str) -> str:
    """Hash a high-entropy conversation access token."""

    return hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()


async def get_authenticated_conversation(
    session: AsyncSession,
    conversation_id: UUID,
    access_token: str,
    *,
    lock: bool = False,
) -> Conversation:
    """Retrieve and authenticate a conversation."""

    statement = select(Conversation).where(
        Conversation.id == conversation_id
    )

    if lock:
        statement = statement.with_for_update()

    conversation = await session.scalar(statement)

    if conversation is None or not secrets.compare_digest(
        conversation.access_token_hash,
        hash_access_token(access_token),
    ):
        raise ConversationNotFoundError(
            "Conversation unavailable."
        )

    return conversation


async def create_conversation() -> tuple[UUID, str]:
    """Create a conversation and return its access token."""

    token = secrets.token_urlsafe(32)

    async with get_session_factory().begin() as session:

        conversation = Conversation(
            access_token_hash=hash_access_token(token),
        )

        session.add(conversation)

        await session.flush()

        conversation_id = conversation.id

    return conversation_id, token


async def get_conversation_messages(
    conversation_id: UUID,
    access_token: str,
    *,
    limit: int = DEFAULT_MESSAGE_LIMIT,
) -> list[Message]:
    """Retrieve recent messages in chronological order."""

    if not 1 <= limit <= MAX_MESSAGE_LIMIT:
        raise ValueError("Invalid message limit.")

    async with get_session_factory().begin() as session:

        await get_authenticated_conversation(
            session,
            conversation_id,
            access_token,
        )

        statement = (
            select(Message)
            .where(
                Message.conversation_id == conversation_id
            )
            .order_by(Message.position.desc())
            .limit(limit)
        )

        result = await session.scalars(statement)

        return list(reversed(result.all()))


async def save_exchange(
    conversation_id: UUID,
    access_token: str,
    question: str,
    answer: str,
    *,
    expected_next_position: int,
) -> None:
    """Atomically save a completed user-assistant exchange."""

    if not question.strip() or not answer.strip():
        raise ValueError("Messages cannot be empty.")

    async with get_session_factory().begin() as session:

        conversation = await get_authenticated_conversation(
            session,
            conversation_id,
            access_token,
            lock=True,
        )

        last_position = await session.scalar(
            select(func.max(Message.position)).where(
                Message.conversation_id == conversation_id
            )
        )

        next_position = (
            0 if last_position is None else last_position + 1
        )

        if next_position != expected_next_position:
            raise ConversationConflictError(
                "Conversation changed. Please retry."
            )

        session.add_all(
            [
                Message(
                    conversation_id=conversation_id,
                    position=next_position,
                    role="user",
                    content=question.strip(),
                ),
                Message(
                    conversation_id=conversation_id,
                    position=next_position + 1,
                    role="assistant",
                    content=answer,
                ),
            ]
        )

        conversation.updated_at = datetime.now(UTC)


async def delete_conversation(
    conversation_id: UUID,
    access_token: str,
) -> None:
    """Delete a conversation and its associated messages."""

    async with get_session_factory().begin() as session:

        conversation = await get_authenticated_conversation(
            session,
            conversation_id,
            access_token,
            lock=True,
        )

        await session.delete(conversation)