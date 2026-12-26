"""Asynchronous PostgreSQL connectivity for CardioNexus."""

import os
from functools import lru_cache

from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class for CardioNexus database models."""


def database_enabled() -> bool:
    """Check whether PostgreSQL persistence is configured."""

    return bool(
        os.getenv("CARDIONEXUS_DATABASE_HOST", "").strip()
    )


def get_database_url() -> URL:
    """Build a database URL without exposing credentials."""

    if not database_enabled():
        raise RuntimeError(
            "PostgreSQL persistence is not configured."
        )

    password = os.getenv(
        "CARDIONEXUS_DATABASE_PASSWORD",
        "",
    )

    if not password:
        raise RuntimeError(
            "Database password is not configured."
        )

    return URL.create(
        drivername="postgresql+psycopg",
        username=os.getenv(
            "CARDIONEXUS_DATABASE_USER",
            "cardionexus",
        ),
        password=password,
        host=os.environ["CARDIONEXUS_DATABASE_HOST"],
        port=int(
            os.getenv(
                "CARDIONEXUS_DATABASE_PORT",
                "5432",
            )
        ),
        database=os.getenv(
            "CARDIONEXUS_DATABASE_NAME",
            "cardionexus",
        ),
    )


@lru_cache(maxsize=1)
def get_engine() -> AsyncEngine:
    """Create the asynchronous database engine."""

    return create_async_engine(
        get_database_url(),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )


@lru_cache(maxsize=1)
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Create a reusable asynchronous session factory."""

    return async_sessionmaker(
        bind=get_engine(),
        expire_on_commit=False,
    )


async def check_database() -> bool:
    """Verify that the database accepts queries."""

    async with get_engine().connect() as connection:

        result = await connection.scalar(
            text("SELECT 1")
        )

    return result == 1