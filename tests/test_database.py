"""Tests for CardioNexus database configuration."""

import secrets

import pytest

from cardionexus.conversation_repository import (
    hash_access_token,
)
from cardionexus.database import (
    database_enabled,
    get_database_url,
)


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("", False),
        (" ", False),
        ("postgres", True),
    ],
)
def test_database_enabled(monkeypatch, host, expected):
    monkeypatch.setenv(
        "CARDIONEXUS_DATABASE_HOST",
        host,
    )

    assert database_enabled() is expected


def test_database_without_host(monkeypatch):
    monkeypatch.delenv(
        "CARDIONEXUS_DATABASE_HOST",
        raising=False,
    )

    with pytest.raises(
        RuntimeError,
        match="not configured",
    ):
        get_database_url()


def test_database_without_password(monkeypatch):
    monkeypatch.setenv(
        "CARDIONEXUS_DATABASE_HOST",
        "postgres",
    )

    monkeypatch.delenv(
        "CARDIONEXUS_DATABASE_PASSWORD",
        raising=False,
    )

    with pytest.raises(
        RuntimeError,
        match="password",
    ):
        get_database_url()


def test_database_url(monkeypatch):
    password = secrets.token_urlsafe(32)

    settings = {
        "CARDIONEXUS_DATABASE_HOST": "postgres",
        "CARDIONEXUS_DATABASE_PORT": "5432",
        "CARDIONEXUS_DATABASE_NAME": "cardionexus",
        "CARDIONEXUS_DATABASE_USER": "cardionexus",
        "CARDIONEXUS_DATABASE_PASSWORD": password,
    }

    for key, value in settings.items():
        monkeypatch.setenv(key, value)

    url = get_database_url()

    assert url.drivername == "postgresql+psycopg"
    assert url.host == "postgres"
    assert url.port == 5432
    assert url.database == "cardionexus"
    assert url.username == "cardionexus"
    assert url.password == password

    assert password not in str(url)


def test_access_token_hash():
    first_token = secrets.token_urlsafe(32)
    second_token = secrets.token_urlsafe(32)

    digest = hash_access_token(first_token)

    assert len(digest) == 64
    assert digest != first_token
    assert digest == hash_access_token(first_token)
    assert digest != hash_access_token(second_token)