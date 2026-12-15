"""Shared pytest fixtures.

The tests exercise the real ingestion + SQLite pipeline rather than mocks, because
the things most likely to break (column aliases, derived timestamps, the read-only
guard) only fail against a real database.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.ingest import build_database, load_dataframe  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _database() -> None:
    """Build the SQLite database once for the whole session."""
    build_database(force=True)


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def tickets():
    return load_dataframe()


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from src.api import app

    with TestClient(app) as test_client:
        yield test_client
