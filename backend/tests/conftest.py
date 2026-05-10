from __future__ import annotations

import os

import httpx
import pytest

BACKEND = os.environ.get("RAG_BACKEND", "http://localhost:8000")


@pytest.fixture(scope="session")
def backend_url() -> str:
    return BACKEND


@pytest.fixture
async def client():
    async with httpx.AsyncClient(base_url=BACKEND, timeout=120) as c:
        yield c
