import os
import sys
import pytest
from fastapi.testclient import TestClient
import httpx

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Set test environment variables
os.environ["API_KEY"] = "test-api-key"
os.environ["LIMITLESS_API_KEY"] = "test-limitless-key"
os.environ["BACKEND_PORT"] = "6767"

from scripts.gateway import app, request_history

@pytest.fixture(autouse=True)
def clear_rate_limits():
    request_history.clear()
    yield
    request_history.clear()

@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c

@pytest.fixture
async def async_client():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as ac:
        yield ac
