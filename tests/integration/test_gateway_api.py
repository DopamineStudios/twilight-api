import os
from unittest.mock import patch, AsyncMock, MagicMock
import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException
import httpx

from scripts.gateway import app, RATE_LIMIT_RPM

def test_rate_limiting_exceeded(client):
    import scripts.gateway
    original_rpm = scripts.gateway.RATE_LIMIT_RPM
    scripts.gateway.RATE_LIMIT_RPM = 2
    try:
        with patch("scripts.gateway.ensure_backend_running", new_callable=AsyncMock), \
             patch("scripts.gateway.client.build_request"), \
             patch("scripts.gateway.client.send", new_callable=AsyncMock) as mock_send:
            
            mock_response = AsyncMock()
            mock_response.status_code = 200
            async def mock_aiter():
                yield b"ok"
            mock_response.aiter_bytes = mock_aiter
            mock_response.headers = {}
            mock_send.return_value = mock_response

            headers = {"Authorisation": "Bearer standard-key"}
            # Request 1
            r1 = client.get("/v1/models", headers=headers)
            assert r1.status_code == 200

            # Request 2
            r2 = client.get("/v1/models", headers=headers)
            assert r2.status_code == 200

            # Request 3 (should be rate limited)
            r3 = client.get("/v1/models", headers=headers)
            assert r3.status_code == 429
            data = r3.json()
            assert "rate limit exceeded" in data["error"]["message"]
            assert data["error"]["code"] == 429
            assert data["error"]["type"] == "rate_limit_error"
    finally:
        scripts.gateway.RATE_LIMIT_RPM = original_rpm

def test_unexpected_endpoint_404(client):
    with patch("scripts.gateway.ensure_backend_running", new_callable=AsyncMock), \
         patch("scripts.gateway.client.send", new_callable=AsyncMock) as mock_send:
        mock_response = AsyncMock()
        mock_response.status_code = 404
        mock_send.return_value = mock_response

        r = client.get("/v1/nonexistent-endpoint")
        assert r.status_code == 404
        data = r.json()
        assert data["error"]["code"] == 404
        assert data["error"]["type"] == "not_found_error"
        assert "not found" in data["error"]["message"].lower()

def test_backend_unreachable_502(client):
    with patch("scripts.gateway.ensure_backend_running", new_callable=AsyncMock), \
         patch("scripts.gateway.client.send", side_effect=httpx.RequestError("Connection refused")):
        
        r = client.get("/v1/models")
        assert r.status_code == 502
        data = r.json()
        assert data["error"]["code"] == 502
        assert data["error"]["type"] == "bad_gateway_error"
        assert "unreachable" in data["error"]["message"].lower()

def test_backend_timeout_504(client):
    with patch("scripts.gateway.ensure_backend_running", side_effect=HTTPException(status_code=504, detail="Inference backend startup timed out.")):
        r = client.get("/v1/models")
        assert r.status_code == 504
        data = r.json()
        assert data["error"]["code"] == 504
        assert data["error"]["type"] == "gateway_timeout_error"
        assert "timed out" in data["error"]["message"].lower()

def test_internal_server_error_500(client):
    with patch("scripts.gateway.ensure_backend_running", side_effect=Exception("Unexpected crash")):
        r = client.get("/v1/models")
        assert r.status_code == 500
        data = r.json()
        assert data["error"]["code"] == 500
        assert data["error"]["type"] == "internal_server_error"
        assert "internal server error" in data["error"]["message"].lower()

def test_chat_completions_get_method_not_allowed(client):
    r = client.get("/v1/chat/completions")
    assert r.status_code == 405
    data = r.json()
    assert data["error"]["code"] == 405
    assert data["error"]["type"] == "method_not_allowed_error"
    assert "method not allowed" in data["error"]["message"].lower()

def test_root_get_method_not_allowed(client):
    r = client.get("/")
    assert r.status_code == 405
    data = r.json()
    assert data["error"]["code"] == 405
    assert data["error"]["type"] == "method_not_allowed_error"
    assert "method not allowed" in data["error"]["message"].lower()

def test_limitless_key_bypasses_rate_limit(client):
    import scripts.gateway
    original_rpm = scripts.gateway.RATE_LIMIT_RPM
    scripts.gateway.RATE_LIMIT_RPM = 1
    try:
        with patch("scripts.gateway.ensure_backend_running", new_callable=AsyncMock), \
             patch("scripts.gateway.client.build_request"), \
             patch("scripts.gateway.client.send", new_callable=AsyncMock) as mock_send:
            
            mock_response = AsyncMock()
            mock_response.status_code = 200
            async def mock_aiter():
                yield b"ok"
            mock_response.aiter_bytes = mock_aiter
            mock_response.headers = {}
            mock_send.return_value = mock_response

            headers = {"Authorisation": f"Bearer {os.getenv('LIMITLESS_API_KEY', 'test-limitless-key')}"}
            # Multiple requests should all succeed
            for _ in range(5):
                r = client.get("/v1/models", headers=headers)
                assert r.status_code == 200
    finally:
        scripts.gateway.RATE_LIMIT_RPM = original_rpm

def test_vram_guard_payload_stripping(client):
    with patch("scripts.gateway.ensure_backend_running", new_callable=AsyncMock), \
         patch("scripts.gateway.get_free_vram_mb", return_value=800), \
         patch("scripts.gateway.client.build_request") as mock_build, \
         patch("scripts.gateway.client.send", new_callable=AsyncMock) as mock_send:

        mock_response = AsyncMock()
        mock_response.status_code = 200
        async def mock_aiter():
            yield b"response"
        mock_response.aiter_bytes = mock_aiter
        mock_response.headers = {}
        mock_send.return_value = mock_response

        payload = {
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
                    ],
                    "images": ["some-image"]
                }
            ],
            "images": ["top-level-image"],
            "reasoning": "high",
            "thinking": "detailed"
        }

        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200

        # Verify build_request was called with stripped payload
        _, kwargs = mock_build.call_args
        content = kwargs.get("content")
        import json
        sent_data = json.loads(content.decode("utf-8"))
        
        assert "images" not in sent_data
        assert "reasoning" in sent_data
        assert sent_data["reasoning"] == "none"
        assert sent_data["thinking"] == "none"
        
        msg_content = sent_data["messages"][0]["content"]
        assert len(msg_content) == 1
        assert msg_content[0]["type"] == "text"
        assert "images" not in sent_data["messages"][0]


def test_delegation_when_vram_low_and_delegate_set(client):
    import scripts.gateway
    original_delegate_url = scripts.gateway.DELEGATE_BASE_URL
    original_delegate_key = scripts.gateway.DELEGATE_API_KEY
    original_delegate_client = scripts.gateway.delegate_client

    scripts.gateway.DELEGATE_BASE_URL = "http://delegate-server:8080"
    scripts.gateway.DELEGATE_API_KEY = "test-delegate-key"
    mock_del_client = MagicMock()
    mock_del_client.send = AsyncMock()
    scripts.gateway.delegate_client = mock_del_client

    try:
        with patch("scripts.gateway.ensure_backend_running", new_callable=AsyncMock) as mock_ensure, \
             patch("scripts.gateway.get_free_vram_mb", return_value=800), \
             patch.object(mock_del_client, "send", new_callable=AsyncMock) as mock_send:

            mock_response = AsyncMock()
            mock_response.status_code = 200
            async def mock_aiter():
                yield b"delegated-response"
            mock_response.aiter_bytes = mock_aiter
            mock_response.headers = {}
            mock_send.return_value = mock_response

            payload = {
                "model": "test-model",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Hello"},
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
                        ],
                        "images": ["some-image"]
                    }
                ],
                "images": ["top-level-image"],
                "reasoning": "high"
            }

            response = client.post("/v1/chat/completions", json=payload)
            assert response.status_code == 200

            # Verify local backend was NOT ensured / run
            mock_ensure.assert_not_called()

            # Verify delegate_client was used and payload was NOT stripped
            mock_del_client.build_request.assert_called_once()
            _, kwargs = mock_del_client.build_request.call_args
            sent_content = kwargs.get("content")
            import json
            sent_data = json.loads(sent_content.decode("utf-8"))

            assert "images" in sent_data
            assert sent_data["images"] == ["top-level-image"]
            assert sent_data["reasoning"] == "none"
            assert sent_data["thinking"] == "none"
            assert "images" in sent_data["messages"][0]

            # Verify delegate API key header was injected
            headers = kwargs.get("headers", {})
            assert headers.get("authorization") == "Bearer test-delegate-key"
    finally:
        scripts.gateway.DELEGATE_BASE_URL = original_delegate_url
        scripts.gateway.DELEGATE_API_KEY = original_delegate_key
        scripts.gateway.delegate_client = original_delegate_client


def test_no_delegation_when_vram_high_even_if_delegate_set(client):
    import scripts.gateway
    original_delegate_url = scripts.gateway.DELEGATE_BASE_URL
    scripts.gateway.DELEGATE_BASE_URL = "http://delegate-server:8080"

    try:
        with patch("scripts.gateway.ensure_backend_running", new_callable=AsyncMock) as mock_ensure, \
             patch("scripts.gateway.get_free_vram_mb", return_value=4096), \
             patch("scripts.gateway.client.build_request") as mock_build, \
             patch("scripts.gateway.client.send", new_callable=AsyncMock) as mock_send:

            mock_response = AsyncMock()
            mock_response.status_code = 200
            async def mock_aiter():
                yield b"local-response"
            mock_response.aiter_bytes = mock_aiter
            mock_response.headers = {}
            mock_send.return_value = mock_response

            payload = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
            response = client.post("/v1/chat/completions", json=payload)
            assert response.status_code == 200

            # Verify local backend WAS ensured
            mock_ensure.assert_awaited_once()
    finally:
        scripts.gateway.DELEGATE_BASE_URL = original_delegate_url
