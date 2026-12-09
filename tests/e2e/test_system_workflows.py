import os
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
import pytest

from scripts.download_models import main as download_models_main
from scripts.gateway import ensure_backend_running, idle_unload_worker
import scripts.gateway

def test_download_models_workflow():
    with patch("scripts.download_models.hf_hub_download") as mock_download, \
         patch("os.makedirs") as mock_makedirs:
        download_models_main()
        assert mock_download.call_count == 2
        mock_makedirs.assert_called_once()

@pytest.mark.asyncio
async def test_ensure_backend_already_running():
    with patch("scripts.gateway.client.get", new_callable=AsyncMock) as mock_get:
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response

        # Should return immediately without spawning process
        await ensure_backend_running()
        mock_get.assert_called_once()

@pytest.mark.asyncio
async def test_ensure_backend_spawns_and_starts():
    # First get raises exception (backend offline), then returns 200 (healthy)
    mock_get = AsyncMock(side_effect=[Exception("offline"), AsyncMock(status_code=200)])
    
    mock_process = MagicMock()
    mock_process.poll.return_value = None

    with patch("scripts.gateway.client.get", mock_get), \
         patch("subprocess.Popen", return_value=mock_process) as mock_popen, \
         patch("scripts.gateway.get_free_vram_mb", return_value=8192), \
         patch("asyncio.sleep", new_callable=AsyncMock):

        scripts.gateway.llama_process = None
        await ensure_backend_running()
        
        mock_popen.assert_called_once()
        assert scripts.gateway.llama_process == mock_process

@pytest.mark.asyncio
async def test_idle_unload_worker_unloads_after_timeout():
    mock_process = MagicMock()
    mock_process.poll.return_value = None

    scripts.gateway.llama_process = mock_process
    # Set last request time far in the past to trigger idle unload
    scripts.gateway.last_request_time = 0.0
    scripts.gateway.IDLE_TIMEOUT_SECONDS = 1

    # Run one iteration of idle unload logic by mocking asyncio.sleep to raise asyncio.CancelledError after 1 iteration
    with patch("asyncio.sleep", side_effect=[None, asyncio.CancelledError]) as mock_sleep:
        try:
            await idle_unload_worker()
        except asyncio.CancelledError:
            pass

        mock_process.terminate.assert_called_once()
        assert scripts.gateway.llama_process is None
