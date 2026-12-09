import os
from unittest.mock import patch
import pytest
from scripts.gateway import get_free_vram_mb, calculate_dynamic_ngl

def test_get_free_vram_mb_success():
    with patch("shutil.which", return_value="/usr/bin/nvidia-smi"), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value.stdout = "4096\n"
        mock_run.return_value.returncode = 0
        vram = get_free_vram_mb()
        assert vram == 4096

def test_get_free_vram_mb_missing_binary():
    with patch("shutil.which", return_value=None):
        vram = get_free_vram_mb()
        assert vram == 99999

def test_get_free_vram_mb_exception():
    with patch("shutil.which", return_value="/usr/bin/nvidia-smi"), \
         patch("subprocess.run", side_effect=Exception("GPU error")):
        vram = get_free_vram_mb()
        assert vram == 99999

def test_calculate_dynamic_ngl_high_vram():
    with patch("scripts.gateway.get_free_vram_mb", return_value=8192):
        os.environ["NGL"] = "99"
        ngl = calculate_dynamic_ngl()
        assert ngl == 99

def test_calculate_dynamic_ngl_low_vram():
    with patch("scripts.gateway.get_free_vram_mb", return_value=1024):
        # 1024 // 256 = 4
        ngl = calculate_dynamic_ngl()
        assert ngl == 4

def test_calculate_dynamic_ngl_zero_vram():
    with patch("scripts.gateway.get_free_vram_mb", return_value=0):
        ngl = calculate_dynamic_ngl()
        assert ngl == 0
