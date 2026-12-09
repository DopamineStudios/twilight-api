#!/usr/bin/env sh
set -e

echo "Downloading model assets..."
uv run --no-sync python3 scripts/download_models.py

echo "Starting Twilight API Gateway (managing llama-server on-demand with dynamic VRAM loading & idle unloading)..."
exec uv run --no-sync python3 scripts/gateway.py
