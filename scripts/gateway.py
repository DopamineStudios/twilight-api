#!/usr/bin/env python3
import os
import time
import asyncio
import subprocess
import shutil
import json
from collections import defaultdict
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, Response
from fastapi.exceptions import RequestValidationError
import httpx
from starlette.responses import StreamingResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    asyncio.create_task(idle_unload_worker())
    yield
    global llama_process
    if llama_process is not None and llama_process.poll() is None:
        llama_process.terminate()
    await client.aclose()
    if delegate_client is not None:
        await delegate_client.aclose()

app = FastAPI(title="Twilight API Gateway", lifespan=lifespan)

BACKEND_PORT = os.getenv("BACKEND_PORT", "6767")
BACKEND_URL = f"http://127.0.0.1:{BACKEND_PORT}"
API_KEY = os.getenv("API_KEY", "you-really-dont-need-an-API-key-for-twilight-api-as-it-is-free-to-use")
LIMITLESS_API_KEY = os.getenv("LIMITLESS_API_KEY", "")
DELEGATE_BASE_URL = os.getenv("DELEGATE_BASE_URL", "")
DELEGATE_API_KEY = os.getenv("DELEGATE_API_KEY", "")
RATE_LIMIT_RPM = int(os.getenv("RATE_LIMIT_RPM", "12"))
IDLE_TIMEOUT_SECONDS = int(os.getenv("IDLE_TIMEOUT_SECONDS", "30"))

ALIAS_TO_V1 = {
    "/chat/completions": "/v1/chat/completions",
    "/completions": "/v1/completions",
    "/embeddings": "/v1/embeddings",
    "/models": "/v1/models",
}

VALID_ENDPOINTS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/models",
    "/health",
}


def error_response(status_code: int, message: str, error_type: str = "api_error") -> Response:
    return Response(
        content=json.dumps({
            "error": {
                "code": status_code,
                "message": message,
                "type": error_type
            }
        }),
        status_code=status_code,
        media_type="application/json"
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    error_type = "http_error"
    if exc.status_code == 404:
        error_type = "not_found_error"
    elif exc.status_code == 429:
        error_type = "rate_limit_error"
    elif exc.status_code == 405:
        error_type = "method_not_allowed_error"
    elif exc.status_code == 502:
        error_type = "bad_gateway_error"
    elif exc.status_code == 504:
        error_type = "gateway_timeout_error"
    elif exc.status_code >= 500:
        error_type = "internal_server_error"
    elif exc.status_code == 400:
        error_type = "invalid_request_error"
    return error_response(exc.status_code, str(exc.detail), error_type)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return error_response(422, f"Validation error: {exc.errors()}", "invalid_request_error")


@app.exception_handler(404)
async def not_found_exception_handler(request: Request, exc):
    return error_response(404, f"Not Found: The requested endpoint '{request.url.path}' does not exist on Twilight API.", "not_found_error")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    print(f"[Twilight API Gateway] Unhandled internal exception: {exc}")
    return error_response(500, f"Internal Server Error: {str(exc)}", "internal_server_error")


def enforce_no_reasoning(data: dict) -> dict:
    data["reasoning"] = "none"
    data["reasoning_budget"] = 0
    data["reasoning_format"] = "none"
    data["reasoning_effort"] = "none"
    data["thinking"] = "none"
    if "chat_template_kwargs" not in data or not isinstance(data["chat_template_kwargs"], dict):
        data["chat_template_kwargs"] = {}
    data["chat_template_kwargs"]["enable_thinking"] = False
    return data


# Simple sliding window rate limiter: rate_key -> list of timestamps
request_history = defaultdict(list)

client = httpx.AsyncClient(base_url=BACKEND_URL, timeout=None)
delegate_client = httpx.AsyncClient(
    base_url=DELEGATE_BASE_URL,
    timeout=httpx.Timeout(120.0, connect=30.0)
) if DELEGATE_BASE_URL else None

# Model lifecycle state
llama_process = None
last_request_time = time.time()
model_lock = asyncio.Lock()
is_loading = False


def get_free_vram_mb() -> int:
    try:
        if not shutil.which("nvidia-smi"):
            return 99999
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5
        )
        lines = result.stdout.strip().split("\n")
        if lines and lines[0].strip():
            return int(lines[0].strip())
    except Exception as e:
        print(f"Error querying nvidia-smi: {e}")
    return 99999


def calculate_dynamic_ngl() -> int:
    default_ngl = int(os.getenv("NGL", "99"))
    free_mb = get_free_vram_mb()
    # Rule: If GPU has less than 1.5 GB (1536 MB) of free VRAM, ignore NGL and dynamically
    # load less than 7 layers (0 to 6), getting smaller as VRAM shrinks down to 0.
    if free_mb >= 1536:
        return default_ngl
    else:
        ngl = max(0, min(6, int(free_mb / 256)))
        print(f"[Twilight API VRAM Guard] Free VRAM is {free_mb} MB (< 1.5 GB). Dynamically setting -ngl to {ngl}")
        return ngl


async def ensure_backend_running():
    global llama_process, is_loading
    async with model_lock:
        # Check if backend is already responding
        try:
            r = await client.get("/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass

        # If process died or was unloaded, start it
        if llama_process is not None and llama_process.poll() is not None:
            print("[Twilight API Gateway] llama-server process exited unexpectedly. Restarting...")
            llama_process = None

        if llama_process is None:
            is_loading = True
            ngl = calculate_dynamic_ngl()
            free_mb = get_free_vram_mb()

            model_file = os.getenv("HF_MODEL_FILE", "Ternary-Bonsai-2-2B-PTQ1_0.gguf")
            mmproj_file = os.getenv("HF_MMPROJ_FILE", "Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf")

            cmd = [
                "/usr/local/bin/llama-server",
                "-m", f"/data/models/{model_file}",
                "--host", "127.0.0.1",
                "--port", BACKEND_PORT,
                "-ngl", str(ngl),
                "-c", os.getenv("CTX_SIZE", "8192"),
                "-np", os.getenv("PARALLEL", "4"),
                "-fa", os.getenv("FLASH_ATTN", "on"),
                "-ctk", os.getenv("CACHE_TYPE_K", "q4_0"),
                "-ctv", os.getenv("CACHE_TYPE_V", "q4_0"),
                "--reasoning-budget", "0"
            ]

            if free_mb >= 900:
                cmd.extend(["--mmproj", f"/data/models/{mmproj_file}"])
                print(f"[Twilight API VRAM Guard] Free VRAM is {free_mb} MB (>= 900 MB). Including --mmproj.")
            else:
                print(f"[Twilight API VRAM Guard] Free VRAM is {free_mb} MB (< 900 MB). Omitting --mmproj.")

            print(f"[Twilight API Gateway] Starting llama-server with -ngl={ngl}...")
            llama_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            # Wait for backend to be healthy (up to 45 seconds)
            start_time = time.time()
            healthy = False
            while time.time() - start_time < 45.0:
                if llama_process.poll() is not None:
                    # Process died during startup
                    out, _ = llama_process.communicate()
                    print(f"[Twilight API Gateway] llama-server failed to start:\n{out}")
                    llama_process = None
                    is_loading = False
                    raise HTTPException(status_code=500, detail="Inference backend failed to start.")

                try:
                    r = await client.get("/health", timeout=1.0)
                    if r.status_code == 200:
                        healthy = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.5)

            is_loading = False
            if not healthy:
                if llama_process:
                    llama_process.terminate()
                    llama_process = None
                raise HTTPException(status_code=504, detail="Inference backend startup timed out.")
            print("[Twilight API Gateway] llama-server is online and ready.")


async def idle_unload_worker():
    global llama_process, last_request_time
    while True:
        await asyncio.sleep(15)
        async with model_lock:
            if llama_process is not None and llama_process.poll() is None:
                idle_duration = time.time() - last_request_time
                if idle_duration > IDLE_TIMEOUT_SECONDS:
                    print(f"[Twilight API Gateway] Model idle for {int(idle_duration)}s (threshold: {IDLE_TIMEOUT_SECONDS}s). Unloading llama-server to free VRAM...")
                    try:
                        llama_process.terminate()
                        try:
                            llama_process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            llama_process.kill()
                    except Exception as e:
                        print(f"[Twilight API Gateway] Error unloading model: {e}")
                    llama_process = None
                    print("[Twilight API Gateway] Model successfully unloaded.")





@app.middleware("http")
async def gateway_middleware(request: Request, call_next):
    global last_request_time
    try:
        path = request.url.path
        method = request.method
        effective_path = ALIAS_TO_V1.get(path, path)

        if path == "/" and method != "POST":
            raise HTTPException(status_code=405, detail="Method Not Allowed: Root URL does not support GET.")

        if effective_path in ("/v1/chat/completions", "/v1/completions") and method != "POST":
            raise HTTPException(status_code=405, detail=f"Method Not Allowed: Endpoint '{path}' requires POST.")

        if effective_path not in VALID_ENDPOINTS and path != "/":
            return error_response(404, f"Not Found: The requested endpoint '{path}' does not exist on Twilight API.", "not_found_error")

        auth_header = request.headers.get("Authorisation", "")
        api_key_header = request.headers.get("x-api-key", "")

        token = ""
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
        elif api_key_header:
            token = api_key_header.strip()

        # Check if limitless
        is_limitless = LIMITLESS_API_KEY and token == LIMITLESS_API_KEY

        if not is_limitless:
            # Enforce rate limit
            client_ip = request.client.host if request.client else "unknown"
            rate_key = f"{client_ip}:{token}"

            now = time.time()
            window_start = now - 60.0
            history = request_history[rate_key]
            history[:] = [t for t in history if t > window_start]

            if len(history) >= RATE_LIMIT_RPM:
                raise HTTPException(
                    status_code=429,
                    detail=f"Twilight API rate limit exceeded. Standard API keys are limited to {RATE_LIMIT_RPM} requests per minute. Use a limitless key or wait before retrying."
                )
            history.append(now)

        # Update last request time and ensure backend is running only for targeted AI/model endpoints
        if effective_path in VALID_ENDPOINTS:
            free_mb = get_free_vram_mb()
            if free_mb < 900 and DELEGATE_BASE_URL and delegate_client is not None:
                print(f"[Twilight API Delegate Guard] Free VRAM is {free_mb} MB (< 900 MB) and DELEGATE_BASE_URL is configured. Delegating request to {DELEGATE_BASE_URL}...")
                url = httpx.URL(path=effective_path, query=request.url.query.encode("utf-8"))
                headers = dict(request.headers)
                headers.pop("host", None)
                if DELEGATE_API_KEY:
                    headers["authorization"] = f"Bearer {DELEGATE_API_KEY}"

                req_content = await request.body()
                content_type = request.headers.get("content-type", "")
                if "application/json" in content_type and req_content:
                    try:
                        data = json.loads(req_content)
                        if isinstance(data, dict):
                            data = enforce_no_reasoning(data)
                            req_content = json.dumps(data).encode("utf-8")
                            if "content-length" in headers:
                                headers["content-length"] = str(len(req_content))
                    except Exception as e:
                        print(f"[Twilight API Delegate Gateway] Error enforcing reasoning: {e}")

                req = delegate_client.build_request(
                    method=request.method,
                    url=url,
                    headers=headers,
                    content=req_content
                )
                r = await delegate_client.send(req, stream=True)
                if r.status_code == 404:
                    return error_response(404, f"Not Found: The requested endpoint '{path}' was not found on delegate API.", "not_found_error")

                resp_headers = dict(r.headers)
                resp_headers.pop("content-length", None)
                resp_headers.pop("content-encoding", None)

                return StreamingResponse(
                    r.aiter_bytes(),
                    status_code=r.status_code,
                    headers=resp_headers
                )

            last_request_time = time.time()
            await ensure_backend_running()

        # Proxy request to llama-server backend
        url = httpx.URL(path=effective_path, query=request.url.query.encode("utf-8"))

        headers = dict(request.headers)
        headers.pop("host", None)

        req_content = await request.body()
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type and req_content:
            try:
                data = json.loads(req_content)
                if isinstance(data, dict):
                    free_mb = get_free_vram_mb()
                    if free_mb < 900:
                        print(f"[Twilight API VRAM Guard] Free VRAM is {free_mb} MB (< 900 MB). Stripping images and files from payload (mmproj not loaded).")
                        for k in ["images", "image_url", "file", "files", "attachments"]:
                            data.pop(k, None)
                        if "messages" in data and isinstance(data["messages"], list):
                            for msg in data["messages"]:
                                if isinstance(msg, dict):
                                    for k in ["images", "image_url", "file", "files", "attachments"]:
                                        msg.pop(k, None)
                                    content = msg.get("content")
                                    if isinstance(content, list):
                                        new_content = []
                                        for part in content:
                                            if isinstance(part, dict):
                                                part_type = part.get("type", "")
                                                if part_type == "text":
                                                    new_content.append(part)
                                                else:
                                                    print(f"[Twilight API VRAM Guard] Ignoring content part type '{part_type}' due to low VRAM (< 1.5 GB)")
                                            else:
                                                new_content.append(part)
                                        msg["content"] = new_content

                    data = enforce_no_reasoning(data)
                    req_content = json.dumps(data).encode("utf-8")
                    if "content-length" in headers:
                        headers["content-length"] = str(len(req_content))
            except Exception as e:
                print(f"[Twilight API Gateway] Error enforcing reasoning: {e}")

        req = client.build_request(
            method=request.method,
            url=url,
            headers=headers,
            content=req_content
        )
        r = await client.send(req, stream=True)
        if r.status_code == 404:
            return error_response(404, f"Not Found: The requested endpoint '{path}' was not found on Twilight API.", "not_found_error")

        resp_headers = dict(r.headers)
        resp_headers.pop("content-length", None)
        resp_headers.pop("content-encoding", None)

        return StreamingResponse(
            r.aiter_bytes(),
            status_code=r.status_code,
            headers=resp_headers
        )
    except HTTPException as exc:
        error_type = "http_error"
        if exc.status_code == 404:
            error_type = "not_found_error"
        elif exc.status_code == 429:
            error_type = "rate_limit_error"
        elif exc.status_code == 405:
            error_type = "method_not_allowed_error"
        elif exc.status_code == 502:
            error_type = "bad_gateway_error"
        elif exc.status_code == 504:
            error_type = "gateway_timeout_error"
        elif exc.status_code >= 500:
            error_type = "internal_server_error"
        elif exc.status_code == 400:
            error_type = "invalid_request_error"
        return error_response(exc.status_code, str(exc.detail), error_type)
    except httpx.RequestError as exc:
        return error_response(502, f"Twilight API backend inference server unreachable: {exc}", "bad_gateway_error")
    except Exception as exc:
        print(f"[Twilight API Gateway] Unhandled internal exception: {exc}")
        return error_response(500, f"Internal Server Error: {str(exc)}", "internal_server_error")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "6769"))
    uvicorn.run(app, host="0.0.0.0", port=port)