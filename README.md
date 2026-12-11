# Twilight API

Twilight API is the free, open-source portable inference service, part of the Twilight AI project, powers both the Twilight Discord bot and Twilight Web, and can be used by anyone as a free AI API provider, featuring native support for ternary language models (`PTQ1.0`) and multimodal image understanding via the PrismLM fork of `llama.cpp`. Built with [`uv`](pyproject.toml:1) and packaged for self-hosted GPU containers with secure Cloudflare Tunnelling and an intelligent rate-limiting gateway proxy.

A **Dopamine Studios** Project.

---

## Free Access

If you want to use the official hosted version of Twilight API rather than self-hosting, you can connect directly to our public endpoint:

* **API URL:** `https://twilight-api.dopaminestudios.in`
* **Public API Key:** `you-really-dont-need-an-API-key-for-twilight-api-as-it-is-free-to-use` *(subject to rate limits of 12 requests per minute)*

This API is completely free to use for everyone, but having an API key helps filter out most bots and abuse.

Questions, suggestions, or issues? Join the support server [here](https://discord.gg/xT4RVAADeU).

---

## Quick Setup

Follow these steps to set up and run Twilight API locally:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/DopamineStudios/twilight-api.git
   cd twilight-api
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and set `TUNNEL_TOKEN`, `API_KEY`, and `LIMITLESS_API_KEY`  (and adjust any optional settings if needed).

3. **Build and launch the inference service**:
   ```bash
   docker compose up --build -d
   ```

<small>The project and its instructions have been built and tested for Linux. If using a Microslop Winshit operating system, please don't bother us with any issues you may face; they will be ignored and deleted.

---

## How it works

| Component | Role |
|:----------|:-----------------------------------------------------------|
| **FastAPI Gateway** | Intercepts incoming requests on port `6769`, enforces sliding-window rate limits (12 RPM) for standard API keys, and forwards unthrottled requests to the backend. |
| **PrismLM llama-server** | High-performance C++ inference engine running locally on port `6767`, optimised for ternary LLMs (`Ternary-Bonsai-2-2B-PTQ1_0.gguf`) and vision projectors (`Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf`). |
| **Cloudflare Tunnel** | Exposes the gateway securely over HTTPS (`https://twilight-api.yourdomain.com`) without exposing local ports to your LAN. |
| **`uv` + Python** | Manages helper utilities and automated Hugging Face model downloads without system Python drift. |

---

## Features

### Inference & Performance

* **Ternary Model Support:** Powered by the PrismLM fork of `llama.cpp`, running cutting-edge 1.58-bit ternary quantised language models with incredible efficiency.

* **Multimodal Vision:** Native projector support (`--mmproj`) allowing image attachments and visual reasoning out-of-the-box.

* **Aggressive Idle Unloading & Quick Reloading:** Automatically unloads `llama-server` after a configurable idle timeout (`IDLE_TIMEOUT_SECONDS=30`) to free GPU VRAM, and instantly reloads the model on-demand when incoming requests arrive.

* **Dynamic VRAM-Based GPU Layer Allocation:** Automatically monitors available GPU VRAM via `nvidia-smi`. If free VRAM drops below 1.5 GB, it dynamically ignores configured layer values and allocates fewer than 7 layers (scaling down to 0 as VRAM shrinks) to prevent OOM errors.

* **OpenAI-Compatible API:** Drop-in compatibility with standard chat completion endpoints (`/v1/chat/completions`) and streaming.

* **Rate Limiting & Limitless Keys:** Built-in sliding window rate limiting (12 RPM) for standard API keys with frictionless public access, alongside a private `LIMITLESS_API_KEY` bypass for trusted bots and services.

* **Delegate Generation:** Automatically delegates requests to a remote llama.cpp server via [`DELEGATE_BASE_URL`](.env.example:15) and [`DELEGATE_API_KEY`](.env.example:16) when free GPU VRAM drops below 900 MB, preserving full image and multimodal payloads without local resource constraints.

* **Portable & Self-Contained:** Multi-stage Docker setup with automated dependency locking via `uv` and persistent volume caching for Hugging Face assets.

* **Zero LAN Exposure:** Securely tunnelled through Cloudflare with API key protection.

---

## License

This project is open source under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. If you modify Twilight API and run it as a network service, you must share your modified source under the same license.
