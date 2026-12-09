# Stage 1: Build PrismLM llama.cpp
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS builder

RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

# Leave empty to let CMake auto-detect, or set per-deploy via build-arg / compose
ARG CUDA_ARCHITECTURES=""
ENV CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}

ARG PRISMLM_REPO=https://github.com/PrismML-Eng/llama.cpp
ARG PRISMLM_REF=prism

RUN git clone ${PRISMLM_REPO} /tmp/llama.cpp && \
    cd /tmp/llama.cpp && \
    git checkout ${PRISMLM_REF} && \
    ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 && \
    export LIBRARY_PATH="/usr/local/cuda/lib64/stubs:${LIBRARY_PATH}" && \
    cmake -B build \
      -DGGML_CUDA=ON \
      ${CMAKE_CUDA_ARCHITECTURES:+-DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}} \
      -DCMAKE_EXE_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
      -DCMAKE_SHARED_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
      -DLLAMA_BUILD_TESTS=OFF && \
    cmake --build build --config Release --target llama-server -j$(nproc) && \
    rm -f /usr/local/cuda/lib64/stubs/libcuda.so.1

# Stage 2: Runtime Image
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    curl \
    git \
    libgomp1 \
    libcurl4 \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy project definition and install dependencies via uv (creates .venv)
COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev || uv sync --no-dev

# Copy built llama-server binary and shared libraries
COPY --from=builder /tmp/llama.cpp/build/bin/llama-server /usr/local/bin/llama-server
COPY --from=builder /tmp/llama.cpp/build/bin/*.so* /usr/local/lib/llama/
RUN echo "/usr/local/lib/llama" > /etc/ld.so.conf.d/llama.conf && ldconfig

# Verify shared library dependencies
RUN ldd /usr/local/bin/llama-server

# Copy scripts and configuration
COPY scripts/ ./scripts/
RUN chmod +x scripts/entrypoint.sh

# Create persistent storage directories
RUN mkdir -p /data/models /data/hf_cache

EXPOSE 6769

CMD ["./scripts/entrypoint.sh"]