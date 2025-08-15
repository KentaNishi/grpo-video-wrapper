FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

# Set environment variables to prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Tokyo
ENV PIP_DEFAULT_TIMEOUT=100 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Update package lists and install essential packages
# Clean apt cache first
RUN rm -rf /var/lib/apt/lists/* \
 && apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    # Added for Python.h (needed for flash-attn build)
    python3.12-dev \
    python3.12-venv \
    git \
    wget \
    build-essential \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    cmake \
    # Added for SSL certificate handling
    ca-certificates \
 && update-ca-certificates \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/*

# Ensure python3 points to python3.12
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1
# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# 作業ディレクトリを指定
WORKDIR /workspace
COPY pyproject.toml ./pyproject.toml
COPY uv.lock ./uv.lock
RUN wget https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.3.18/flash_attn-2.7.4+cu128torch2.7-cp312-cp312-linux_x86_64.whl

# Install Python dependencies using uv
# Set MAX_JOBS=1 for flash-attn build compatibility
# Specify PyTorch index URL
RUN uv sync

# Default command (optional, can be overridden)
CMD ["/bin/bash"]

# Reset DEBIAN_FRONTEND to default
ENV DEBIAN_FRONTEND=dialog