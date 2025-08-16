FROM nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04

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
    git \
    wget \
    python3.12 \
    # Added for Python.h (needed for flash-attn build)
    python3.12-dev \
    python3.12-venv \
    build-essential \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    openssh-server \
    tini \
    curl \
    cmake \
    libaio1t64 \
    libaio-dev \
    # Added for SSL certificate handling
    ca-certificates \
 && update-ca-certificates \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/*

RUN mkdir /var/run/sshd \
    && echo 'root:root' | chpasswd  # パスワードは安全な値に変更
EXPOSE 22
# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# 作業ディレクトリを指定
WORKDIR /workspace
COPY pyproject.toml ./pyproject.toml
RUN wget https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.3.14/flash_attn-2.8.2+cu128torch2.7-cp312-cp312-linux_x86_64.whl

# Install Python dependencies using uv
RUN uv python install 3.12 && \
    export PATH="/root/.local/bin:$PATH" && \
    uv venv .venv --python /root/.local/bin/python3.12 && \
    uv sync --extra dev --extra test --extra perf

# Default command (optional, can be overridden)
#ENTRYPOINT ["/bin/bash"]
#["/usr/sbin/sshd","-D"]
#CMD ["/start.sh"]
CMD  ["/bin/bash"]
# Reset DEBIAN_FRONTEND to default
ENV DEBIAN_FRONTEND=dialog