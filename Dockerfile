# SMELT-ISR 实验环境 Docker 镜像
#
# 构建：
#   docker build -t smelt-isr:latest .
#
# 运行（CPU）：
#   docker run --rm -it -v $(pwd):/workspace smelt-isr:latest
#
# 运行（GPU，需要 nvidia-container-toolkit）：
#   docker run --rm -it --gpus all -v $(pwd):/workspace smelt-isr:latest

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

LABEL org.opencontainers.image.title="SMELT-ISR" \
      org.opencontainers.image.description="Delayed-merge routing experiments on the SMELT sparse MoE Transformer" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.source="https://github.com/sysml-org/SMELT-ISR" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.authors="SMELT-ISR Team"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    git \
    curl \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 设置 python3.12 为默认 python3
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

# 升级 pip 并安装 uv（更快的包管理器）
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install uv

# 设置工作目录
WORKDIR /workspace

# 复制依赖文件（利用 Docker 缓存层）
COPY requirements-ci.txt pyproject.toml ./

# 安装运行时依赖（CPU wheel）
RUN uv pip install --system -r requirements-ci.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

# 安装开发依赖
RUN uv pip install --system -e ".[dev]"

# 复制源码
COPY . .

# 设置环境变量（可被运行时覆盖）
ENV TORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    CUBLAS_WORKSPACE_CONFIG=":4096:8"

# 默认命令：运行自测验证环境
CMD ["python", "experiment.py", "--self-test"]