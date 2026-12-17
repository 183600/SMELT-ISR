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
    python3 \
    python3-venv \
    git \
    curl \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 创建 Python 3.12 虚拟环境
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
RUN python3 -m venv /opt/uv-bootstrap && \
    /opt/uv-bootstrap/bin/pip install --no-cache-dir uv && \
    /opt/uv-bootstrap/bin/uv venv --python 3.12 /opt/venv

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# 设置工作目录
WORKDIR /workspace

# 复制依赖文件（利用 Docker 缓存层）
# 使用完整锁文件而不是 requirements-ci.txt：镜像里的 Python 环境必须与
# requirements-lock.txt 逐包一致（含传递依赖与质量门工具链），否则
# 「同一 commit 的镜像」与「同一 commit 的锁文件」会解出不同的依赖树。
COPY requirements-lock.txt pyproject.toml ./

# 安装锁定依赖（CPU wheel；torch 的 +cpu 本地版本号需要该源）
RUN /opt/uv-bootstrap/bin/uv pip install --python /opt/venv/bin/python -r requirements-lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

# 复制源码
COPY . .

# 以可编辑模式安装本项目：--no-deps 避免解析器重新挑选依赖版本，
# 依赖只由上面的锁文件决定（否则 pip/uv 可能把 jsonschema、numpy 等
# 升到与锁文件不同的版本，镜像就不再可复现）。
RUN /opt/uv-bootstrap/bin/uv pip install --python /opt/venv/bin/python --no-deps -e .

# 设置环境变量（可被运行时覆盖）
ENV TORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    CUBLAS_WORKSPACE_CONFIG=":4096:8"

# 默认命令：运行自测验证环境
CMD ["python", "experiment.py", "--self-test"]
