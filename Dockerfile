# SMELT-ISR 实验环境 Docker 镜像：同一份 Dockerfile 提供两个构建目标。
#
#   cpu（默认目标）   Python 环境与 requirements-lock.txt 逐包一致（torch 为
#                    +cpu 构建）。这是与 CI 同源的逐位复现基线，不是 GPU 环境。
#   gpu              Python 环境与 requirements-lock-gpu.txt 逐包一致：同一份
#                    requirements-lock.txt 只把 torch 换成同版本的 CUDA 构建
#                    （以 requirements-lock-gpu.txt 里的 torch==…+cuNNN 为准），
#                    并钉死该构建自带的 CUDA 运行库（nvidia-*、cuda-toolkit、
#                    triton）。GPU 实验请用这个目标。
#
# 构建：
#   docker build -t smelt-isr:latest .                    # CPU
#   docker build --target gpu \
#     --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu22.04 \
#     -t smelt-isr:gpu .                                  # GPU
#   等价入口：make docker-build / make docker-build-gpu
#
# 运行（CPU）：
#   docker run --rm -it -v $(pwd):/workspace smelt-isr:latest
#
# 运行（GPU，需要 nvidia-container-toolkit；CUDA 12.x 构建要求宿主机
# NVIDIA 驱动 >= 525.60.13）：
#   docker run --rm -it --gpus all --shm-size=8g -v $(pwd):/workspace smelt-isr:gpu
#   等价入口：make docker-run / make docker-run-gpu
#
# GPU 镜像带入口守卫（scripts/docker_gpu_entrypoint.py）：容器内 CUDA 不可用时
# 直接报错退出，不让实验入口的 --device 默认值静默退回 CPU。
#
# 换 CUDA 变体（如 CUDA 13 构建）：make freeze-gpu TORCH_CUDA=cu130，再以同版本
# 的 devel 基础镜像构建（make docker-build-gpu CUDA_BASE_IMAGE=...）。注意 CUDA 13
# 只支持 Turing（sm_75）及更新的 GPU，V100 等更早的卡需要 CUDA 12.6 构建。

# ---------- 1. 公共层（cpu / gpu 两个目标共用）：系统依赖 + Python 3.12 venv ----------
# BASE_IMAGE 的默认值保持 CPU 镜像的历史基础镜像不变，只有 GPU 构建需要覆盖：
# devel 镜像里的 nvcc 必须与 torch 的 CUDA 构建同主次版本，否则编译 CUDA 扩展
# 失败——gpu 目标的构建期自检会核对。
ARG BASE_IMAGE=nvidia/cuda:12.4.1-devel-ubuntu22.04
FROM ${BASE_IMAGE} AS base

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

# 复制依赖文件（利用 Docker 缓存层；两个目标共用这一层）。
# CPU 目标使用完整锁文件而不是 requirements-ci.txt：镜像里的 Python 环境必须与
# requirements-lock.txt 逐包一致（含传递依赖与质量门工具链），否则
# 「同一 commit 的镜像」与「同一 commit 的锁文件」会解出不同的依赖树。
# GPU 目标同理，用 requirements-lock-gpu.txt（CPU 锁 + torch 的 CUDA 构建 +
# 其自带的 CUDA 运行库，make freeze-gpu 生成）。
COPY requirements-lock.txt requirements-lock-gpu.txt pyproject.toml ./

# ---------- 2. gpu 目标：docker build --target gpu --build-arg BASE_IMAGE=... ----------
FROM base AS gpu

# 安装 GPU 锁定依赖。wheel 源由锁文件里 torch 的 +cuNNN 后缀推导，换 CUDA 变体
# 只需 make freeze-gpu TORCH_CUDA=...（见 Makefile）。
# --index-strategy unsafe-best-match：uv 默认的 first-index 策略在第一个含该
# 包名的源上就停下，而 PyTorch 源上有旧版 certifi 等镜像包，逐包精确 pin 的锁
# 文件会因此解析失败（实测报 no version of certifi==...）。两个源都是官方源，
# 汇总候选不会引入依赖混淆，解析结果仍由锁文件的精确版本决定。
RUN set -eu; \
    cuda="$(sed -n 's/^torch==[^+]*+\(cu[0-9]*\)$/\1/p' requirements-lock-gpu.txt)"; \
    test -n "${cuda}" || { echo 'requirements-lock-gpu.txt 里没有 torch==...+cuNNN，请 make freeze-gpu 重新生成' >&2; exit 1; }; \
    /opt/uv-bootstrap/bin/uv pip install --python /opt/venv/bin/python \
        -r requirements-lock-gpu.txt \
        --extra-index-url "https://download.pytorch.org/whl/${cuda}" \
        --index-strategy unsafe-best-match

# 复制源码
COPY . .

# 以可编辑模式安装本项目：--no-deps 避免解析器重新挑选依赖版本，
# 依赖只由上面的锁文件决定（否则 pip/uv 可能把 jsonschema、numpy 等
# 升到与锁文件不同的版本，镜像就不再可复现）。
RUN /opt/uv-bootstrap/bin/uv pip install --python /opt/venv/bin/python --no-deps -e .

# 设置环境变量（可被运行时覆盖）
ENV TORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    CUBLAS_WORKSPACE_CONFIG=":4096:8"

# 入口守卫放在 /workspace 之外：运行时的 -v $(pwd):/workspace 会把宿主机目录盖在
# 源码之上，镜像自带的脚本不能跟着宿主机工作区一起消失。
COPY scripts/docker_gpu_entrypoint.py /opt/smelt-isr/docker_gpu_entrypoint.py

# 构建期自检（不需要 GPU）：装进来的必须是 CUDA 构建，且与基础镜像的 CUDA
# 工具链同主次版本；忘记 --build-arg BASE_IMAGE=... 时在这里报错。
RUN python /opt/smelt-isr/docker_gpu_entrypoint.py --build-check

# 运行期守卫：CUDA 在容器内不可用则报错退出，不静默退回 CPU。
ENTRYPOINT ["python", "/opt/smelt-isr/docker_gpu_entrypoint.py"]

# 默认命令：运行自测验证环境
CMD ["python", "experiment.py", "--self-test"]

# ---------- 3. cpu 目标（默认目标）----------
# 必须是最后一个 stage：不带 --target 的 docker build 构建最后一个 stage，
# 历史命令 docker build -t smelt-isr:latest . 继续得到 CPU 镜像。
FROM base AS cpu

# 安装锁定依赖（CPU wheel；torch 的 +cpu 本地版本号需要该源）。
# --index-strategy unsafe-best-match 的理由见上方 gpu 目标的注释。
RUN /opt/uv-bootstrap/bin/uv pip install --python /opt/venv/bin/python -r requirements-lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match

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
