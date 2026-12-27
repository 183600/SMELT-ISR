# 环境确定性指南

## 1. 环境指纹结构

每次运行会生成 `environment.json`（`smelt-isr/environment/v1` 格式），其中 `environment_id` 是关键字段：

```json
{
  "environment_id": "sha256:abcd1234...",
  "python": "3.10.12",
  "platform": "Linux-5.15.0-x86_64",
  "cpu": "Intel(R) Xeon...",
  "torch": "2.2.2+cu121",
  "device": "NVIDIA A100...",
  "driver": "535.104.05",
  "determinism": {
    "cudnn_deterministic": true,
    "cudnn_benchmark": false,
    "cublas_workspace_config": ":4096:8"
  },
  "packages_critical": {
    "torch": "2.2.2",
    "numpy": "1.26.4",
    "cuda-python": "12.1"
  }
}
```

## 2. 可重现构建

使用以下文件确保环境一致：

| 文件 | 用途 |
|---|---|
| `pyproject.toml` | 运行依赖声明（`pip install -e .` 安装 numpy/torch） |
| `requirements-lock.txt` | 完整环境锁文件（直接依赖 + 全部传递依赖 + 质量门工具链，`make freeze` 重新生成）；**复跑实验产出请用它重建环境**；torch 钉在 `+cpu` 构建，是逐位复现基线 |
| `requirements-lock-gpu.txt` | GPU 环境锁文件：`requirements-lock.txt` 只把 torch 换成同版本的 CUDA 构建（`torch==2.14.1+cu126`），并钉死该构建自带的 CUDA 运行库；`make freeze-gpu` 重新生成（CPU 锁更新后必须跟着重跑，`tests/_core_DockerEnvironmentTests.py` 核对两份锁一致） |
| `requirements-ci.txt` | CI 预热的直接依赖 pin（numpy/torch/jsonschema 精确版本，不是完整锁）；`requirements/` 目录下的 `ci.txt`/`dev.txt`/`lock.txt` 是指向根目录规范文件的符号链接，不是副本 |
| `Dockerfile` | 容器化构建模板：默认构建目标是 CPU 镜像，`--target gpu` 构建 GPU 镜像 |

### 2.1 容器构建

CPU 镜像（默认目标；与 `requirements-lock.txt` 逐包一致，torch 为 `+cpu` 构建，
是逐位复现基线）：

```bash
docker build -t smelt-isr:repro-2026-11-29 -f Dockerfile .
docker run -v $(pwd):/workspace smelt-isr:repro-2026-11-29
```

GPU 镜像（与 `requirements-lock-gpu.txt` 逐包一致，torch 为 CUDA 构建）。基础
镜像必须与 torch 的 CUDA 构建同主次版本（`12.6.3` ↔ `+cu126`），构建期自检会
核对；宿主机需要 nvidia-container-toolkit 与 NVIDIA 驱动（CUDA 12.x 构建：
>= 525.60.13）。镜像的 ENTRYPOINT 在容器内 CUDA 不可用时直接报错退出，不会
让实验入口静默退回 CPU：

```bash
docker build --target gpu --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu22.04 \
  -t smelt-isr:gpu -f Dockerfile .
docker run --gpus all --shm-size=8g -v $(pwd):/workspace smelt-isr:gpu
```

两个构建都有 Makefile 入口：`make docker-build` / `make docker-run`（CPU）与
`make docker-build-gpu` / `make docker-run-gpu`（GPU）。V100 等 Volta 及更早的
GPU 不受 CUDA 13 构建支持，需要 CUDA 12.6 构建；换其他 CUDA 变体见
`requirements-lock-gpu.txt` 头注释。

### 2.2 非容器构建

```bash
# 建议使用 uv 或 conda 环境
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
# 逐位复现实验产出：用完整锁文件重建环境（torch 的 +cpu 本地版本号
# 需要带 CPU wheel 源，见 requirements-lock.txt 头注释）。
# --index-strategy 不能省：uv 默认的 first-index 策略在第一个含该包名的源上
# 停下，而 PyTorch 源上有旧版 certifi 等镜像包，锁文件会解析失败。
uv pip install -r requirements-lock.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match
# GPU 环境（Linux x86_64）：同一份锁，torch 换成 CUDA 构建
uv pip install -r requirements-lock-gpu.txt \
  --extra-index-url https://download.pytorch.org/whl/cu126 \
  --index-strategy unsafe-best-match
```

## 3. 硬件因素的可选纳录

以下硬件信息会在检测到差异时自动写入 `environment.json`：

| 字段 | 何时纳入 | 说明 |
|---|---|---|
| `cpu_microcode` | 检测到变更时 | 影响向量指令的行为 |
| `bios_version` | 检测到变更时 | 可能影响 CPU 调度策略 |
| `gpu_firmware` | 检测到变更时 | 影响 CUDA 计算行为 |

## 4. 环境检查命令

```bash
# 检查当前环境是否与归档运行匹配
python experiment.py --check-environment runs/final/A

# 严格检查：要求包版本完全一致
python experiment.py --check-environment runs/final/A --check-environment-strict
```

## 5. 常见问题

### 5.1 同一代码 + 同一数据 + 同一软件包 ≠ 同一硬件

即使 `environment_id` 一致，跨机器或跨 GPU 架构的运行可能因浮点归约顺序产生微小差异。应使用 `--self-test` 进行逐位复现校验。

### 5.2 NVIDIA 驱动版本不可用

如果 `nvidia-smi` 命令不可用或权限受限，`driver` 字段记为 `null`。此时应手动检查驱动版本。

### 5.3 集群负载波动

集群共享节点上的负载、GPU 共享状态可能影响结果。建议：

- 使用专用节点或容器；
- 记录运行时的 GPU 利用率；
- 若发现显著波动，考虑重跑受影响的种子；
