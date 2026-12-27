#!/usr/bin/env python3
"""GPU 镜像（Dockerfile 的 gpu 构建目标）的入口守卫与构建期自检。

两种调用方式：

- 容器入口（Dockerfile 的 ENTRYPOINT，无参数）：确认 torch 是 CUDA 构建且
  ``torch.cuda.is_available()`` 为真，然后 exec 后续命令（镜像 CMD 或
  ``docker run <镜像> <命令>``）。任何一项不满足都打印原因并以非零状态退出。
  没有这道守卫时，``--gpus all`` 漏带、驱动过旧、或镜像里装成了 CPU 构建，
  实验入口 ``--device`` 的默认值都会静默变成 cpu——一次「GPU 实验」实际跑在
  CPU 上而不自知。确实要在无 GPU 的机器上临时使用该镜像时，用
  ``docker run --entrypoint <命令> ...`` 绕过。
- ``--build-check``（Dockerfile 构建期）：不需要 GPU。只确认 torch 是 CUDA 构建，
  且其 CUDA 主次版本与基础镜像的工具链（nvidia/cuda 镜像的 ``CUDA_VERSION``
  环境变量，否则回退到 ``nvcc --version``）一致——两者不一致时编译自定义
  CUDA 扩展会失败。

退出码：0 = 通过；1 = 自检失败；2 = 入口没有拿到要执行的命令。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import TextIO

import torch

BUILD_CHECK_FLAG = "--build-check"

# 各 CUDA 主版本的最低 Linux 驱动（NVIDIA CUDA 发行说明：12.x 走次版本兼容，
# 任意 12.x 应用可跑在 >= 525.60.13 的驱动上；13.0 起要求 R580 及以上）。
_MINIMUM_DRIVER = {
    "12": ">= 525.60.13",
    "13": ">= 580",
}


def _base_toolkit_version() -> str | None:
    """基础镜像的 CUDA 工具链版本；拿不到时返回 None。"""
    env_version = os.environ.get("CUDA_VERSION", "").strip()
    if env_version:
        return env_version
    try:
        completed = subprocess.run(
            ["nvcc", "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"release (\d+\.\d+)", completed.stdout)
    return match.group(1) if match else None


def _major_minor(version: str) -> tuple[str, ...]:
    return tuple(version.split(".")[:2])


def _driver_hint(cuda_build: str) -> str:
    minimum = _MINIMUM_DRIVER.get(cuda_build.split(".", 1)[0])
    return f"CUDA {cuda_build} 构建要求宿主机 NVIDIA 驱动 {minimum}" if minimum else ""


def build_check(stream: TextIO) -> int:
    """Docker 构建期自检：torch 是 CUDA 构建，且与基础镜像工具链同主次版本。"""
    built = torch.version.cuda
    if not built:
        stream.write(
            "[smelt-isr] GPU 镜像里装进来的 torch 不是 CUDA 构建"
            "（torch.version.cuda=None）：请确认安装的是 "
            "requirements-lock-gpu.txt（make freeze-gpu 生成）。\n"
        )
        return 1
    base = _base_toolkit_version()
    if base is None:
        stream.write(
            f"[smelt-isr] 基础镜像未提供 CUDA_VERSION / nvcc，跳过工具链一致性核对；"
            f"torch 的 CUDA 构建：{built}\n"
        )
        return 0
    if _major_minor(base) != _major_minor(built):
        stream.write(
            f"[smelt-isr] torch 的 CUDA 构建（{built}）与基础镜像的工具链（{base}）"
            "主次版本不一致，编译自定义 CUDA 扩展会失败：请用 "
            "--build-arg BASE_IMAGE=nvidia/cuda:<与 torch.version.cuda 同主次版本>"
            "-devel-ubuntu22.04，或直接 make docker-build-gpu。\n"
        )
        return 1
    stream.write(f"[smelt-isr] 构建期自检通过：torch 的 CUDA 构建 {built}，基础镜像工具链 {base}\n")
    return 0


def runtime_check(stdout: TextIO, stderr: TextIO) -> int:
    """容器入口守卫：torch 是 CUDA 构建且 CUDA 在容器内可用。"""
    built = torch.version.cuda
    if not built:
        stderr.write("[smelt-isr] 该镜像里的 torch 不是 CUDA 构建，请改用 CPU 镜像。\n")
        return 1
    try:
        available = bool(torch.cuda.is_available())
    except Exception as error:  # torch 初始化失败的类型随构建而异，统一按不可用处理
        stderr.write(f"[smelt-isr] torch.cuda.is_available() 抛出异常：{error!r}\n")
        return 1
    if not available:
        stderr.write(
            "[smelt-isr] GPU 镜像要求容器内 CUDA 可用，但 torch.cuda.is_available()=False，"
            "拒绝运行（否则实验入口会静默退回 CPU）。常见原因：docker run 没带 --gpus all；"
            "宿主机未安装 nvidia-container-toolkit；宿主机驱动过旧"
            f"（{_driver_hint(built)}）。要在无 GPU 的机器上使用该镜像，请 "
            "docker run --entrypoint <命令> ...\n"
        )
        return 1
    devices = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    stdout.write(
        f"[smelt-isr] GPU 就绪：torch {torch.__version__}（CUDA {built}），可见设备 {devices}\n"
    )
    return 0


def _usage_error() -> int:
    sys.stderr.write(
        "[smelt-isr] 用法：docker_gpu_entrypoint.py --build-check（构建期自检），"
        "或作为 ENTRYPOINT 携带要执行的命令。\n"
    )
    return 2


def main(argv: list[str]) -> int:
    if BUILD_CHECK_FLAG in argv:
        return build_check(sys.stdout) if len(argv) == 1 else _usage_error()
    status = runtime_check(sys.stdout, sys.stderr)
    if status:
        return status
    if not argv:
        return _usage_error()
    os.execvp(argv[0], argv)  # exec 成功后不再返回
    return 0  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
