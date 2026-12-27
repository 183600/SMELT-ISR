"""Docker 环境一致性门：GPU 锁、CPU 锁、Dockerfile、Makefile 与入口守卫必须同口径。

背景：Dockerfile 曾长期以「运行（GPU，--gpus all）」示人——基础镜像是 CUDA
devel、环境变量设了 CUBLAS_WORKSPACE_CONFIG、Makefile 还有 docker-run-gpu
目标，实际装进去的却是 CPU 锁里的 torch==…+cpu。镜像里根本没有 CUDA 构建的
PyTorch，--gpus all 下实验入口 --device 的默认值静默变成 cpu，一次「GPU 实验」
跑在 CPU 上而不自知。修复把 GPU 环境拆成 Dockerfile 的 gpu 构建目标，配上独立
的 GPU 锁（requirements-lock-gpu.txt）与入口守卫（scripts/docker_gpu_entrypoint.py）。

本模块守住四件事，全部只读仓库文本，不联网、不需要 Docker：

1. GPU 锁 = CPU 锁逐包同版本，只允许 torch 换本地版本后缀（+cpu → +cuNNN）
   并多出 CUDA 运行库；CPU 锁 `make freeze` 后忘了 `make freeze-gpu` 即失败。
2. Makefile 的 TORCH_CUDA / CUDA_BASE_IMAGE 默认值与 GPU 锁里 torch 的 CUDA
   构建同主次版本——两者脱节时构建期自检必然失败，构建命令却毫无提示。
3. Dockerfile 的 gpu 目标安装 GPU 锁、默认（最后一个）stage 的 cpu 目标安装
   CPU 锁；make docker-run-gpu 跑的是 GPU 镜像并带 --gpus all。
4. 入口守卫：CPU 构建或 CUDA 不可用时拒绝运行，CUDA 可用时放行并 exec 命令。
"""

from __future__ import annotations

import importlib.util
import io
import os
import re
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from tests._core_support import *

REPO_ROOT = Path(__file__).resolve().parents[1]
CPU_LOCK = REPO_ROOT / "requirements-lock.txt"
GPU_LOCK = REPO_ROOT / "requirements-lock-gpu.txt"
DOCKERFILE = REPO_ROOT / "Dockerfile"
MAKEFILE = REPO_ROOT / "Makefile"
ENTRYPOINT = REPO_ROOT / "scripts" / "docker_gpu_entrypoint.py"

# 两份锁同一口径不锁的引导工具。
BOOTSTRAP_TOOLS = ("pip", "setuptools", "wheel")
# GPU 锁相对 CPU 锁只允许多出这些 CUDA 运行库（torch 的 CUDA 构建自带）。
CUDA_RUNTIME_PREFIXES = ("nvidia-", "cuda-")
CUDA_RUNTIME_NAMES = ("triton",)


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_lock(path: Path) -> dict[str, str]:
    """锁文件 → {规范化包名: 版本}，跳过注释行。"""
    pins: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==(\S+)", line)
        assert match is not None, f"{path.name}: 无法解析的行 {line!r}"
        name, version = match.groups()
        pins[_canonical(name)] = version
    return pins


def _make_default(makefile: str, variable: str) -> str:
    match = re.search(rf"^{re.escape(variable)}\s*\?=\s*(\S+)", makefile, re.MULTILINE)
    assert match is not None, f"Makefile 缺少 {variable} ?= 默认值"
    return match.group(1)


def _make_target(makefile: str, target: str) -> str:
    """make 目标的完整配方（含反斜杠续行）。"""
    pattern = rf"^{re.escape(target)}:\n((?:\t.*(?:\\\n)?\n)+)"
    match = re.search(pattern, makefile, re.MULTILINE)
    assert match is not None, f"Makefile 缺少 {target} 目标"
    return match.group(1)


def _dockerfile_stages(text: str) -> dict[str, str]:
    """Dockerfile → {stage 名: 该 stage 的指令文本}，按出现顺序。

    第一个 FROM 之前的 ARG / 注释记在 "<preamble>" 下。
    """
    stages: dict[str, str] = {"<preamble>": ""}
    current = "<preamble>"
    for line in text.splitlines():
        match = re.match(r"FROM\s+\S+\s+AS\s+(\S+)", line, re.IGNORECASE)
        if match:
            current = match.group(1)
            stages[current] = ""
            continue
        stages[current] += line + "\n"
    return stages


def _load_entrypoint() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_docker_gpu_entrypoint_under_test", ENTRYPOINT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_torch(cuda: str | None, available: bool) -> types.SimpleNamespace:
    """替身 torch：只提供入口守卫用到的属性，不导入真实 torch（CPU 构建）。"""
    return types.SimpleNamespace(
        __version__="0.0+fake",
        version=types.SimpleNamespace(cuda=cuda),
        cuda=types.SimpleNamespace(
            is_available=lambda: available,
            device_count=lambda: int(available),
            get_device_name=lambda index: f"FakeGPU-{index}",
        ),
    )


class DockerEnvironmentTests(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.cpu_lock = _parse_lock(CPU_LOCK)
        cls.gpu_lock = _parse_lock(GPU_LOCK)
        cls.makefile = MAKEFILE.read_text(encoding="utf-8")

    def test_gpu_lock_only_swaps_torch_build_and_adds_cuda_runtime(self):
        torch_cpu = self.cpu_lock["torch"]
        torch_gpu = self.gpu_lock["torch"]
        cpu_match = re.fullmatch(r"(.+)\+cpu", torch_cpu)
        self.assertIsNotNone(cpu_match, f"CPU 锁的 torch 应钉到 +cpu 本地版本：{torch_cpu}")
        self.assertRegex(
            torch_gpu,
            rf"{re.escape(cpu_match.group(1))}\+cu[0-9]+$",
            "GPU 锁的 torch 必须是同一版本的 CUDA 构建（本地版本 +cuNNN）",
        )
        for name, version in sorted(self.cpu_lock.items()):
            if name == "torch":
                continue
            self.assertEqual(
                self.gpu_lock.get(name),
                version,
                f"GPU 锁里的 {name} 与 CPU 锁不同；请 make freeze-gpu 重新生成",
            )
        for name in sorted(set(self.gpu_lock) - set(self.cpu_lock)):
            self.assertTrue(
                name.startswith(CUDA_RUNTIME_PREFIXES) or name in CUDA_RUNTIME_NAMES,
                f"GPU 锁相对 CPU 锁只允许多出 CUDA 运行库，多出了 {name}",
            )
        for tool in BOOTSTRAP_TOOLS:
            self.assertNotIn(tool, self.gpu_lock, f"{tool} 属引导工具，与 CPU 锁同一口径不锁")

    def test_makefile_defaults_match_gpu_lock(self):
        torch_gpu = self.gpu_lock["torch"]
        cuda_build = torch_gpu.split("+", 1)[1]
        self.assertEqual(
            _make_default(self.makefile, "TORCH_CUDA"),
            cuda_build,
            "Makefile 的 TORCH_CUDA 默认值必须与 GPU 锁里 torch 的 CUDA 构建一致",
        )
        base_image = _make_default(self.makefile, "CUDA_BASE_IMAGE")
        tag_match = re.search(r":(\d+)\.(\d+)(?:\.(\d+))?-devel-", base_image)
        self.assertIsNotNone(
            tag_match, f"CUDA_BASE_IMAGE 应是 nvidia/cuda:<版本>-devel-…：{base_image}"
        )
        major, minor = tag_match.groups()[:2]
        # cu126 ↔ 12.6，cu130 ↔ 13.0：nvcc 与 torch.version.cuda 必须同主次版本。
        self.assertEqual(
            f"{major}{minor}",
            cuda_build.removeprefix("cu"),
            "CUDA_BASE_IMAGE 的 CUDA 主次版本必须与 torch 的 CUDA 构建一致",
        )
        toolkit = self.gpu_lock.get("cuda-toolkit")
        if toolkit is not None:
            self.assertEqual(toolkit.split(".")[:2], [major, minor])

    def test_dockerfile_targets_install_their_own_lock(self):
        stages = _dockerfile_stages(DOCKERFILE.read_text(encoding="utf-8"))
        self.assertEqual(
            list(stages)[-1],
            "cpu",
            "cpu 必须是最后一个 stage：不带 --target 的 docker build 才得到 CPU 镜像",
        )
        for stage, own_lock, other_lock in (
            ("gpu", GPU_LOCK.name, CPU_LOCK.name),
            ("cpu", CPU_LOCK.name, GPU_LOCK.name),
        ):
            text = stages[stage]
            self.assertIn(f"-r {own_lock}", text, f"{stage} 目标应安装 {own_lock}")
            self.assertNotIn(f"-r {other_lock}", text, f"{stage} 目标不应安装 {other_lock}")
            # uv 默认的 first-index 策略在第一个含该包名的源上停下（PyTorch 源上有
            # 旧版 certifi 等镜像包），两份锁在它下面都无法解析。
            self.assertIn(
                "--index-strategy unsafe-best-match", text, f"{stage} 目标缺少 --index-strategy"
            )
        gpu = stages["gpu"]
        self.assertIn("scripts/docker_gpu_entrypoint.py", gpu)
        self.assertRegex(gpu, r"(?m)^RUN python \S+ --build-check$", "gpu 目标缺少构建期自检")
        self.assertRegex(
            gpu,
            r'(?m)^ENTRYPOINT \["python", "\S*/docker_gpu_entrypoint\.py"\]$',
            "gpu 目标缺少入口守卫",
        )

    def test_make_docker_targets_run_the_matching_image(self):
        run_gpu = _make_target(self.makefile, "docker-run-gpu")
        self.assertIn("--gpus all", run_gpu)
        self.assertIn("$(DOCKER_IMAGE_GPU)", run_gpu)
        self.assertNotIn("$(DOCKER_IMAGE)", run_gpu)
        build_gpu = _make_target(self.makefile, "docker-build-gpu")
        self.assertIn("--target gpu", build_gpu)
        self.assertIn("--build-arg BASE_IMAGE=$(CUDA_BASE_IMAGE)", build_gpu)
        self.assertIn("-t $(DOCKER_IMAGE_GPU)", build_gpu)
        run_cpu = _make_target(self.makefile, "docker-run")
        self.assertIn("$(DOCKER_IMAGE)", run_cpu)
        self.assertNotIn("--gpus", run_cpu)
        self.assertNotEqual(
            _make_default(self.makefile, "DOCKER_IMAGE_GPU"),
            _make_default(self.makefile, "DOCKER_IMAGE"),
            "GPU 镜像必须用独立的 tag，否则与 CPU 镜像同名互相覆盖",
        )


class DockerGpuEntrypointTests(unittest.TestCase):
    """scripts/docker_gpu_entrypoint.py：GPU 镜像的构建期自检与运行期守卫。

    脚本在模块顶层 import torch，这里用替身对象替换掉模块属性：测试环境里
    真实的 torch 是 CPU 构建，无法覆盖「CUDA 可用」的放行路径。
    """

    def setUp(self) -> None:
        self.module = _load_entrypoint()
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()

    def test_build_check_accepts_cuda_build_matching_toolchain(self):
        with (
            mock.patch.object(self.module, "torch", _fake_torch("12.6", False)),
            mock.patch.dict(os.environ, {"CUDA_VERSION": "12.6.3"}),
        ):
            self.assertEqual(self.module.build_check(self.stdout), 0)
        self.assertIn("12.6", self.stdout.getvalue())

    def test_build_check_rejects_cpu_build(self):
        with (
            mock.patch.object(self.module, "torch", _fake_torch(None, False)),
            mock.patch.dict(os.environ, {"CUDA_VERSION": "12.6.3"}),
        ):
            self.assertEqual(self.module.build_check(self.stdout), 1)
        self.assertIn("不是 CUDA 构建", self.stdout.getvalue())

    def test_build_check_rejects_toolchain_mismatch(self):
        # 忘记 --build-arg BASE_IMAGE=... 时，基础镜像还是默认的 CUDA 12.4.1。
        with (
            mock.patch.object(self.module, "torch", _fake_torch("12.6", False)),
            mock.patch.dict(os.environ, {"CUDA_VERSION": "12.4.1"}),
        ):
            self.assertEqual(self.module.build_check(self.stdout), 1)
        self.assertIn("--build-arg BASE_IMAGE", self.stdout.getvalue())

    def test_build_check_without_toolchain_only_requires_cuda_build(self):
        with (
            mock.patch.object(self.module, "torch", _fake_torch("12.6", False)),
            mock.patch.object(self.module, "_base_toolkit_version", return_value=None),
        ):
            self.assertEqual(self.module.build_check(self.stdout), 0)

    def test_runtime_check_refuses_when_cuda_is_unavailable(self):
        with mock.patch.object(self.module, "torch", _fake_torch("12.6", False)):
            self.assertEqual(self.module.runtime_check(self.stdout, self.stderr), 1)
        self.assertIn("torch.cuda.is_available()=False", self.stderr.getvalue())
        self.assertIn("--gpus all", self.stderr.getvalue())
        self.assertIn("525.60.13", self.stderr.getvalue())

    def test_runtime_check_refuses_cpu_build(self):
        with mock.patch.object(self.module, "torch", _fake_torch(None, False)):
            self.assertEqual(self.module.runtime_check(self.stdout, self.stderr), 1)
        self.assertIn("CPU 镜像", self.stderr.getvalue())

    def test_runtime_check_passes_and_main_execs_command(self):
        with (
            mock.patch.object(self.module, "torch", _fake_torch("12.6", True)),
            mock.patch("os.execvp") as execvp,
        ):
            self.assertEqual(self.module.runtime_check(self.stdout, self.stderr), 0)
            self.assertEqual(self.module.main(["python", "experiment.py", "--self-test"]), 0)
        self.assertIn("GPU 就绪", self.stdout.getvalue())
        self.assertIn("FakeGPU-0", self.stdout.getvalue())
        execvp.assert_called_once_with("python", ["python", "experiment.py", "--self-test"])

    def test_main_build_check_mode_and_usage_errors(self):
        with (
            mock.patch.object(self.module, "torch", _fake_torch("12.6", True)),
            mock.patch.object(self.module, "build_check", return_value=7) as check,
        ):
            self.assertEqual(self.module.main(["--build-check"]), 7)
            self.assertEqual(self.module.main(["--build-check", "extra"]), 2)
            self.assertEqual(self.module.main([]), 2)
        check.assert_called_once_with(sys.stdout)
