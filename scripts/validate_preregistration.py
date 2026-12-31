#!/usr/bin/env python3
"""验证预注册 JSON 文件是否符合 `schemas/preregistration.v1.json` Schema，
并用训练入口的 Python 权威校验器核对 Schema 无法表达的跨字段/类型约束。

用法：
    python scripts/validate_preregistration.py preregistration.json [schema]

默认 schema 为 `schemas/preregistration.v1.json`。
退出码：0=Schema 与 Python 校验器均通过；1=任一校验失败并打印错误详情；
2=参数或依赖错误。
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

try:
    import jsonschema
except ImportError:  # pragma: no cover - 依赖缺失时给出清晰提示
    print("错误: 未安装 jsonschema，请先 `pip install jsonschema`", file=sys.stderr)
    sys.exit(2)


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA = REPO_ROOT / "schemas" / "preregistration.v1.json"


def load_json(path: Path) -> object:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def validate(instance_path: Path, schema_path: Path = DEFAULT_SCHEMA) -> list[str]:
    """返回校验错误消息列表，空列表表示通过。"""
    try:
        schema = load_json(schema_path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"schema 加载失败 ({schema_path}): {exc}"]

    try:
        instance = load_json(instance_path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"实例加载失败 ({instance_path}): {exc}"]

    validator = jsonschema.Draft7Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
    if not errors:
        return []

    messages: list[str] = []
    for err in errors:
        path = " / ".join(str(p) for p in err.path) or "<root>"
        messages.append(f"[{path}] {err.message}")
    return messages


def python_validation_errors(instance_path: Path) -> list[str]:
    """用训练入口同一 Python 校验器核对文件，返回错误消息列表。

    Schema 侧受 Draft-07 表达力限制：跨字段比较（如 ``max_total_runs >=
    len(seeds)``、``steps >= common_step``、``equivalence_margin <=
    min_effect``）与 Python 类型口径（如 ``common_step`` 不接受 JSON
    浮点 ``2000.0``）只能由 ``load_preregistration`` 拦截。只做 Schema
    校验会让这些文件「通过校验」却在训练入口被拒绝，因此这里在同一
    脚本里补上权威核对。
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        # 局部 import：Schema 校验失败时无需加载 exp（torch/模型等），
        # 保持坏文件快速失败；仅在 Schema 通过后加载权威校验器。
        import exp as exp_package  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - 仓库环境异常时给出清晰提示
        return [f"无法导入 Python 预注册校验器: {type(exc).__name__}: {exc}"]
    # exp 以 exec 组合动态暴露各 part 的函数；用 getattr 取函数，
    # 避免静态分析把动态命名空间误报为缺属性。
    load_preregistration = getattr(exp_package, "load_preregistration", None)
    if not callable(load_preregistration):
        return ["无法导入 Python 预注册校验器: exp.load_preregistration 不可用"]
    try:
        load_preregistration(instance_path)
    except ValueError as exc:
        return [str(exc)]
    return []


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(
            "用法: python scripts/validate_preregistration.py <preregistration.json> [schema.json]",
            file=sys.stderr,
        )
        return 2

    instance_path = Path(argv[0])
    schema_path = Path(argv[1]) if len(argv) > 1 else DEFAULT_SCHEMA

    errors = validate(instance_path, schema_path)
    if errors:
        print(f"预注册文件未通过 Schema 校验 ({instance_path}):", file=sys.stderr)
        for msg in errors:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    python_errors = python_validation_errors(instance_path)
    if python_errors:
        print(
            f"预注册文件通过 Schema 校验但未通过 Python 校验器 ({instance_path}):",
            file=sys.stderr,
        )
        for msg in python_errors:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(f"预注册文件通过 Schema 与 Python 校验器 ({instance_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
