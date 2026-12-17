#!/usr/bin/env python3
"""核对预注册 JSON Schema 与 Python 预注册校验器的一致性。

用法：
    python scripts/check_preregistration_consistency.py [schema.json] [example.json]

默认 schema 为 `schemas/preregistration.v1.json`，示例为
`preregistration.example.json`。

一致性通过退出码 0；发现漂移退出码 1 并逐条打印漂移说明；缺少
`jsonschema` 依赖退出码 2（该依赖是 schema 质量门的前提，不能静默跳过）。
不修改任何文件。
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

try:
    import jsonschema  # noqa: F401
except ImportError:  # pragma: no cover - 依赖缺失时给出清晰提示
    print(
        "错误: 未安装 jsonschema，请先 `pip install -e \".[dev]\"`"
        "（schema 一致性门依赖它）",
        file=sys.stderr,
    )
    sys.exit(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp.analysis.preregistration_schema_consistency import (  # noqa: E402
    preregistration_schema_consistency_errors,
)

DEFAULT_SCHEMA = REPO_ROOT / "schemas" / "preregistration.v1.json"
DEFAULT_EXAMPLE = REPO_ROOT / "preregistration.example.json"


def load_json(path: Path) -> object:
    """读取 JSON 文件（失败时抛出带路径的异常）。"""
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main(argv: list[str] | None = None) -> int:
    """执行一致性核对，返回进程退出码。"""
    argv = sys.argv[1:] if argv is None else argv
    schema_path = Path(argv[0]) if len(argv) > 0 else DEFAULT_SCHEMA
    example_path = Path(argv[1]) if len(argv) > 1 else DEFAULT_EXAMPLE

    try:
        schema = load_json(schema_path)
        example = load_json(example_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"错误: 读取失败 ({exc})", file=sys.stderr)
        return 2

    if not isinstance(schema, dict) or not isinstance(example, dict):
        print("错误: schema 与示例文件都必须是 JSON 对象", file=sys.stderr)
        return 2

    errors = preregistration_schema_consistency_errors(schema, example)
    if errors:
        print(
            f"预注册 Schema 与 Python 校验器不一致 ({len(errors)} 处):",
            file=sys.stderr,
        )
        for message in errors:
            print(f"  - {message}", file=sys.stderr)
        return 1

    print(
        "预注册 Schema 与 Python 校验器一致"
        f"（{schema_path} ↔ {example_path}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
