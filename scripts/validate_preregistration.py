#!/usr/bin/env python3
"""验证预注册 JSON 文件是否符合 `schemas/preregistration.v1.json` Schema。

用法：
    python scripts/validate_preregistration.py preregistration.json [schema]

默认 schema 为 `schemas/preregistration.v1.json`。
验证通过退出码 0，失败退出码 1 并打印错误详情。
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


DEFAULT_SCHEMA = Path(__file__).resolve().parent.parent / "schemas" / "preregistration.v1.json"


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

    print(f"预注册文件通过 Schema 校验 ({instance_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
