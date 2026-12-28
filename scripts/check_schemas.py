#!/usr/bin/env python3
"""验证 `schemas/` 下全部 JSON Schema 文件自身的有效性。

用法：
    python scripts/check_schemas.py [schemas_dir]

默认扫描仓库根目录下的 `schemas/`。对每个 `*.json` 文件：
1. 解析为有效 JSON；
2. 用 `jsonschema.Draft7Validator.check_schema()` 确认其自身是合法的 JSON Schema（Draft-07）；
3. 校验 `$id` 全局唯一；
4. 校验必需字段（`$schema`、`$id`、`title`、`type`）存在且 `$schema`/`$id`/`title` 非空。

验证通过退出码 0，失败（含目录中没有任何 schema 文件）退出码 1 并打印错误详情。
不依赖网络，仅本地校验；不修改任何文件。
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

REQUIRED_TOP_KEYS = ("$schema", "$id", "title", "type")
SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schemas"


def load_json(path: Path) -> object:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def check_one(path: Path, seen_ids: dict[str, Path]) -> list[str]:
    """返回单个 schema 文件的校验错误消息列表，空列表表示通过。"""
    messages: list[str] = []
    try:
        schema = load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{path}:  JSON 解析失败: {exc}"]

    if not isinstance(schema, dict):
        return [f"{path}:  顶层不是 JSON 对象"]

    # 1. 必需顶层字段
    messages.extend(
        f"{path}:  缺少必需字段 {key!r}" for key in REQUIRED_TOP_KEYS if key not in schema
    )
    messages.extend(
        f"{path}:  必需字段 {key!r} 必须是非空字符串"
        for key in ("$schema", "$id", "title")
        if key in schema and (not isinstance(schema[key], str) or not schema[key].strip())
    )

    # 2. $id 唯一性
    sid = schema.get("$id")
    if isinstance(sid, str) and sid:
        if sid in seen_ids:
            messages.append(f"{path}:  $id {sid!r} 与 {seen_ids[sid]} 重复")
        else:
            seen_ids[sid] = path

    # 3. Draft-07 自身合法性
    try:
        jsonschema.Draft7Validator.check_schema(schema)
    except jsonschema.SchemaError as exc:
        # jsonschema 的 SchemaError.message 可能很长，取第一行
        first_line = str(exc).splitlines()[0] if str(exc) else "schema 错误"
        messages.append(f"{path}:  Draft-07 schema 不合法: {first_line}")

    return messages


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    schema_dir = Path(argv[0]) if argv else SCHEMA_DIR

    if not schema_dir.is_dir():
        print(f"错误: 目录不存在: {schema_dir}", file=sys.stderr)
        return 2

    json_files = sorted(schema_dir.glob("*.json"))
    if not json_files:
        # 一个 schema 都没校验就返回 0 会让 check-schemas 门静默失效；
        # 目录为空/路径写错必须作为校验失败暴露出来。
        print(f"错误: {schema_dir} 下未发现 *.json 文件，无 schema 可校验", file=sys.stderr)
        return 1

    seen_ids: dict[str, Path] = {}
    all_errors: list[str] = []
    for path in json_files:
        all_errors.extend(check_one(path, seen_ids))

    if all_errors:
        print(f"schemas/ 校验发现以下问题（{len(all_errors)} 处）：", file=sys.stderr)
        for msg in all_errors:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(f"schemas/ 下全部 {len(json_files)} 个 JSON Schema 文件通过校验")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
