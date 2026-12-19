#!/usr/bin/env python3
"""验证分析预登记 JSON 文件的结构与取值域。

用法：
    python scripts/validate_analysis_preregistration.py <analysis_preregistration.json>

分析预登记在训练/分析前独立固定“分析侧”的选择点（判定指标、
两两对比、子组、判定规则），与训练预注册（data/model/seed/主指标）
分离，防止看到结果后再挑指标/对比/窗口（p-hacking）。

验证通过退出码 0，失败退出码 1 并打印错误详情。
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REQUIRED_TOP_KEYS = (
    "planned_metrics",
    "planned_contrasts",
    "decision_rule",
)

OPTIONAL_TOP_KEYS = (
    "planned_subgroups",
    "notes",
    "metadata",
)

_CONTRAST_PAIR_SIZE = 2


def load_json(path: Path) -> object:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _nonempty_unique_strings(
    values: object, field: str
) -> str | None:
    if not isinstance(values, list) or not values:
        return f"{field} 必须是非空列表"
    if not all(isinstance(v, str) and v for v in values):
        return f"{field} 的每项必须是非空字符串"
    if len(set(values)) != len(values):
        return f"{field} 存在重复项"
    return None


def _contrast_pairs(
    values: object, field: str
) -> str | None:
    if not isinstance(values, list) or not values:
        return f"{field} 必须是非空的 [arm_a, arm_b] 列表"
    seen: set[tuple[str, str]] = set()
    for index, pair in enumerate(values):
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != _CONTRAST_PAIR_SIZE
            or not all(isinstance(a, str) and a for a in pair)
        ):
            return (
                f"{field}[{index}] 必须是长度为 {_CONTRAST_PAIR_SIZE} "
                "的非空字符串列表"
            )
        first, second = str(pair[0]), str(pair[1])
        if first == second:
            return (
                f"{field}[{index}] 的两臂相同（{first}）："
                "自比较没有信息量"
            )
        canonical = (first, second) if first < second else (second, first)
        if canonical in seen:
            return f"{field} 存在重复对比: {first} vs {second}"
        seen.add(canonical)
    return None


def validate(instance_path: Path) -> list[str]:
    """返回校验错误消息列表，空列表表示通过。"""
    errors: list[str] = []
    try:
        instance = load_json(instance_path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"实例加载失败 ({instance_path}): {exc}"]

    if not isinstance(instance, dict):
        return ["分析预登记必须是 JSON 对象"]

    missing = [key for key in REQUIRED_TOP_KEYS if key not in instance]
    if missing:
        errors.append("缺少必需字段: " + ", ".join(missing))

    unknown = sorted(
        set(instance)
        - set(REQUIRED_TOP_KEYS)
        - set(OPTIONAL_TOP_KEYS)
    )
    if unknown:
        errors.append(
            "含未知字段（拼写错误会让协议静默失效）: "
            + ", ".join(unknown)
        )

    metrics_error = _nonempty_unique_strings(
        instance.get("planned_metrics"), "planned_metrics"
    )
    if metrics_error is not None:
        errors.append(metrics_error)

    contrasts_error = _contrast_pairs(
        instance.get("planned_contrasts"), "planned_contrasts"
    )
    if contrasts_error is not None:
        errors.append(contrasts_error)

    decision_rule = instance.get("decision_rule")
    if not isinstance(decision_rule, str) or not decision_rule.strip():
        errors.append(
            "decision_rule 必须是非空字符串（判定规则："
            "如何按指标与对比得出结论）"
        )

    planned_subgroups = instance.get("planned_subgroups")
    if planned_subgroups is not None:
        subgroups_error = _nonempty_unique_strings(
            planned_subgroups, "planned_subgroups"
        )
        if subgroups_error is not None:
            errors.append(subgroups_error)

    notes = instance.get("notes")
    if notes is not None and not isinstance(notes, str):
        errors.append("notes 必须是字符串")

    metadata = instance.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        errors.append("metadata 必须是对象")

    return errors


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(
            "用法: python scripts/validate_analysis_preregistration.py "
            "<analysis_preregistration.json>",
            file=sys.stderr,
        )
        return 2
    instance_path = Path(argv[0])
    messages = validate(instance_path)
    if messages:
        print("分析预登记校验失败:", file=sys.stderr)
        for msg in messages:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print(f"分析预登记通过校验 ({instance_path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
