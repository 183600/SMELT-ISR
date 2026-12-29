"""结果分析扩展共用的宽松取值助手。

``comparison_analysis.json`` 里的嵌套字段是「外部数据」：旧版本、
手工编辑或上游缺字段都可能给出 ``None``、标量或非序列值。各维度
审计与渲染函数统一先经过这里的窄化助手，把「取不到/类型不对」
折叠成空容器或 ``None``，避免在每个调用点重复写 isinstance 分支。
"""

from collections.abc import Mapping, Sequence
import math
from typing import Any


def as_mapping(value: object) -> Mapping[str, Any]:
    """非 Mapping 输入（含 None）折叠成空映射。"""
    return value if isinstance(value, Mapping) else {}


def as_sequence(value: object) -> Sequence[Any]:
    """非 list/tuple 输入（含 None）折叠成空序列。"""
    if isinstance(value, (list, tuple)):
        return value
    return ()


def as_finite_float(value: object) -> float | None:
    """布尔/非数值/非有限浮点一律返回 None，其余转 float。

    合法 JSON 允许任意精度整数；``10**400`` 这类超出 float 表示
    范围的整数会让 ``float()`` 抛 ``OverflowError``。外部报告里单个
    损坏记录不能让整份分析崩溃，因此与 ``_helpers._finite_float``
    同口径地把溢出折叠成缺失。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def count_labels(counts: dict[str, int], label: object) -> None:
    """把一个标签的计数加一：标签统一转 ``str``，首次出现从 0 起算。

    各分析维度的 ``verdict_counts`` 与分布计数共用这一口径
    （键统一字符串化、缺键按 0 起算）；集中定义一次，避免每个
    模块各写一份行为相同、写法各异的计数循环。
    """
    key = str(label)
    counts[key] = counts.get(key, 0) + 1
