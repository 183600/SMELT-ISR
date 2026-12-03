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
    """布尔/非数值/非有限浮点一律返回 None，其余转 float。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None
