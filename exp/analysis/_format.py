"""结果分析扩展共用的有限数值格式化助手。

各分析维度的终端渲染都要把「可能缺失/损坏的数值」格式化成表格
文本：取不到有效浮点时统一返回 ``"NA"``，让单条坏记录不至于
中断整份报告。口径在此集中定义一次，避免每个分析模块各写一份
行为相同、名字不同的私有助手（历史上曾有 ``_format`` /
``_format_number`` 两套同义实现并存）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from exp.analysis._coerce import as_finite_float

if TYPE_CHECKING:
    from collections.abc import Mapping


def format_finite(value: object, spec: str = ".4g", scale: float = 1.0) -> str:
    """把有限数值格式化成展示文本；取不到有效浮点时返回 ``"NA"``。

    ``scale`` 在格式化之前应用（例如把 0~1 的比例先乘 100 再配
    百分比规格），``spec`` 原样传给 :func:`format`。
    """
    number = as_finite_float(value)
    if number is None:
        return "NA"
    return format(number * scale, spec)


def format_count_pairs(counts: Mapping[str, int]) -> str:
    """把 ``{标签: 计数}`` 映射渲染成按键排序的 ``"k=v, k=v"`` 文本。

    各分析维度的裁决分布、证据分布等计数汇总共用这一排版口径。
    """
    return ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
