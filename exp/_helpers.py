"""SMELT-ISR 共享数值/因子辅助函数的唯一实现。

这些函数被聚合、统计、诊断、消融覆盖等多个 part 共用。过去每个
part 各自抄了一份实现，注释与细节逐渐漂移；本模块把它们收敛到
一处，各 part 通过 ``from ._helpers import ...`` 复用。

约束（改动时必须保持）：

* 纯函数、无副作用、不读取全局配置；
* 数值口径与历史实现逐位一致（正常量级走原公式，只有溢出/下溢
  时才回退到缩放计算），因此报告里的历史数字不会因为收敛而变化；
* 不可用/损坏的输入统一返回 ``None``（或 0.0），让调用方走
  「缺数据」分支而不是让整份报告崩溃。
"""

from __future__ import annotations

import math

# 样本标准差至少需要的观测数（ddof=1 的自由度要求）。
_MIN_SAMPLE_SIZE = 2


def _finite_float(value: object) -> float | None:
    """把数值/布尔以外的有限数值转成 float，否则返回 None。"""
    if isinstance(value, bool):
        return None
    # numpy 布尔标量不是 Python bool 子类，但也不应作为数值处理
    if type(value).__module__ == 'numpy' and type(value).__name__ == 'bool':
        return None
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        # JSON 允许任意大整数；float(10**400) 会溢出。分析
        # 管线应把这种值当作不可用，而不是让整份报告崩溃。
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _finite_values(values: list[float]) -> list[float] | None:
    """把数值列表统一转成有限 float；任一值不可用则返回 None。

    报告/分析函数会读取手工修复或旧版本写下的 JSON，其中可能
    含超过 float 范围的整数。集中在这里转换，避免 ``sum`` 的
    真除法或 ``float()`` 在单个坏值上让整份报告崩溃。
    """
    numeric: list[float] = []
    for value in values:
        number = _finite_float(value)
        if number is None:
            return None
        numeric.append(number)
    return numeric


def _mean(values: list[float]) -> float | None:
    """有限数值的算术平均；用缩放求和避免大数值溢出。"""
    numeric = _finite_values(values)
    if not numeric:
        return None
    # 正常量级走原公式，保持历史结果的逐位一致性；只有直接
    # 求和溢出/非有限时才退回缩放计算。
    direct = sum(numeric) / max(len(numeric), 1)
    if math.isfinite(direct):
        return direct
    scale = max(abs(value) for value in numeric)
    if scale == 0.0:
        return 0.0
    total = math.fsum(value / scale for value in numeric)
    result = (total / max(len(numeric), 1)) * scale
    return result if math.isfinite(result) else None


def _sample_std(values: list[float]) -> float | None:  # noqa: PLR0911
    """样本标准差（ddof=1）；少于 2 个观测或结果超出 float 范围时
    返回 None。

    正常量级先用原公式（保持历史结果一致）；平方溢出时再按
    最大绝对值缩放计算，避免 ``(value - mean) ** 2`` 抛
    OverflowError。
    """
    numeric = _finite_values(values)
    if numeric is None or len(numeric) < _MIN_SAMPLE_SIZE:
        return None
    try:
        mean = (sum(numeric) / max(len(numeric), 1)) if numeric else float("nan")
        variance = sum(
            (value - mean) ** 2 for value in numeric
        ) / (len(numeric) - 1)
        direct = math.sqrt(max(0.0, variance))
    except OverflowError:
        direct = None
    # direct == 0 只有在观测完全相等时才是真零标准差：极小但
    # 非零的差值在平方时会下溢为 0，必须同样回退到缩放计算，
    # 否则 1e-200 量级的种子间波动会被报告成零方差。
    if (
        direct is not None
        and math.isfinite(direct)
        and (
            direct > 0.0
            or all(value == numeric[0] for value in numeric)
        )
    ):
        return direct

    scale = max(abs(value) for value in numeric)
    if scale == 0.0:
        return 0.0
    normalized = [value / scale for value in numeric]
    mean = (math.fsum(normalized) / max(len(normalized), 1)) if normalized else float("nan")
    variance = math.fsum(
        (value - mean) ** 2 for value in normalized
    ) / (len(normalized) - 1)
    if not math.isfinite(variance) or variance < 0.0:
        return None
    result = math.sqrt(max(0.0, variance)) * scale
    if math.isfinite(result):
        return result
    # 所有缩放方案都失败，回退到一个保守的估计：
    # 用观测范围的一半作为区间尺度的保守替代。
    n = len(numeric)
    if n >= _MIN_SAMPLE_SIZE:
        conservative = (max(numeric) - min(numeric)) / (2.0 * math.sqrt(max(n - 1, 1)))
        if math.isfinite(conservative):
            return conservative
        return None
    return None


def _stable_factor_key(value):  # noqa: PLR0911
    """把因子值转换成可哈希、可比较的稳定表示。

    正常因子值来自 JSON（标量、列表、字典），但旧配置/手工
    编辑的计划可能混入 set 或其它不可哈希对象。后者若原样
    返回，会让 ``planned_comparisons_for_plan`` 等把稳定键
    放进 set/dict 的地方抛 TypeError；这里统一降级为可哈希
    且确定性的表示。
    """
    if isinstance(value, (list, tuple)):
        return tuple(_stable_factor_key(item) for item in value)
    if isinstance(value, (set, frozenset)):
        # set 本身无序；排序后再转 tuple，保证同一集合在不同
        # 进程/插入顺序下得到同一个因子键。
        return (
            "set",
            tuple(
                sorted(
                    (_stable_factor_key(item) for item in value),
                    key=repr,
                )
            ),
        )
    if isinstance(value, dict):
        # 键可能是损坏记录里的混合类型；按 repr 排序而不是让
        # Python 直接比较 int/str 而抛 TypeError。
        return tuple(
            sorted(
                (
                    (key, _stable_factor_key(item))
                    for key, item in value.items()
                ),
                key=lambda pair: repr(pair[0]),
            )
        )
    if isinstance(value, bool):
        return ("bool", value)
    # numpy 整数标量（np.int8, np.int64 等）不是 Python int 子类，
    # 但语义上是整数；统一归一化为 ("number", int(value))。
    if type(value).__module__ == 'numpy' and type(value).__name__.startswith('int'):
        return ("number", int(value))
    # numpy 无符号整数标量（np.uint8, np.uint64 等）。
    if type(value).__module__ == 'numpy' and type(value).__name__.startswith('uint'):
        return ("number", int(value))
    if isinstance(value, int):
        # 保留整数本身而不是转成 float：2**53 以上的相邻整数
        # 转 float 后会折成同一个值，两个不同的因子水平会被
        # 静默合并到同一实验单元（或同一种子被当成伪重复）。
        return ("number", value)
    # numpy 浮点标量（np.float16, np.float32, np.float64 等）。
    # np.float64 是 Python float 子类，会被下面的 isinstance(float) 捕获；
    # 其它精度不是，需显式归一化。
    if type(value).__module__ == 'numpy' and type(value).__name__.startswith('float'):
        fval = float(value)
        if math.isfinite(fval) and fval.is_integer():
            return ("number", int(fval))
        if math.isnan(fval):
            return ("nonfinite", "nan")
        if not math.isfinite(fval):
            return ("nonfinite", "inf" if fval > 0 else "-inf")
        return ("number", fval)
    if isinstance(value, float):
        # 整数值的 float 与同值 int 必须仍属于同一个因子水平；
        # 转成精确整数可同时保留 int/float 等价性与大整数精度。
        if math.isfinite(value) and value.is_integer():
            return ("number", int(value))
        if math.isnan(value):
            # float('nan') != float('nan') 且不同对象的 hash 不同；
            # 原样返回会让同一损坏/手工配置里的 NaN 因子水平被
            # 拆成多个不可复现的桶。所有 NaN 统一成稳定的哨兵。
            return ("nonfinite", "nan")
        if not math.isfinite(value):
            # float('inf') / float('-inf') 同样需要稳定表示，
            # 避免不同对象的 hash 不同导致同一因子水平被拆分。
            return ("nonfinite", "inf" if value > 0 else "-inf")
        return ("number", value)
    # numpy 布尔标量（np.bool_）。
    if type(value).__module__ == 'numpy' and type(value).__name__ == 'bool':
        return ("bool", bool(value))
    try:
        hash(value)
    except TypeError:
        # 自定义不可哈希对象无法保留身份；使用稳定表示作为
        # 兜底，至少不让整份计划/报告崩溃。
        return ("unhashable", repr(value))
    return ("value", value)


def _row_factor_value(
    row: dict[str, object],
    key: str,
):
    """读取因子值：优先行级字段（mode/k1/k2/seed/...），
    回退到受控变量协议（lr/batch_size/...）。
    """
    if key in row:
        return row.get(key)

    protocol = row.get("protocol") or {}
    if isinstance(protocol, dict):
        return protocol.get(key)

    return None


def _format_factor_value(value) -> str:
    """把因子值格式化成表格里的一格文本。"""
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)
