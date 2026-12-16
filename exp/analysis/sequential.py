r"""精确群体序贯边界（递归数值积分 + Lan-DeMets α 花费）。

此前 ``extensions.compute_sequential_boundaries`` 用 **union bound**
标定序贯边界：把各次查看的越界概率之和凑到 alpha。union bound 忽略
了「各次查看的统计量高度相关」这一事实，标定出的边界系统性偏大，
检验功效低于必要水平。

本模块给出 **精确标定**：在 H0 下，信息分数 t_1<…<t_K 处的序贯
统计量 (Z_1,…,Z_K) 服从标准多元正态（canonical joint distribution），
Cov(Z_j, Z_k) = sqrt(t_j / t_k)（j ≤ k）。越界概率
P(∃k: |Z_k| > b_k) 用 Armitage–McPherson–Rowe 递归数值积分计算
（Gauss–Legendre 求积，确定性、无随机数），再反解边界使越界概率
恰好等于目标。支持两类设计：

- ``exact_shape_boundaries``：对形状函数（O'Brien-Fleming /
  Pocock / Wang-Tsiatis）做整体缩放，精确标定到 FWER = alpha；
- ``alpha_spending_boundaries``：Lan–DeMets α 花费函数
  （O'Brien-Fleming / Pocock），支持**任意**（严格递增、末次为 1）
  的信息分数——种子逐步加入时信息增量不必等分。

数值口径：

- 递归积分在每次查看的继续域 [-b_k, b_k] 上用固定阶
  Gauss–Legendre 求积，节点与权重由 ``numpy`` 确定；
- 边界求解用二分法（目标函数单调），相对容差 1e-10；
- 全部计算无随机数：同输入必得同输出（可复现性义务）。

边界约定沿用仓库既有口径：**双侧**检验，``critical_p = 2·sf(z)``，
alpha 是双侧总显著性水平。
"""

from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from exp.analysis._coerce import as_finite_float

SEQUENTIAL_BOUNDARY_SCHEMA = "smelt-isr/sequential-boundaries/v2"

#: 形状标定支持的边界形状（与 extensions 的旧口径一致）。
BOUNDARY_SHAPES = ("obrien_fleming", "pocock", "wang_tsiatis")

#: Lan–DeMets α 花费函数支持的族。
SPENDING_FUNCTIONS = ("obrien_fleming", "pocock")

_ALPHA = 0.05
_MIN_FRACTION_GAP = 1e-12
_DEFAULT_QUADRATURE_ORDER = 128
_BISECTION_ITERATIONS = 200
_MAX_BOUNDARY = 60.0
_MIN_BOUNDARY = 0.05

#: 相邻信息分数的最小间隔：过近时条件分布 σ→0，递归积分退化。
_FRACTION_COLLAPSE = 1e-9


def _normal_sf(z: float) -> float:
    """标准正态上尾概率 P(Z > z)。"""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _normal_quantile(probability: float) -> float:
    """标准正态分位数（二分法，与 extensions 同实现）。"""
    if not 0.0 < probability < 1.0:
        raise ValueError("分位数概率必须落在 (0, 1)")
    low = -40.0
    high = 40.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _normal_sf(middle) > probability:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _normal_pdf(x: np.ndarray) -> np.ndarray:
    """标准正态密度（向量化）。"""
    return np.exp(-0.5 * np.square(x)) / math.sqrt(2.0 * math.pi)


def normalize_information_fractions(
    information: int | float | Sequence[float],
) -> list[float]:
    """把「查看次数」或「信息分数序列」规整为严格递增、末次为 1 的序列。

    - 传 ``int``：等分信息分数 k/K（旧接口；种子逐步加入时的保守
      近似，向后兼容）；
    - 传序列：直接使用，但必须满足 0 < t_1 < … < t_K = 1。
    """
    if isinstance(information, Sequence) and not isinstance(information, (str, bytes)):
        fractions: list[float] = []
        for index, item in enumerate(information):
            fraction = as_finite_float(item)
            if fraction is None or not 0.0 < fraction <= 1.0:
                raise ValueError(
                    f"信息分数必须落在 (0, 1] 内：第 {index + 1} 次查看的值为 {item!r}"
                )
            fractions.append(fraction)
    else:
        try:
            looks = int(information)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("信息分数必须是整数查看次数或递增序列") from error
        if looks < 1:
            raise ValueError("序贯查看次数必须至少为 1")
        fractions = [float(index) / float(looks) for index in range(1, looks + 1)]
    for index in range(1, len(fractions)):
        if fractions[index] - fractions[index - 1] < _MIN_FRACTION_GAP:
            raise ValueError(
                f"信息分数必须严格递增（相邻间隔 ≥ {_MIN_FRACTION_GAP}）；收到 {fractions!r}"
            )
    if abs(fractions[-1] - 1.0) > 1e-9:
        raise ValueError(f"末次查看的信息分数必须为 1（完整信息）；收到 {fractions[-1]!r}")
    return fractions


def boundary_shape_values(fractions: Sequence[float], shape: str) -> list[float]:
    """未标定的边界形状值 f(t_k)（与 extensions._boundary_shape 同口径）。"""
    values: list[float] = []
    for fraction in fractions:
        if shape == "obrien_fleming":
            values.append(1.0 / math.sqrt(fraction))
        elif shape == "pocock":
            values.append(1.0)
        elif shape == "wang_tsiatis":
            values.append(math.pow(fraction, -0.25))
        else:
            raise ValueError(
                "未知序贯边界形状: " + repr(shape) + "，可用: " + " / ".join(BOUNDARY_SHAPES)
            )
    return values


def obrien_fleming_spending(t: float, alpha: float) -> float:
    """Lan–DeMets O'Brien-Fleming 双侧累计花费 α(t)。

    α(t) = 2 − 2·Φ(z_{α/2} / √t) = 2·sf(z_{α/2} / √t)；α(0)=0、
    α(1)=α，早期查看花费极少（边界极高），末期逼近未校正的 α。
    """
    if not 0.0 < t <= 1.0:
        raise ValueError("α 花费函数的定义域是 (0, 1]")
    z_alpha = _normal_quantile(alpha / 2.0)
    return min(alpha, max(0.0, 2.0 * _normal_sf(z_alpha / math.sqrt(t))))


def pocock_spending(t: float, alpha: float) -> float:
    """Lan–DeMets Pocock 双侧累计花费 α(t) = α·ln(1 + (e−1)·t)。"""
    if not 0.0 < t <= 1.0:
        raise ValueError("α 花费函数的定义域是 (0, 1]")
    return alpha * math.log(1.0 + (math.e - 1.0) * t)


def spending_function(name: str):
    """按名字取 α 花费函数。"""
    if name == "obrien_fleming":
        return obrien_fleming_spending
    if name == "pocock":
        return pocock_spending
    raise ValueError("未知 α 花费函数: " + repr(name) + "，可用: " + " / ".join(SPENDING_FUNCTIONS))


def _quadrature(bound: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    """[-bound, bound] 上的 Gauss–Legendre 节点与权重。"""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return bound * nodes, bound * weights


def _validate_bounds(bounds: Sequence[float | None]) -> list[float]:
    values: list[float] = []
    for index, item in enumerate(bounds):
        value = as_finite_float(item)
        if value is None or value <= 0.0:
            raise ValueError(f"临界 z 必须为正有限数（第 {index + 1} 次查看: {item!r}）")
        values.append(value)
    return values


def _recursion_trace(
    bounds: Sequence[float],
    fractions: Sequence[float],
    order: int,
) -> tuple[float, list[float]]:
    """递归积分：返回 (累计越界概率, 各次查看的边际越界概率)。

    第 1 次查看：Z_1 ~ N(0,1)，继续概率 = ∫_{-b_1}^{b_1} φ；
    第 k 次查看：给定前一次未越界，Z_k 的子密度由条件分布
    N(ρ·u, 1−ρ²)（ρ = sqrt(t_{k−1}/t_k)）经求积转移得到。
    各次查看的越界概率 = 前一继续概率 − 当前继续概率。
    """
    if len(bounds) != len(fractions):
        raise ValueError(f"边界数 {len(bounds)} 与信息分数个数 {len(fractions)} 不一致")
    exits: list[float] = []
    nodes_prev, weights_prev = _quadrature(bounds[0], order)
    density_prev = _normal_pdf(nodes_prev)
    continuation_prev = float(np.dot(weights_prev, density_prev))
    exits.append(max(0.0, 1.0 - continuation_prev))
    for index in range(1, len(bounds)):
        if fractions[index] - fractions[index - 1] < _FRACTION_COLLAPSE:
            raise ValueError("相邻信息分数过于接近，条件分布退化")
        rho = math.sqrt(fractions[index - 1] / fractions[index])
        sigma = math.sqrt(max(0.0, 1.0 - rho * rho))
        nodes, weights = _quadrature(bounds[index], order)
        transition = _normal_pdf((nodes[:, None] - rho * nodes_prev[None, :]) / sigma) / sigma
        density = transition @ (density_prev * weights_prev)
        continuation = float(np.dot(weights, density))
        exits.append(max(0.0, continuation_prev - continuation))
        continuation_prev = continuation
        nodes_prev, weights_prev, density_prev = nodes, weights, density
    total = 1.0 - continuation_prev
    return max(0.0, min(1.0, total)), exits


def crossing_probability(
    critical_z: Sequence[float],
    information_fractions: Sequence[float],
    *,
    order: int = _DEFAULT_QUADRATURE_ORDER,
) -> float:
    """双侧越界概率 P(∃k: |Z_k| > b_k)（递归数值积分，确定性）。"""
    fractions = normalize_information_fractions(information_fractions)
    bounds = _validate_bounds(critical_z)
    total, _ = _recursion_trace(bounds, fractions, order)
    return total


def exact_shape_boundaries(
    information: int | Sequence[float],
    alpha: float = _ALPHA,
    shape: str = "obrien_fleming",
    *,
    order: int = _DEFAULT_QUADRATURE_ORDER,
) -> list[dict[str, Any]]:
    """精确标定的形状边界：解缩放因子 c 使 P(∃|Z_k|>c·f(t_k)) = alpha。

    与 union bound 标定相比，精确标定利用了各次查看统计量的相关
    结构，边界更紧（末期更接近名义 alpha），在同样的 FWER 下恢复
    被 union bound 损失的功效。
    """
    try:
        alpha_value = float(alpha)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("序贯显著性水平必须是有限数值") from error
    if not math.isfinite(alpha_value) or not 0.0 < alpha_value < 1.0:
        raise ValueError("序贯显著性水平必须落在 (0, 1) 内")
    fractions = normalize_information_fractions(information)
    shape_values = boundary_shape_values(fractions, shape)

    def excess(scale: float) -> float:
        bounds = [scale * value for value in shape_values]
        total, _ = _recursion_trace(bounds, fractions, order)
        return total - alpha_value

    low, high = _MIN_BOUNDARY, _MAX_BOUNDARY
    if excess(low) <= 0.0:
        # 极小边界已使越界概率 ≤ alpha（理论上只发生在 alpha 极大时）。
        scale = low
    elif excess(high) >= 0.0:
        scale = high
    else:
        for _ in range(_BISECTION_ITERATIONS):
            middle = 0.5 * (low + high)
            if excess(middle) > 0.0:
                low = middle
            else:
                high = middle
            if high - low < 1e-10:
                break
        scale = 0.5 * (low + high)
    bounds = [scale * value for value in shape_values]
    _, exits = _recursion_trace(bounds, fractions, order)
    return _assemble_boundaries(
        bounds,
        fractions,
        exits,
        shape=shape,
        calibration="exact_group_sequential",
    )


def alpha_spending_boundaries(
    information: int | Sequence[float],
    alpha: float = _ALPHA,
    spending: str = "obrien_fleming",
    *,
    order: int = _DEFAULT_QUADRATURE_ORDER,
) -> list[dict[str, Any]]:
    """Lan–DeMets α 花费边界：支持任意严格递增的信息分数。

    逐次求解 b_k 使第 k 次查看的条件花费（在未越界前提下于第 k 次
    越界的概率）等于 α(t_k) − α(t_{k−1})；累计花费到末次查看恰好
    用完 alpha。数值上对累计花费目标做归一化，保证 α(t_K) = alpha。
    """
    try:
        alpha_value = float(alpha)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("序贯显著性水平必须是有限数值") from error
    if not math.isfinite(alpha_value) or not 0.0 < alpha_value < 1.0:
        raise ValueError("序贯显著性水平必须落在 (0, 1) 内")
    fractions = normalize_information_fractions(information)
    spending_fn = spending_function(spending)
    targets = [spending_fn(t, alpha_value) for t in fractions]
    if targets[-1] <= 0.0:
        raise ValueError("α 花费函数在末次查看的累计值必须为正")
    # 数值归一化：抵消浮点误差，保证末次累计花费 = alpha。
    targets = [target * alpha_value / targets[-1] for target in targets]

    bounds: list[float] = []
    exits: list[float] = []
    # 第一次查看没有前置条件：条件花费就是双侧边际越界概率。
    bound_0 = _normal_quantile(targets[0] / 2.0)
    nodes_prev, weights_prev = _quadrature(bound_0, order)
    density_prev = _normal_pdf(nodes_prev)
    continuation = float(np.dot(weights_prev, density_prev))
    exits.append(max(0.0, 1.0 - continuation))
    bounds.append(bound_0)
    for index in range(1, len(targets)):
        increment = targets[index] - targets[index - 1]
        if increment <= 0.0:
            raise ValueError("α 花费函数必须随信息分数递增")
        bound = _solve_spending_bound(
            nodes_prev,
            weights_prev,
            density_prev,
            fractions[index - 1],
            fractions[index],
            continuation,
            increment,
            order,
        )
        nodes_prev, weights_prev, density_prev, exit_probability, continuation = _advance_state(
            nodes_prev,
            weights_prev,
            density_prev,
            fractions[index - 1],
            fractions[index],
            bound,
            order,
            continuation,
        )
        exits.append(exit_probability)
        bounds.append(bound)
    return _assemble_boundaries(
        bounds,
        fractions,
        exits,
        shape=spending,
        calibration="alpha_spending",
    )


def _advance_state(
    nodes_prev: np.ndarray,
    weights_prev: np.ndarray,
    density_prev: np.ndarray,
    from_fraction: float,
    to_fraction: float,
    bound: float,
    order: int,
    continuation_prev: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """从第 k−1 次查看的状态推进到第 k 次（试探单步边界）。

    返回 (新节点, 新权重, 新子密度, 本次越界概率, 本次继续概率)。
    """
    rho = math.sqrt(from_fraction / to_fraction)
    sigma = math.sqrt(max(0.0, 1.0 - rho * rho))
    if sigma <= 0.0:
        raise ValueError("相邻信息分数过于接近，条件分布退化")
    nodes, weights = _quadrature(bound, order)
    transition = _normal_pdf((nodes[:, None] - rho * nodes_prev[None, :]) / sigma) / sigma
    density = transition @ (density_prev * weights_prev)
    continuation = float(np.dot(weights, density))
    exit_probability = max(0.0, continuation_prev - continuation)
    return nodes, weights, density, exit_probability, continuation


def _solve_spending_bound(
    nodes_prev: np.ndarray,
    weights_prev: np.ndarray,
    density_prev: np.ndarray,
    from_fraction: float,
    to_fraction: float,
    continuation_prev: float,
    increment: float,
    order: int,
) -> float:
    """解出本次查看的边界，使条件花费 = increment（二分法）。

    条件花费随边界单调递减，二分法必然收敛；相对容差 1e-10。
    """

    def excess(bound: float) -> float:
        _, _, _, exit_probability, _ = _advance_state(
            nodes_prev,
            weights_prev,
            density_prev,
            from_fraction,
            to_fraction,
            bound,
            order,
            continuation_prev,
        )
        return exit_probability - increment

    low, high = _MIN_BOUNDARY, _MAX_BOUNDARY
    if excess(low) <= 0.0:
        return low
    if excess(high) >= 0.0:
        return high
    for _ in range(_BISECTION_ITERATIONS):
        middle = 0.5 * (low + high)
        if excess(middle) > 0.0:
            low = middle
        else:
            high = middle
        if high - low < 1e-10 * max(1.0, high):
            break
    return 0.5 * (low + high)


def _assemble_boundaries(
    bounds: Sequence[float],
    fractions: Sequence[float],
    exits: Sequence[float],
    *,
    shape: str,
    calibration: str,
) -> list[dict[str, Any]]:
    """把边界值组装成与旧接口字段兼容的记录（新增字段只增不改）。

    ``shape`` 保留调用方传入的形状/花费族名（旧消费者会把它回传
    给 ``compute_sequential_boundaries``），标定方法写入新字段
    ``calibration``。
    """
    boundaries: list[dict[str, Any]] = []
    cumulative = 0.0
    for index, (bound, fraction) in enumerate(zip(bounds, fractions, strict=True)):
        cumulative += float(exits[index])
        critical_p = 2.0 * _normal_sf(bound)
        boundaries.append(
            {
                "look": index + 1,
                "information_fraction": fraction,
                "critical_z": bound,
                "critical_p": critical_p,
                "efficacy_z": bound,
                "efficacy_p": critical_p,
                "futility_z": None,
                "shape": shape,
                "calibration": calibration,
                "cumulative_alpha": min(1.0, cumulative),
                "incremental_alpha": float(exits[index]),
            }
        )
    return boundaries
