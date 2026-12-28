"""曲线表型聚类：DTW 距离 + 层次聚类识别收敛模式
（ANALYSIS_IMPROVEMENTS.md §2.3）。

``val_loss_curve_mean_to_common_step`` 这类时均指标会把「早快晚
慢」与「晚快早慢」的轨迹折叠成同一个数；单个运行的曲线又可能
只是种子噪声。本模块把每个运行逐周期验证的损失曲线重采样到
公共进度网格上，按**形状**（逐曲线 z 归一化，剔除绝对水平差异）
计算动态时间规整（DTW）距离，再用平均连接层次聚类识别典型收敛
表型，并给出每个表型的代表性中位数轨迹与逐臂（模式）构成。

方法学定位：

- **描述性稳健性展示**：不进入 Holm 家族、不产生 p 值、不改变
  任何显著性/等价性判定；
- 回答的问题是「同臂种子是否收敛路径一致、两臂差异是否其实
  是收敛时机差异」——当同一模式（臂）的种子散落在不同表型时，
  final / 共同步数差异可能混入收敛时机差异，应结合逐种子配对
  差值解读；
- 形状归一化剔除了绝对损失水平：表型聚类与「哪个臂更好」是
  两个正交的问题，后者仍以预注册主口径为准。

全部计算是确定性的（无随机重采样），同输入永远得到同一聚类。
本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，ruff 与 mypy 都会检查这里的代码。
"""

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence, count_labels
from exp.analysis._format import format_finite as _format
from exp.part_020_curve_metrics import _val_step_curve_points

CURVE_PHENOTYPE_SCHEMA = "smelt-isr/curve-phenotype/v1"

# 网格与距离参数的合法范围。
_MIN_GRID_POINTS = 8
_MAX_GRID_POINTS = 512
_MIN_CUT_FRACTION = 1e-6
_MAX_CUT_FRACTION = 1.0
_MIN_BAND_FRACTION = 1e-6
_MAX_BAND_FRACTION = 0.5

# 曲线少于该数量的验证点时没有可判读的形状。
_MIN_CURVE_POINTS = 3

# z 归一化时低于该标准差的曲线视为常数（无形状信息）。
_ZSCALE_EPS = 1e-12

# 表型标签的形状判据：总下降量在中点前完成的比例。
_EARLY_DROP_SHARE = 0.6
_LATE_DROP_SHARE = 0.4

# 振荡表型判据：一阶差分符号变化次数占网格比例。
_OSCILLATION_SHARE = 0.15


def validate_curve_phenotype_options(
    *,
    grid_points: int,
    cut_fraction: float,
    band_fraction: float,
) -> None:
    """校验 ``--curve-phenotype-*`` 选项；违规抛 ``ValueError``。"""
    if not _MIN_GRID_POINTS <= int(grid_points) <= _MAX_GRID_POINTS:
        raise ValueError(
            f"--curve-phenotype-grid 必须落在 "
            f"[{_MIN_GRID_POINTS}, {_MAX_GRID_POINTS}]（当前 "
            f"{grid_points}）"
        )
    if not _MIN_CUT_FRACTION <= float(cut_fraction) <= _MAX_CUT_FRACTION:
        raise ValueError(
            f"--curve-phenotype-threshold 必须落在 "
            f"({_MIN_CUT_FRACTION}, {_MAX_CUT_FRACTION}]（当前 "
            f"{cut_fraction}）"
        )
    if not _MIN_BAND_FRACTION <= float(band_fraction) <= _MAX_BAND_FRACTION:
        raise ValueError(
            f"--curve-phenotype-band 必须落在 "
            f"({_MIN_BAND_FRACTION}, {_MAX_BAND_FRACTION}]（当前 "
            f"{band_fraction}）"
        )


def _resample(
    points: Sequence[tuple[float, float]],
    grid_points: int,
) -> list[float]:
    """把 (step, value) 曲线线性重采样到 [0, 1] 公共进度网格。"""
    steps = [step for step, _ in points]
    values = [value for _, value in points]
    step_min = steps[0]
    span = steps[-1] - step_min
    grid: list[float] = []
    target_index = 0
    targets = [index / (grid_points - 1) for index in range(grid_points)]
    for target in targets:
        position = step_min + target * span
        while target_index + 1 < len(steps) - 1 and steps[target_index + 1] < position:
            target_index += 1
        if position <= steps[0]:
            grid.append(values[0])
            continue
        if position >= steps[-1]:
            grid.append(values[-1])
            continue
        while steps[target_index + 1] < position:
            target_index += 1
        left_step = steps[target_index]
        right_step = steps[target_index + 1]
        if right_step <= left_step:
            grid.append(values[target_index])
            continue
        weight = (position - left_step) / (right_step - left_step)
        grid.append(
            values[target_index] + weight * (values[target_index + 1] - values[target_index])
        )
    return grid


def _z_normalize(values: Sequence[float]) -> list[float] | None:
    """逐曲线 z 归一化；常数曲线返回 ``None``（无形状信息）。"""
    count = len(values)
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count
    sd = math.sqrt(variance)
    if sd < _ZSCALE_EPS:
        return None
    return [(value - mean) / sd for value in values]


def _dtw_distance(
    a: Sequence[float],
    b: Sequence[float],
    window: int,
) -> float:
    """带 Sakoe-Chiba 带的 DTW 距离（|i-j| ≤ window）。"""
    n = len(a)
    m = len(b)
    infinity = math.inf
    previous = [infinity] * (m + 1)
    current = [infinity] * (m + 1)
    previous[0] = 0.0
    for i in range(1, n + 1):
        current[0] = infinity
        lower = max(1, i - window)
        upper = min(m, i + window)
        for j in range(1, m + 1):
            if j < lower or j > upper:
                current[j] = infinity
                continue
            cost = abs(a[i - 1] - b[j - 1])
            current[j] = cost + min(
                previous[j],
                current[j - 1],
                previous[j - 1],
            )
        previous, current = current, previous
    distance = previous[m]
    return distance if math.isfinite(distance) else infinity


def _average_linkage_cut(
    distance_matrix: Sequence[Sequence[float]],
    cut_height: float,
) -> list[list[int]]:
    """平均连接层次聚类的阈值切割（确定性）。

    每轮合并「平均连接距离最小」的簇对；距离相同时按扫描顺序
    取最前一对，同输入永远得到同一结果。平均连接满足
    reducibility：合并高度单调不减，因此第一次超过 ``cut_height``
    的合并之后全部不并入。
    """
    count = len(distance_matrix)
    clusters: list[list[int]] = [[index] for index in range(count)]

    def linkage(left: Sequence[int], right: Sequence[int]) -> float:
        total = 0.0
        for i in left:
            for j in right:
                total += distance_matrix[i][j]
        return total / (len(left) * len(right))

    while len(clusters) > 1:
        best_pair: tuple[int, int] | None = None
        best_distance = math.inf
        for left in range(len(clusters)):
            for right in range(left + 1, len(clusters)):
                distance = linkage(clusters[left], clusters[right])
                if distance < best_distance:
                    best_distance = distance
                    best_pair = (left, right)
        if best_pair is None or best_distance > cut_height:
            break
        left, right = best_pair
        merged = sorted(clusters[left] + clusters[right])
        del clusters[right]
        del clusters[left]
        clusters.append(merged)
        clusters.sort(key=lambda members: members[0])
    return clusters


def _average_linkage_max_height(distance_matrix: Sequence[Sequence[float]]) -> float:
    """平均连接层次聚类的最大合并高度（最后一次合并的高度）。

    切割比例必须作用在合并树的高度上，而不是原始距离矩阵的最大
    成对距离。两类距离在存在离群曲线时可以相差很大：用最大成对
    距离作分母会把切割高度抬到整棵合并树之上，用户调高阈值时期
    望得到的划分变化会被静默吞掉。这里按与 ``_average_linkage_cut``
    完全相同的平均连接定义复算完整合并过程；平均连接满足
    reducibility，合并高度单调不减，因此最后一次合并的高度也是
    最大合并高度。
    """
    count = len(distance_matrix)
    if count <= 1:
        return 0.0
    clusters: list[list[int]] = [[index] for index in range(count)]
    max_height = 0.0

    def linkage(left: Sequence[int], right: Sequence[int]) -> float:
        total = 0.0
        for i in left:
            for j in right:
                total += distance_matrix[i][j]
        return total / (len(left) * len(right))

    while len(clusters) > 1:
        best_pair: tuple[int, int] | None = None
        best_distance = math.inf
        for left in range(len(clusters)):
            for right in range(left + 1, len(clusters)):
                distance = linkage(clusters[left], clusters[right])
                if distance < best_distance:
                    best_distance = distance
                    best_pair = (left, right)
        if best_pair is None:
            break
        max_height = max(max_height, best_distance)
        left, right = best_pair
        merged = sorted(clusters[left] + clusters[right])
        del clusters[right]
        del clusters[left]
        clusters.append(merged)
        clusters.sort(key=lambda members: members[0])
    return max_height


def _median_curve(members: Sequence[Sequence[float]]) -> list[float]:
    """逐点中位数轨迹（表型的代表曲线）。"""
    if not members:
        return []
    width = min(len(curve) for curve in members)
    median: list[float] = []
    for index in range(width):
        column = sorted(curve[index] for curve in members)
        middle = len(column) // 2
        if len(column) % 2 == 1:
            median.append(column[middle])
        else:
            median.append((column[middle - 1] + column[middle]) / 2.0)
    return median


def _shape_descriptor(curve: Sequence[float]) -> dict[str, Any]:
    """从 z 归一化代表轨迹提取形状描述（早降/晚降/渐进/振荡）。"""
    n = len(curve)
    if n < _MIN_CURVE_POINTS:
        return {"label": "unavailable", "early_drop_share": None, "sign_changes": 0}
    peak = max(curve)
    trough = min(curve)
    total_drop = peak - trough
    midpoint = n // 2
    if total_drop > _ZSCALE_EPS:
        value_at_mid = min(curve[: midpoint + 1])  # 中点前达到的最低点
        early_share = (peak - value_at_mid) / total_drop
        early_share = min(max(early_share, 0.0), 1.0)
    else:
        early_share = 0.5
    sign_changes = 0
    previous_direction = 0
    for index in range(1, n):
        difference = curve[index] - curve[index - 1]
        direction = 0
        if difference > _ZSCALE_EPS:
            direction = 1
        elif difference < -_ZSCALE_EPS:
            direction = -1
        if direction != 0:
            if previous_direction not in (0, direction):
                sign_changes += 1
            previous_direction = direction
    oscillatory = sign_changes >= max(2, int(_OSCILLATION_SHARE * n))
    if early_share >= _EARLY_DROP_SHARE:
        label = "early_drop"
    elif early_share <= _LATE_DROP_SHARE:
        label = "late_drop"
    else:
        label = "gradual"
    if oscillatory:
        label += "_oscillatory"
    # 基于 early_share 的二级细分（可选）：
    # early_drop_share 是总降幅在中点前完成的比例，接近 1 → 极早降；
    # 接近 0 → 极晚降；中间 → 中等（与主标签 early_drop/late_drop
    # 的判据同向）
    if early_share is not None:
        if early_share > 0.8:
            early_category = "very_early"
        elif early_share > 0.6:
            early_category = "early"
        elif early_share < 0.2:
            early_category = "very_late"
        elif early_share < 0.4:
            early_category = "late"
        else:
            early_category = "medium"
    else:
        early_category = "unknown"
    return {
        "label": label,
        "early_drop_share": early_share,
        "early_category": early_category,
        "sign_changes": sign_changes,
    }


# 参与聚类的曲线至少要有两条：单条曲线没有「表型间差异」可言。
MIN_CURVES: int = 2

# 最少要有多少个收敛表型桶才值得报告「种子散落」提示
MIN_BUCKETS: int = 2


def run_curve_phenotype_analysis(  # noqa: PLR0915
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str = "val_loss",
    grid_points: int = 64,
    cut_fraction: float = 0.5,
    band_fraction: float = 0.1,
) -> dict[str, Any]:
    """对参与对比的运行做损失曲线表型聚类。

    单一编排入口：分支/语句数来自固定的分析步骤序列（读取 →
    重采样 → DTW → 聚类 → 切割 → 组装报告），拆分会打散这一
    带顺序的处理流程，故对复杂度告警整体豁免（见 def 行 noqa）。

    ``rows`` 是 ``compare_runs`` 输出的行（需要 ``run`` 与 ``path``
    字段）；曲线从各运行 ``metrics.jsonl`` 的周期验证记录读取
    （``metric`` 默认 ``val_loss``）。重采样到 ``grid_points`` 点的
    公共进度网格后按形状（z 归一化）计算 DTW 距离并做平均连接
    层次聚类，切割高度取 ``cut_fraction × 最大合并高度``。

    返回结构含 ``clusters``（逐表型的成员/构成/代表轨迹）、
    ``mode_composition``（逐模式成员分布）、``excluded``（被剔除
    运行及原因）与 ``advisories``。
    """
    validate_curve_phenotype_options(
        grid_points=grid_points,
        cut_fraction=cut_fraction,
        band_fraction=band_fraction,
    )
    payload: dict[str, Any] = {
        "schema": CURVE_PHENOTYPE_SCHEMA,
        "available": False,
        "reason": None,
        "metric": metric,
        "grid_points": int(grid_points),
        "cut_fraction": float(cut_fraction),
        "band_fraction": float(band_fraction),
        "n_runs": len(rows),
        "n_clustered": 0,
        "clusters": [],
        "mode_composition": {},
        "excluded": [],
        "advisories": [],
        "note": (
            "曲线表型是描述性稳健性展示：不进入 Holm 家族、不产生 "
            "p 值、不改变任何显著性/等价性判定。形状按逐曲线 z "
            "归一化计算，绝对损失水平差异不参与聚类（水平比较见 "
            "[aggregate]）。"
        ),
    }
    curves: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        run = str(row.get("run"))
        path = row.get("path")
        if not path:
            excluded.append({"run": run, "reason": "缺少运行目录路径"})
            continue
        points = _val_step_curve_points(Path(str(path)), metric)
        if len(points) < _MIN_CURVE_POINTS:
            excluded.append(
                {
                    "run": run,
                    "reason": (f"周期验证点不足（{len(points)} < {_MIN_CURVE_POINTS}）"),
                }
            )
            continue
        try:
            grid = _resample(points, int(grid_points))
        except (ValueError, OverflowError) as error:
            excluded.append({"run": run, "reason": f"重采样失败: {error}"})
            continue
        normalized = _z_normalize(grid)
        if normalized is None:
            excluded.append({"run": run, "reason": "曲线在网格上为常数（无形状信息）"})
            continue
        curves.append(
            {
                "run": run,
                "mode": row.get("mode"),
                "seed": row.get("seed"),
                "n_points": len(points),
                "normalized": normalized,
            }
        )
    payload["excluded"] = excluded
    if len(curves) < MIN_CURVES:
        payload["reason"] = f"可用曲线不足（{len(curves)} < 2）：无法聚类收敛表型"
        return payload
    window = max(1, round(float(band_fraction) * int(grid_points)))
    window = min(window, int(grid_points) - 1)
    n = len(curves)
    distance_matrix: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            distance = _dtw_distance(
                curves[i]["normalized"],
                curves[j]["normalized"],
                window,
            )
            distance_matrix[i][j] = distance
            distance_matrix[j][i] = distance
    max_pairwise_distance = max(
        (distance_matrix[i][j] for i in range(n) for j in range(i + 1, n)),
        default=0.0,
    )
    # CLI/API 的切割比例定义在「最大合并高度」上（层次树的高度），
    # 不是原始 DTW 距离矩阵的最大成对距离。后者可以显著更大（离
    # 群曲线与其它曲线的距离），把切割高度抬过最后一次合并后，
    # 调参阈值就不会改变任何划分。
    max_merge_height = _average_linkage_max_height(distance_matrix)
    cut_height = float(cut_fraction) * max_merge_height
    groups = _average_linkage_cut(distance_matrix, cut_height)
    # 表型编号稳定：按（成员数降序，最小行索引升序）排序后命名。
    ordered = sorted(
        enumerate(groups),
        key=lambda item: (-len(item[1]), item[1][0] if item[1] else 0),
    )
    clusters: list[dict[str, Any]] = []
    mode_composition: dict[str, dict[str, int]] = {}
    for phenotype_index, (_, members) in enumerate(ordered, start=1):
        label = f"phenotype_{phenotype_index}"
        member_rows = [curves[index] for index in members]
        representative = _median_curve([curve["normalized"] for curve in member_rows])
        shape = _shape_descriptor(representative)
        counts: dict[str, int] = {}
        for curve in member_rows:
            mode = str(curve.get("mode"))
            count_labels(counts, mode)
            bucket = mode_composition.setdefault(mode, {})
            count_labels(bucket, label)
        clusters.append(
            {
                "label": label,
                "n_runs": len(member_rows),
                "members": [
                    {
                        "run": curve["run"],
                        "mode": curve.get("mode"),
                        "seed": curve.get("seed"),
                    }
                    for curve in member_rows
                ],
                "mode_counts": counts,
                "representative": representative,
                "shape": shape,
            }
        )
    payload["available"] = True
    payload["n_clustered"] = n
    payload["clusters"] = clusters
    payload["mode_composition"] = mode_composition
    payload["distance_max"] = max_pairwise_distance
    payload["max_merge_height"] = max_merge_height
    payload["cut_height"] = cut_height
    payload["dtw_band"] = window
    advisories: list[str] = payload["advisories"]
    for mode, buckets in sorted(mode_composition.items()):
        if len(buckets) < MIN_BUCKETS:
            continue
        parts = ", ".join(f"{label}={count}" for label, count in sorted(buckets.items()))
        advisories.append(
            f"模式 {mode} 的种子散落在不同收敛表型（{parts}）："
            "final / 共同步数差异可能混入收敛时机差异，应结合逐"
            "种子配对差值与 [fragility] 解读"
        )
    if len(payload["excluded"]):
        advisories.append(
            f"{len(payload['excluded'])} 个运行因曲线不足/损坏被排除出"
            "表型聚类：排除清单见 excluded，结论只覆盖被聚类的运行"
        )
    return payload


def format_curve_phenotype_summary(report: Mapping[str, Any]) -> list[str]:
    """把曲线表型聚类结果渲染成终端可打印的多行文本。"""
    lines = [
        f"[curve-phenotype] 收敛表型聚类（指标={report.get('metric')}，"
        f"网格={report.get('grid_points')}，切割={report.get('cut_fraction')}，"
        f"DTW 带={report.get('dtw_band')}）"
    ]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason') or '未知原因'}")
        return lines
    clusters = [item for item in as_sequence(report.get("clusters")) if isinstance(item, Mapping)]
    lines.append(
        f"  已聚类 {report.get('n_clustered')} 条曲线 → "
        f"{len(clusters)} 个表型（形状按逐曲线 z 归一化，绝对水平"
        "不参与聚类）"
    )
    for cluster in clusters:
        shape = as_mapping(cluster.get("shape"))
        share = as_finite_float(shape.get("early_drop_share"))
        early_category = shape.get("early_category")
        share_text = f"，总降幅前半程完成 {_format(share, '.0%', 1.0)}" if share is not None else ""
        early_category_text = (
            f"（{early_category}相降）" if early_category != "unknown" and early_category else ""
        )
        members = ", ".join(
            str(member.get("run")) for member in as_sequence(cluster.get("members"))
        )
        counts = as_mapping(cluster.get("mode_counts"))
        composition = (
            "；构成 " + ", ".join(f"{mode}={count}" for mode, count in sorted(counts.items()))
            if counts
            else ""
        )
        label = cluster.get("label")
        shape_label = (
            cluster.get("shape", {}).get("label") if isinstance(cluster.get("shape"), dict) else "?"
        )
        lines.append(
            f"  {label}（{shape_label}{share_text}{early_category_text}，n={cluster.get('n_runs')}）: {members}{composition}"
        )
    lines.extend(f"  [warn] {advisory}" for advisory in as_sequence(report.get("advisories")))
    lines.append(f"  说明：{report.get('note')}")
    return lines
