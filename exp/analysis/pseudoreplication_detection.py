"""伪重复（pseudoreplication）检测。

在对比实验与消融中，不同随机种子的运行常被当作独立重复用于
估计种子间方差与配对检验。但若多个运行共享同一份训练/验证/
测试切分（相同的 ``split_sha256`` 或 ``effective_train_sha256``），它们
并非独立的数据实现，按独立种子计入会高估自由度、低估标准误，
导致虚假的显著性结论。

本模块按数据切分指纹对运行分组，识别「伪重复簇」（同一切分下
的多种子运行），并给出：
- 真正的独立重复组数（ distinct split / effective_train 指纹数）；
- 每个伪重复簇内的运行与种子；
- 折叠后的有效独立重复数，供功效计算与显著性判定使用。

全部为纯函数，不读写文件，可直接作用于 ``compare_runs`` 的输出行。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from exp._helpers import _finite_float, _stable_factor_key

# 指纹字段：能够唯一标识一份数据切分的 config.json 顶层键。
# 两个运行若全部相同，则在同一份训练/验证/测试字节段上评估，
# 种子不同不构成独立数据重复。
_FINGERPRINT_KEYS: Tuple[str, ...] = (
    "split_sha256",
    "effective_train_sha256",
    "data_sha256",
    "val_fraction",
    "test_fraction",
    "split_policy",
    "group_separator",
)

# 判定「同一数据切分」所必需的身份字段：任一缺失/为空即视为不可验证，
# 不能用一个不完整指纹把两个运行错并成同一簇（保守口径）。
_REQUIRED_FINGERPRINT_KEYS: Tuple[str, ...] = (
    "split_sha256",
    "effective_train_sha256",
    "data_sha256",
)


def _run_fingerprint(row: Dict[str, object]) -> Optional[Tuple[object, ...]]:
    """提取运行的数据切分指纹；关键身份字段缺失时返回 None。

    指纹优先取自 ``row["config"]``（``compare_runs`` 里保留的
    config.json 切片），缺失字段回退 ``row["protocol"]``（对比协议
    已记录 data_sha256 / split_sha256 / effective_train_sha256）。
    ``split_sha256`` / ``effective_train_sha256`` / ``data_sha256``
    三个切分身份字段必须全部存在且非空；任一缺失就返回 None，
    由上层记入 ``unverifiable``。这不把「只填了部分字段」的运行
    与其它运行误判为同一份数据切分，避免把不可验证的运行静默混入
    独立重复计数。
    """
    sources = [
        source
        for source in (row.get("config"), row.get("protocol"))
        if isinstance(source, dict)
    ]
    if not sources:
        return None

    def _lookup(key: str) -> object:
        for source in sources:
            value = source.get(key)
            if value is not None:
                return value
        return None

    for key in _REQUIRED_FINGERPRINT_KEYS:
        required = _lookup(key)
        if required is None or (isinstance(required, str) and not required.strip()):
            return None
    values: List[object] = []
    for key in _FINGERPRINT_KEYS:
        values.append(_lookup(key))
    if all(v is None for v in values):
        return None
    return tuple(_stable_factor_key(v) for v in values)


def detect_pseudoreplication(
    rows: List[Dict[str, object]],
    seed_key: str = "seed",
    mode_key: str = "mode",
) -> Dict[str, object]:
    """检测伪重复，返回结构化报告。

    参数:
        rows: ``compare_runs`` 的输出行列表。
        seed_key: 读取随机种子的字段名。
        mode_key: 读取模式名的字段名。

    返回:
        包含以下键的字典：

        - ``n_rows``: 输入运行总数。
        - ``n_fingerprinted``: 能提取数据切分指纹的运行数。
        - ``n_unverifiable``: 指纹缺失、无法判定的运行数。
        - ``n_distinct_splits``:  distinct 数据切分指纹数（真正的独立数据
          实现上限）。
        - ``clusters``: 按指纹分组的簇列表，每个簇包含指纹、运行名、
          种子列表、簇内运行数、是否为伪重复（簇内种子数 > 1）。
        - ``pseudoreplicated_clusters``: 簇内种子数 > 1 的簇（伪重复）。
        - ``effective_independent_repeats``: 折叠后的有效独立重复数，定义
          为 distinct split 指纹数；若存在不可验证运行，则按最保守口径
          只计已验证指纹数。
        - ``inflation_factor``: 按 seed 计的运行数与有效独立重复数之比；
          >1 说明存在伪重复，种子间方差被高估自由度。
        - ``advisories``: 可操作建议列表。
    """
    n_rows = len(rows)
    clusters: Dict[Tuple[object, ...], List[Dict[str, object]]] = {}
    cluster_order: List[Tuple[object, ...]] = []
    unverifiable: List[Dict[str, object]] = []

    for row in rows:
        fp = _run_fingerprint(row)
        if fp is None:
            unverifiable.append(
                {
                    "run": str(row.get("run")),
                    "seed": row.get(seed_key),
                    "mode": row.get(mode_key),
                    "reason": "missing_split_fingerprint",
                    "note": "config.json 缺少数据切分指纹字段，无法判定是否与其它运行共享切分；"
                    "按单独实现保守计入，但不参与伪重复折叠。",
                }
            )
            continue
        if fp not in clusters:
            clusters[fp] = []
            cluster_order.append(fp)
        clusters[fp].append(row)

    cluster_reports: List[Dict[str, object]] = []
    pseudoreplicated: List[Dict[str, object]] = []
    n_fingerprinted = 0

    for fp in cluster_order:
        members = clusters[fp]
        n_fingerprinted += len(members)
        seeds = [m.get(seed_key) for m in members if m.get(seed_key) is not None]
        distinct_seeds = len({_stable_factor_key(s) for s in seeds})
        is_pseudo = len(members) > 1 and distinct_seeds > 1
        modes = {str(m.get(mode_key)) for m in members if m.get(mode_key) is not None}
        cluster_reports.append(
            {
                "fingerprint": fp,
                "n_runs": len(members),
                "distinct_seeds": distinct_seeds,
                "seeds": sorted(str(s) for s in seeds),
                "runs": [str(m.get("run")) for m in members],
                "modes": sorted(modes),
                "is_pseudoreplicated": is_pseudo,
                "note": (
                    "同一数据切分下的多种子运行：种子差异不构成独立数据重复，"
                    "按独立种子计入会高估自由度。"
                )
                if is_pseudo
                else ("单一数据切分上的单种子运行，可作为独立重复。"),
            }
        )
        if is_pseudo:
            pseudoreplicated.append(cluster_reports[-1])

    n_distinct_splits = len(cluster_reports)
    n_unverifiable = len(unverifiable)
    # 保守口径：不可验证运行不计入有效独立重复，避免高估。
    effective_independent = n_distinct_splits
    seed_count = sum(1 for r in rows if r.get(seed_key) is not None)
    inflation_factor = (
        round(seed_count / effective_independent, 4) if effective_independent > 0 else None
    )

    advisories: List[str] = []
    if pseudoreplicated:
        advisories.append(
            f"检测到 {len(pseudoreplicated)} 个伪重复簇：同一数据切分下的多种子运行"
            "被按独立种子计入，种子间方差与自由度被高估；显著性检验需以"
            f"有效独立重复数（{effective_independent}）而非种子数（{seed_count}）计算。"
        )
    if n_unverifiable:
        advisories.append(
            f"{n_unverifiable} 个运行缺少数据切分指纹，无法判定是否伪重复；"
            "建议补全 config.json 中的 split_sha256 / effective_train_sha256 后重跑。"
        )
    if inflation_factor is not None and inflation_factor > 1.0:
        advisories.append(
            f"伪重复通胀因子 {inflation_factor}x："
            f"{seed_count} 条带种子运行对应 {effective_independent} 个独立数据切分，"
            "统计功效与置信区间需按独立切分数校准。"
        )

    return {
        "n_rows": n_rows,
        "n_fingerprinted": n_fingerprinted,
        "n_unverifiable": n_unverifiable,
        "n_distinct_splits": n_distinct_splits,
        "effective_independent_repeats": effective_independent,
        "seed_count": seed_count,
        "inflation_factor": inflation_factor,
        "clusters": cluster_reports,
        "pseudoreplicated_clusters": pseudoreplicated,
        "advisories": advisories,
    }


def collapse_by_split(
    rows: List[Dict[str, object]],
    metric: str,
    seed_key: str = "seed",
    mode_key: str = "mode",
) -> Dict[str, object]:
    """按 (mode, 数据切分) 折叠，给出每个「臂 × 切分」的代表性指标。

    对同一模式、同一切分（相同 fingerprint）下的多种子运行，取该
    指标在簇内的均值与标准误作为「该切分上的表现」，进而按
    (mode, 切分) 单元（而非种子）做跨单元均值与标准误。必须同时按
    mode 分层：正常配对设计里基线臂与变体臂共享同一数据切分，
    若只按 fingerprint 折叠，会把不同臂的指标混成一个簇均值。

    返回:
        与 ``aggregate_runs`` 类似的聚合结构，但分组单元是
        「mode × 数据切分」而非「因子×种子」；``split_means`` 每项
        带 ``mode`` 与 ``fingerprint``，``n_clusters`` 为折叠单元数，
        ``n_distinct_splits`` 为不同数据切分指纹数（多个 mode 共享
        同一切分时仍只算 1 个切分）。
    """
    pr = detect_pseudoreplication(rows, seed_key=seed_key, mode_key=mode_key)
    cluster_means: List[float] = []
    cluster_details: List[Dict[str, object]] = []

    from exp._helpers import _mean, _sample_std

    for cluster in pr["clusters"]:
        fp = cluster["fingerprint"]
        members = [row for row in rows if _run_fingerprint(row) == fp]
        by_mode: Dict[str, List[Dict[str, object]]] = {}
        for row in members:
            mode_value = row.get(mode_key)
            mode_label = str(mode_value) if mode_value is not None else "unknown"
            by_mode.setdefault(mode_label, []).append(row)
        for mode_label, mode_rows in by_mode.items():
            pairs = [
                (row, _finite_float(row.get(metric)))
                for row in mode_rows
            ]
            pairs = [(row, value) for row, value in pairs if value is not None]
            if not pairs:
                continue
            values = [float(value) for _, value in pairs if value is not None]
            n = len(values)
            mean = _mean(values)
            std = _sample_std(values)
            se = (std / (n**0.5)) if (std is not None and n > 0) else None
            cluster_means.append(mean)  # type: ignore[arg-type]
            cluster_details.append(
                {
                    "fingerprint": fp,
                    "mode": mode_label,
                    "n_seeds": n,
                    "seeds": sorted(
                        str(row.get(seed_key))
                        for row, _ in pairs
                        if row.get(seed_key) is not None
                    ),
                    "runs": [str(row.get("run")) for row, _ in pairs],
                    "metric": metric,
                    "cluster_mean": mean,
                    "cluster_std": std,
                    "cluster_se": se,
                }
            )

    overall_mean = _mean(cluster_means)
    overall_std = _sample_std(cluster_means)
    overall_se = (
        overall_std / (len(cluster_means) ** 0.5)
        if (overall_std is not None and len(cluster_means) > 0)
        else None
    )

    return {
        "metric": metric,
        "n_distinct_splits": len({str(item["fingerprint"]) for item in cluster_details}),
        "n_clusters": len(cluster_details),
        "n_modes": len({str(item["mode"]) for item in cluster_details}),
        "total_seed_runs": sum(c["n_seeds"] for c in cluster_details),
        "split_means": cluster_details,
        "overall_mean_across_splits": overall_mean,
        "overall_std_across_splits": overall_std,
        "overall_se_across_splits": overall_se,
        "note": "按 (mode, 数据切分) 聚合：同一臂同一切分下的多种子只算一个独立观测，"
        "避免伪重复导致的标准误虚假压缩；不同臂即使共享切分也分别保留。",
    }


def inflation_factor_from_report(
    pr_report: Dict[str, object],
) -> Optional[float]:
    """从 detect_pseudoreplication 的报告中提取伪重复通胀因子。

    通胀因子 = 带种子运行数 / 有效独立重复数。>1 说明存在伪重复，
    下游显著性判定应除以该因子（或直接用有效独立重复数做自由度）。
    """
    return pr_report.get("inflation_factor")
