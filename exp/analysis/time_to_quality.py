r"""时间-质量（收敛里程碑）分析：首达步与删失感知解读。

RQ1 关心的「收敛速度」目前只有两个口径：共同步数单点
``val_loss_at_common_step`` 与共同窗口时均损失
``val_loss_curve_mean_to_common_step``。前者不含速度信息，
后者把「早期下降快」与「最终水平低」混在一个数里，文档自己也
注明「不能单独当作最终质量或学习率快慢的证据」。本模块补上
训练文献里标准的第三种口径：**首达步数（time-to-quality）**——
预注册一个质量目标，记录每个运行首次达到该目标所需的训练步数。

方法学要点（全部按本仓库的既有纪律设计）：

- **目标必须事先声明**：看到验证曲线后再挑目标，等于给每个
  方法各挑一个最好看的里程碑（post-hoc target shopping）。
  目标随预注册文件冻结（``time_to_quality`` 可选块），分析期
  逐运行核对声明与实际使用一致；未声明时报告降级为探索性。
- **删失必须显式**：训练预算内从未达标是**删失**（censored），
  不是「步数 = 最后一步」更不是「无穷大」。达标比例
  （reach rate）与「达标运行的条件步数」必须一起读；两臂
  删失数不同时（差分删失），条件步数对比带幸存者偏差，
  报告按 ``attrition_bounds`` 的同一哲学显式点名。
- **分辨率受验证密度限制**：首达步只在周期验证点之间插值，
  分辨率受验证间隔限制（报告逐运行给出）；两臂验证密度
  差一倍以上时不能比「快多少步」。
- **预算必须可比**：曲线最远验证步差别大的运行，删失发生在
  不同视界上；对比前报告会核对各臂的训练步数预算。
- **派生指标进主统计管线**：可比较的达标步数写入行级派生
  指标 ``steps_to_quality_target``（越低越好），进入
  ``COMPARISON_METRIC_KEYS``——聚合、显著性检验、TOST、
  脆弱性、CSV 导出全部复用既有管线，不另造一套统计。
  未达标运行该指标为缺失值，由既有「差分缺失」检查兜底。

本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，ruff 与 mypy 都会检查这里的代码。
"""

from collections.abc import Callable, Mapping, MutableMapping, Sequence
import math
from pathlib import Path
from typing import Any

from exp._helpers import _row_factor_value, _stable_factor_key
from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence
from exp.analysis._format import format_finite as _format_number
from exp.part_020_curve_metrics import _val_step_curve_points
from exp.part_022_comparison_protocol import _LOWER_IS_BETTER_METRICS
from exp.part_023_factorial_helpers import _two_sided_t_p_value
from exp.part_031_ablation_coverage import _TRIVIAL_REFERENCE_FIELDS

TIME_TO_QUALITY_SCHEMA = "smelt-isr/time-to-quality/v1"

# 行级派生指标：预注册目标下的首达步数（训练步）。越低越好；
# 未达标（删失）时保持缺失，由既有差分缺失检查兜底。
DERIVED_METRIC = "steps_to_quality_target"

BASIS_ABSOLUTE = "absolute"
BASIS_UNIGRAM_RELATIVE = "unigram_relative"

# 曲线预算（最远验证步）相对差超过该比例时，单元内删失发生在
# 不同视界上，达标比例不能直接比较。
_BUDGET_SPREAD_FRACTION = 0.10

# 单元内中位验证间隔差达到该倍数以上时，首达步数的分辨率不同。
_EVAL_INTERVAL_SPREAD_RATIO = 2.0

# 预注册声明与实际使用的目标数值一致性：相对容差。
_PREREGISTRATION_TOLERANCE = 1e-9

# 样本标准差 / 配对 t 检验需要的最小观测数（n>=2 才有自由度）。
_MIN_OBSERVATIONS_FOR_STD = 2

# 线性插值 bracket 的两端点数（prev_step, step）。
_INTERPOLATION_BRACKET_POINTS = 2

# 排序指标（PR-AUC / lift / ROC-AUC）在 _TRIVIAL_REFERENCE_FIELDS
# 里登记的「参考」是常数预测器的随机水平：PR-AUC = 纳入类平均
# prevalence（随评估集构成变化，不是固定参考值），lift = 0
# （对 0 取相对改进没有定义），ROC-AUC = 0.5。它们不是 unigram
# 预测器在同一指标上的成绩，相对改进比例无法折算成跨运行固定
# 的质量目标，``--time-to-quality-rel-unigram`` 必须显式拒绝。
_RANDOM_LEVEL_REFERENCE_FIELDS = frozenset(
    {
        "unigram_pr_auc_macro_chance",
        "unigram_pr_auc_macro_lift",
        "unigram_roc_auc_macro",
    }
)


def metric_is_lower_better(metric: str) -> bool:
    """指标方向：沿用受控协议注册表（steps 指标自身越低越好）。"""
    if metric == DERIVED_METRIC:
        return True
    return metric in _LOWER_IS_BETTER_METRICS


def validate_time_to_quality_options(  # noqa: PLR0911
    metric: str,
    target: float | None,
    rel_unigram: float | None,
) -> str | None:
    """校验 ``--time-to-quality`` / ``--time-to-quality-rel-unigram``。

    返回错误说明（供 ``parser.error`` 使用）或 ``None``。逐项校验
    需要多个提前返回分支，故对返回数告警整体豁免（见 def 行 noqa）。
    """
    if metric == DERIVED_METRIC:
        return f"时间-质量目标必须声明在原始判定指标上：对 {DERIVED_METRIC} 自身再设目标没有定义"
    if target is None and rel_unigram is None:
        return (
            "时间-质量分析需要显式目标：--time-to-quality VALUE"
            "（判定指标的绝对目标值）或 --time-to-quality-rel-unigram REL"
            "（相对各运行 unigram 参考的改进比例）必须提供一个"
        )
    if target is not None and rel_unigram is not None:
        return (
            "--time-to-quality 与 --time-to-quality-rel-unigram 互斥："
            "一个分析只能用一种目标口径，混用会破坏跨运行可比性"
        )
    target_value = as_finite_float(target)
    if target is not None and (target_value is None or target_value <= 0.0):
        return "--time-to-quality 必须是有限正数（判定指标的目标值；训练 loss 不会 <= 0）"
    rel_value = as_finite_float(rel_unigram)
    if rel_unigram is not None:
        if rel_value is None or not 0.0 < rel_value < 1.0:
            return (
                "--time-to-quality-rel-unigram 必须落在 (0, 1)："
                "它是相对 unigram 参考的改进比例（0.2 = 改进掉参考的 20%）；"
                "不设界的目标没有解读意义"
            )
        reference_field = _TRIVIAL_REFERENCE_FIELDS.get(metric)
        if reference_field is None or reference_field in _RANDOM_LEVEL_REFERENCE_FIELDS:
            return (
                f"--time-to-quality-rel-unigram 需要判定指标 {metric} 有"
                "unigram 参考口径（reference_baselines）；当前指标没有"
                "对应参考字段，无法把相对目标折算成绝对目标"
            )
    return None


def _satisfies(value: float, target: float, lower_better: bool) -> bool:
    return value <= target if lower_better else value >= target


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def first_passage_step(
    points: Sequence[tuple[float, float]],
    target: float,
    lower_better: bool,
) -> dict[str, Any]:
    """在一条验证曲线上找首次达标点。

    ``points`` 是按训练步升序排列的 ``(step, value)`` 周期验证
    观测（非有限值与非法步先被剔除）。返回：

    - ``reached``：曲线范围内是否达标；
    - ``step``：首达步（命中验证点为精确值；否则在相邻两次
      验证之间线性插值，``method=linear_crossing``）；
    - ``censored_at``：未达标时的删失视界（最后一个验证步）；
    - ``curve_last_step``：曲线最远验证步（达标与否都有），
      用于核对各臂训练预算；
    - ``bracket``：插值时的两端验证步，供人工复核插值合法性；
    - ``n_points`` / ``eval_interval_median``：验证密度，决定
      步数分辨率。
    """
    clean: list[tuple[float, float]] = []
    for step, value in points:
        step_value = as_finite_float(step)
        metric_value = as_finite_float(value)
        if step_value is None or metric_value is None or step_value <= 0.0:
            continue
        clean.append((float(step_value), float(metric_value)))
    clean.sort(key=lambda pair: pair[0])
    entry: dict[str, Any] = {
        "reached": False,
        "step": None,
        "method": None,
        "bracket": None,
        "censored_at": None,
        "curve_last_step": None,
        "n_points": len(clean),
        "eval_interval_median": None,
    }
    if not clean:
        entry["reason"] = "no_periodic_validation_curve"
        return entry
    entry["curve_last_step"] = float(clean[-1][0])
    intervals = [
        clean[index][0] - clean[index - 1][0]
        for index in range(1, len(clean))
        if clean[index][0] > clean[index - 1][0]
    ]
    if intervals:
        entry["eval_interval_median"] = _median(intervals)
    for index, (step, value) in enumerate(clean):
        if not _satisfies(value, target, lower_better):
            continue
        entry["reached"] = True
        entry["step"] = float(step)
        if index == 0:
            # 第一次验证就已达标：无法定位更早的达标点，取首个
            # 验证步并把该上界性质写进 method。
            entry["method"] = "first_eval_point"
            return entry
        prev_step, prev_value = clean[index - 1]
        span = step - prev_step
        denominator = value - prev_value
        # 跨越点的线性插值对两个方向是同一个公式：值沿验证点
        # 之间线性变化，fraction = (target − v_prev)/(v_cur − v_prev)。
        fraction: float | None = None
        if denominator != 0.0 and math.isfinite(denominator):
            fraction = (target - prev_value) / denominator
        if fraction is not None and 0.0 <= fraction <= 1.0 and span > 0.0:
            entry["step"] = float(prev_step + fraction * span)
            entry["method"] = "linear_crossing"
            entry["bracket"] = [float(prev_step), float(step)]
        else:
            # 分母退化（两次验证值相同却同时跨越目标，只可能
            # 是浮点极限）时退回该验证步本身，不编造中间值。
            entry["method"] = "degenerate_crossing"
        return entry
    entry["censored_at"] = float(clean[-1][0])
    entry["reason"] = "target_not_reached_within_curve"
    return entry


def _default_curve_reader(
    row: Mapping[str, Any],
    metric: str,
) -> list[tuple[float, float]]:
    path = row.get("path")
    if not isinstance(path, str) or not path:
        return []
    return _val_step_curve_points(Path(path), metric)


def _unigram_reference(row: Mapping[str, Any], metric: str) -> float | None:
    field = _TRIVIAL_REFERENCE_FIELDS.get(metric)
    if field is None:
        return None
    reference = as_mapping(row.get("reference_baselines"))
    return as_finite_float(reference.get(field))


def resolve_run_targets(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    target: float | None,
    rel_unigram: float | None,
) -> dict[str, Any]:
    """把 CLI 目标口径折算成逐运行绝对目标，并判定跨运行可比性。

    ``absolute``：所有运行同一个目标。``unigram_relative``：目标
    取各运行自己存档的 unigram 参考（``reference_baselines``）——
    数据/清洗口径不同的运行参考不同，折算出的绝对目标也不同；
    此时行级步数指标不可跨运行比较（只在目标一致的运行之间
    比较），报告显式记录这一点而不静默比较。
    """
    lower_better = metric_is_lower_better(metric)
    basis = BASIS_ABSOLUTE if target is not None else BASIS_UNIGRAM_RELATIVE
    per_run: dict[str, dict[str, Any]] = {}
    targets: set[float] = set()
    missing_reference: list[str] = []
    for row in rows:
        run = str(row.get("run"))
        if basis == BASIS_ABSOLUTE:
            resolved = float(as_finite_float(target) or 0.0)
        else:
            reference = _unigram_reference(row, metric)
            if reference is None or reference <= 0.0:
                per_run[run] = {"target": None, "reason": "missing_unigram_reference"}
                missing_reference.append(run)
                continue
            rel_value = float(as_finite_float(rel_unigram) or 0.0)
            scale = (1.0 - rel_value) if lower_better else (1.0 + rel_value)
            resolved = reference * scale
        per_run[run] = {"target": resolved}
        targets.add(resolved)
    comparable = len(targets) == 1
    return {
        "basis": basis,
        "lower_is_better": lower_better,
        "per_run": per_run,
        "comparable": comparable,
        "distinct_targets": sorted(targets),
        "missing_reference_runs": missing_reference,
        "note": (
            "目标口径=各运行自己的 unigram 参考（reference_baselines）；"
            "参考值不一致时首达步数不可跨运行比较，只在目标一致的运行之间比较"
            if basis == BASIS_UNIGRAM_RELATIVE
            else "目标口径=声明的绝对目标值（判定指标单位）"
        ),
    }


def _format_factor_value(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _sign_test_two_sided(deltas: Sequence[float]) -> float | None:
    """精确双侧符号检验 p 值（零差异丢弃并计数）。"""
    positive = sum(1 for value in deltas if value > 0.0)
    negative = sum(1 for value in deltas if value < 0.0)
    n = positive + negative
    if n <= 0:
        return None
    head = min(positive, negative)
    cumulative = 0.0
    for count in range(0, head + 1):
        cumulative += math.comb(n, count)
    # 双侧 p 值 = 2 × 单侧尾部概率（夹到 1）：与 _exact_sign_test
    # （exp/_helpers.py、part_024_window_comparison.py）同一口径。
    # 漏掉因子 2 会把 p 值减半，系统性夸大显著性。
    probability = 2.0 * cumulative / (2.0**n)
    return min(1.0, probability)


def _paired_speed_comparison(
    cell_a: Mapping[str, Any],
    cell_b: Mapping[str, Any],
) -> dict[str, Any]:
    """两实验单元的配对首达步数对比（只纳入双侧都达标的种子）。

    Δ = 变体步数 − 基线步数；负值 = 变体更快达标。这是条件于
    「双侧都达标」的次级对比，不能替代达标比例这一无删失偏差
    的第一读数；差分删失时显式标记。
    """
    a_steps = as_mapping(cell_a.get("steps_by_seed"))
    b_steps = as_mapping(cell_b.get("steps_by_seed"))
    common = sorted((seed for seed in a_steps if seed in b_steps), key=repr)
    deltas = [float(b_steps[seed]) - float(a_steps[seed]) for seed in common]
    entry: dict[str, Any] = {
        "cells": [cell_a.get("label"), cell_b.get("label")],
        "n_common_seeds": len(common),
        "n_pairs_both_reached": len(deltas),
        "n_censored_baseline": cell_a.get("n_censored"),
        "n_censored_variant": cell_b.get("n_censored"),
        "differential_censoring": (cell_a.get("n_censored") != cell_b.get("n_censored")),
        "mean_delta_steps": None,
        "std_delta_steps": None,
        "median_delta_steps": None,
        "sign_test_p_value": None,
        "t_statistic": None,
        "df": None,
        "p_value": None,
        "available": False,
    }
    if not deltas:
        entry["reason"] = "no_seed_pair_with_both_arms_reached"
        return entry
    mean_delta = sum(deltas) / len(deltas)
    # 单一共同种子对（len=1）时样本方差除零：std/df/t 检验都
    # 不可得，只保留均值/中位数/符号检验（符号检验此时 p=1）。
    variance: float | None = None
    if len(deltas) >= _MIN_OBSERVATIONS_FOR_STD:
        variance = sum((value - mean_delta) ** 2 for value in deltas) / (len(deltas) - 1)
    std_delta = math.sqrt(variance) if variance is not None and variance >= 0.0 else None
    entry["mean_delta_steps"] = mean_delta
    entry["std_delta_steps"] = std_delta
    entry["median_delta_steps"] = _median(deltas)
    entry["sign_test_p_value"] = _sign_test_two_sided(deltas)
    if len(deltas) >= _MIN_OBSERVATIONS_FOR_STD and std_delta is not None and std_delta > 0.0:
        se = std_delta / math.sqrt(len(deltas))
        t_stat = mean_delta / se
        df = float(len(deltas) - 1)
        entry["t_statistic"] = t_stat
        entry["df"] = df
        entry["p_value"] = _two_sided_t_p_value(abs(t_stat), df)
    entry["deltas_by_seed"] = dict(zip(common, deltas, strict=True))
    entry["available"] = True
    return entry


def run_time_to_quality_analysis(
    rows: Sequence[MutableMapping[str, Any]],
    metric: str,
    *,
    target: float | None = None,
    rel_unigram: float | None = None,
    group_keys: Sequence[str] | None = None,
    curve_reader: Callable[[Mapping[str, Any], str], list[tuple[float, float]]] | None = None,
) -> dict[str, Any]:
    """时间-质量分析：测量 + 分组 + 配对 + 预注册核对的完整报告。

    同时把可比较的首达步数写回行级派生指标
    ``steps_to_quality_target``（未达标/不可比时保持缺失），
    使该口径能直接作为 ``--compare-metric`` 走既有统计管线；
    写回会原地修改传入的行（``MutableMapping``），调用方传入
    ``compare_runs`` 返回的 dict 行即可。
    ``curve_reader`` 仅供测试注入固定曲线；默认从运行目录的
    ``metrics.jsonl`` 读周期验证记录。
    """
    options_error = validate_time_to_quality_options(metric, target, rel_unigram)
    if options_error is not None:
        raise ValueError(options_error)
    reader = curve_reader or _default_curve_reader
    keys = [str(key) for key in (group_keys or ["mode"]) if str(key) != "seed"]
    resolution = resolve_run_targets(rows, metric, target, rel_unigram)
    per_run_targets = as_mapping(resolution.get("per_run"))
    comparable = bool(resolution.get("comparable"))
    lower_better = bool(resolution.get("lower_is_better"))
    entries: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for row in rows:
        run = str(row.get("run"))
        resolved = as_mapping(per_run_targets.get(run))
        run_target = as_finite_float(resolved.get("target"))
        if run_target is None:
            excluded.append(
                {
                    "run": run,
                    "reason": str(resolved.get("reason") or "target_unresolvable"),
                }
            )
            continue
        row.pop(DERIVED_METRIC, None)
        row.pop(f"{DERIVED_METRIC}_reached", None)
        row.pop(f"{DERIVED_METRIC}_censored_at", None)
        if str(row.get("numerical_status")) == "failed":
            excluded.append(
                {
                    "run": run,
                    "reason": "数值失败运行已从聚合与检验排除，不参与首达步计算",
                }
            )
            continue
        points = reader(row, metric)
        passage = first_passage_step(points, run_target, lower_better)
        if not passage.get("n_points"):
            # 连一条周期验证曲线都没有（旧运行 / ngram 查表
            # 基线）：连删失视界都定义不了，进排除清单而不是
            # 冒充「未达标」拉低达标比例。
            excluded.append(
                {
                    "run": run,
                    "reason": str(passage.get("reason") or "no_periodic_validation_curve"),
                }
            )
            continue
        factors = {key: _row_factor_value(dict(row), key) for key in keys}
        entry: dict[str, Any] = {
            "run": run,
            "mode": row.get("mode"),
            "seed": row.get("seed"),
            "factors": factors,
            "target": run_target,
            "reached": bool(passage.get("reached")),
            "step": as_finite_float(passage.get("step")),
            "method": passage.get("method"),
            "bracket": passage.get("bracket"),
            "censored_at": as_finite_float(passage.get("censored_at")),
            "curve_last_step": as_finite_float(passage.get("curve_last_step")),
            "n_points": passage.get("n_points"),
            "eval_interval_median": as_finite_float(passage.get("eval_interval_median")),
            "reason": passage.get("reason"),
        }
        if comparable and entry["step"] is not None:
            row[DERIVED_METRIC] = entry["step"]
            # 行级 reached 只标记「在两个验证点之间插值定位」的
            # 首达步：精确命中验证点（含首个验证点即达标）时，
            # 步数只是验证分辨率内的上界，不能声称已定位达标
            # 时刻，标记保持 False；censored_at 显式写 None——
            # 运行确实达标，不是删失，只是定位精度受验证密度
            # 限制。删失运行由下方分支标记并给出删失视界。
            bracket = entry.get("bracket")
            row[f"{DERIVED_METRIC}_reached"] = bool(
                isinstance(bracket, (list, tuple))
                and len(bracket) == _INTERPOLATION_BRACKET_POINTS
                and bracket[0] < entry["step"] < bracket[1]
            )
            row[f"{DERIVED_METRIC}_censored_at"] = None
        elif comparable:
            row[f"{DERIVED_METRIC}_reached"] = False
            row[f"{DERIVED_METRIC}_censored_at"] = entry["censored_at"]
        entries.append(entry)
    advisories: list[str] = []
    if not comparable:
        advisories.append(
            "unigram 参考在运行之间不一致，折算出的绝对目标不同："
            "行级步数指标未写入（避免不可比数值进入统计），"
            "首达步数只在目标一致的运行子集之间解读；报告 cells 与速度配对"
            "已按目标值分组，仅同目标的单元之间比较"
        )
    if resolution.get("missing_reference_runs"):
        advisories.append(
            "以下运行缺少 unigram 参考记录（旧运行或统计基线），"
            "无法折算相对目标: "
            + ", ".join(str(item) for item in resolution["missing_reference_runs"])
        )
    report: dict[str, Any] = {
        "schema": TIME_TO_QUALITY_SCHEMA,
        "metric": metric,
        "derived_metric": DERIVED_METRIC,
        "basis": resolution.get("basis"),
        "target": (sorted(resolution.get("distinct_targets") or [])[0] if comparable else None),
        "lower_is_better": lower_better,
        "comparable": comparable,
        "runs": entries,
        "excluded_runs": excluded,
        "advisories": advisories,
        "note": str(resolution.get("note")),
    }
    report["cells"] = _aggregate_time_to_quality(entries, keys, comparable=comparable)
    report["pairs"] = _pairwise_speed_comparisons(list(as_sequence(report.get("cells"))))
    report.update(_preregistration_check(rows, metric, resolution))
    report["caveats"] = _analysis_caveats(report)
    return report


def _aggregate_time_to_quality(
    entries: Sequence[Mapping[str, Any]],
    group_keys: Sequence[str],
    *,
    comparable: bool = True,
) -> list[dict[str, Any]]:
    """按实验单元聚合：达标比例（无删失偏差的第一读数）+ 达标
    运行的条件步数（次级读数）。

    ``comparable=False`` 时各运行的目标值不同，单元还必须按目标值
    拆分：否则不同目标的达标比例/条件步数会被混在同一 cell 里，
    ``_pairwise_speed_comparisons`` 也会拿不同目标的首达步数做差。
    """
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    order: list[tuple[Any, ...]] = []
    for entry in entries:
        factors = as_mapping(entry.get("factors"))
        factor_key = tuple(_stable_factor_key(factors.get(key)) for key in group_keys)
        target = as_finite_float(entry.get("target"))
        group_key = factor_key if comparable else (*factor_key, target)
        if group_key not in groups:
            base_label = (
                ", ".join(f"{key}={_format_factor_value(factors.get(key))}" for key in group_keys)
                or "(全部运行)"
            )
            label = (
                base_label if comparable or target is None else f"{base_label}（target={target:g}）"
            )
            groups[group_key] = {
                "target": target,
                "label": label,
                "entries": [],
            }
            order.append(group_key)
        groups[group_key]["entries"].append(dict(entry))
    cells: list[dict[str, Any]] = []
    for group_key in order:
        group = groups[group_key]
        members = list(as_sequence(group.get("entries")))
        steps_by_seed: dict[str, float] = {}
        censored: list[str] = []
        reached_steps: list[float] = []
        horizons: list[float] = []
        intervals: list[float] = []
        for member in members:
            seed = member.get("seed")
            if member.get("reached") and member.get("step") is not None:
                reached_steps.append(float(member["step"]))
                if seed is not None:
                    steps_by_seed[str(seed)] = float(member["step"])
            else:
                censored.append(str(member.get("run")))
            horizon = member.get("curve_last_step")
            if horizon is not None:
                horizons.append(float(horizon))
            interval = member.get("eval_interval_median")
            if interval is not None:
                intervals.append(float(interval))
        n_runs = len(members)
        n_reached = len(reached_steps)
        n_censored = n_runs - n_reached
        mean_steps = sum(reached_steps) / n_reached if reached_steps else None
        std_steps = None
        if len(reached_steps) >= _MIN_OBSERVATIONS_FOR_STD and mean_steps is not None:
            variance = sum((value - mean_steps) ** 2 for value in reached_steps) / (
                len(reached_steps) - 1
            )
            std_steps = math.sqrt(variance) if variance >= 0.0 else None
        budget_spread = None
        if horizons and max(horizons) > 0.0:
            budget_spread = (max(horizons) - min(horizons)) / max(horizons)
        cells.append(
            {
                "label": str(group.get("label")),
                "target": group.get("target"),
                "n_runs": n_runs,
                "n_reached": n_reached,
                "n_censored": n_censored,
                "reach_rate": (n_reached / n_runs) if n_runs else None,
                "steps_mean": mean_steps,
                "steps_std": std_steps,
                "steps_median": _median(reached_steps) if reached_steps else None,
                "steps_by_seed": steps_by_seed,
                "censored_runs": censored,
                "curve_last_step_min": min(horizons) if horizons else None,
                "curve_last_step_max": max(horizons) if horizons else None,
                "budget_spread_fraction": budget_spread,
                "eval_interval_median_min": min(intervals) if intervals else None,
                "eval_interval_median_max": max(intervals) if intervals else None,
            }
        )
    return cells


def _pairwise_speed_comparisons(
    cells: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for index in range(len(cells)):
        for other in range(index + 1, len(cells)):
            left_target = as_finite_float(cells[index].get("target"))
            right_target = as_finite_float(cells[other].get("target"))
            if left_target != right_target:
                # 目标不同的单元首达步数不可直接相减（预算视界/目标质量
                # 均不同），跳过配对而不是输出误导性的 mean_delta_steps。
                continue
            pairs.append(_paired_speed_comparison(cells[index], cells[other]))
    return pairs


def _preregistration_check(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    resolution: Mapping[str, Any],
) -> dict[str, Any]:
    """核对时间-质量目标是否在训练前随预注册冻结。"""
    declared_consistent = 0
    declared_mismatch = 0
    not_declared = 0
    advisories: list[str] = []
    per_run_targets = as_mapping(resolution.get("per_run"))
    for row in rows:
        record = as_mapping(row.get("preregistration_record"))
        declared = as_mapping(record.get("time_to_quality"))
        if not declared:
            not_declared += 1
            continue
        run = str(row.get("run"))
        resolved = as_finite_float(as_mapping(per_run_targets.get(run)).get("target"))
        basis = str(declared.get("basis") or "")
        declared_value = as_finite_float(declared.get("value"))
        declared_target: float | None = None
        if basis == BASIS_ABSOLUTE:
            declared_target = declared_value
        elif basis == BASIS_UNIGRAM_RELATIVE:
            reference = _unigram_reference(row, metric)
            lower_better = bool(resolution.get("lower_is_better"))
            if reference is not None and declared_value is not None:
                scale = (1.0 - declared_value) if lower_better else (1.0 + declared_value)
                declared_target = reference * scale
        if resolved is None or declared_target is None:
            declared_mismatch += 1
            advisories.append(
                f"{run}: 预注册声明了 time_to_quality，但当前分析无法折算"
                "出可比较的目标（缺参考或口径不符）"
            )
            continue
        tolerance = _PREREGISTRATION_TOLERANCE * max(1.0, abs(resolved))
        if abs(resolved - declared_target) <= tolerance:
            declared_consistent += 1
        else:
            declared_mismatch += 1
            advisories.append(
                f"{run}: 分析使用的目标 {resolved:g} 与预注册声明的目标 "
                f"{declared_target:g} 不一致；看到曲线后改目标属于"
                " post-hoc target shopping，结论只能作探索性证据"
            )
    if not_declared:
        advisories.append(
            f"{not_declared} 个运行没有预注册 time_to_quality 目标："
            "未冻结的目标无法排除「看到曲线后挑里程碑」；确证性使用请"
            "在预注册文件中声明 time_to_quality 块后重跑"
        )
    status = "consistent"
    if declared_mismatch:
        status = "mismatch"
    elif not_declared:
        status = "not_preregistered"
    return {
        "preregistration": {
            "status": status,
            "n_consistent": declared_consistent,
            "n_mismatch": declared_mismatch,
            "n_not_declared": not_declared,
            "advisories": advisories,
        }
    }


def _analysis_caveats(report: Mapping[str, Any]) -> list[str]:
    caveats: list[str] = []
    for pair in as_sequence(report.get("pairs")):
        if not isinstance(pair, Mapping):
            continue
        if not pair.get("available"):
            # 配对不可得的常见原因就是删失：一臂没有（足够的）
            # 达标种子。这不是「无差异」，而是速度对比根本无法
            # 在达标条件上进行，必须显式点名。
            if pair.get("n_censored_baseline") or pair.get("n_censored_variant"):
                cells = list(as_sequence(pair.get("cells")))
                caveats.append(
                    f"{' → '.join(str(item) for item in cells)}: "
                    "存在删失且没有「双侧都达标」的种子对：条件步数对比"
                    "不可得（删失本身可能是最重要的结果——一臂在预算内"
                    "从未达标）"
                )
            continue
        if pair.get("differential_censoring"):
            cells = list(as_sequence(pair.get("cells")))
            caveats.append(
                f"{' → '.join(str(item) for item in cells)}: "
                "两臂删失数不同（差分删失）：条件步数对比只基于「都达标」"
                "的种子，可能由「哪些运行达标了」而不是方法速度驱动；"
                "先看达标比例，再在解释里显式声明删失不对称"
            )
    for cell in as_sequence(report.get("cells")):
        if not isinstance(cell, Mapping):
            continue
        spread = as_finite_float(cell.get("budget_spread_fraction"))
        if spread is not None and spread > _BUDGET_SPREAD_FRACTION:
            caveats.append(
                f"{cell.get('label')}: 单元内训练预算（最远验证步）相差 "
                f"{spread:.0%}：删失发生在不同视界上，达标比例不能直接比较"
            )
        low = as_finite_float(cell.get("eval_interval_median_min"))
        high = as_finite_float(cell.get("eval_interval_median_max"))
        if (
            low is not None
            and high is not None
            and low > 0.0
            and high / low >= _EVAL_INTERVAL_SPREAD_RATIO
        ):
            caveats.append(
                f"{cell.get('label')}: 单元内验证密度不一致（中位验证间隔 "
                f"{low:g}~{high:g} 步）：首达步数的分辨率不同，"
                "不能比较「快多少步」"
            )
    return caveats


def format_time_to_quality_summary(  # noqa: PLR0915
    report: Mapping[str, Any],
) -> list[str]:
    """把时间-质量分析渲染成终端可打印的多行文本。

    逐段（运行表 / 单元 / 配对 / 警示 / 预注册）按报告结构顺序
    渲染，分支数是报告结构本身的反映，故对复杂度告警整体豁免
    （见 def 行 noqa）。
    """
    basis_text = str(report.get("basis") or "unknown")
    header = (
        f"[time-to-quality] 收敛里程碑（首达步）：目标声明在指标 "
        f"{report.get('metric')} 上，口径={basis_text}"
    )
    if report.get("target") is not None:
        header += f"，目标值={_format_number(report.get('target'))}"
    elif not report.get("comparable"):
        header += "（运行间目标不一致，步数只在目标一致的子集内可比）"
    lines = [header]
    runs = [entry for entry in as_sequence(report.get("runs")) if isinstance(entry, Mapping)]
    if not runs:
        lines.append("  无可用的周期验证曲线：无法计算首达步数")
    else:
        n_reached = sum(1 for entry in runs if entry.get("reached"))
        lines.append(
            f"  {n_reached}/{len(runs)} 个运行在各自曲线范围内达标"
            "（未达标是删失，不是「步数=最后一步」）"
        )
        header_row = (
            f"  {'run':<36} {'mode':<12} {'target':>10} {'step':>10} "
            f"{'method':<18} {'censored@':>10} {'evalΔ':>8}"
        )
        lines.append(header_row)
        lines.append("  " + "-" * (len(header_row) - 2))
        for entry in runs:
            step_text = _format_number(entry.get("step"), ".1f")
            target_text = _format_number(entry.get("target"), ".4g")
            censored_text = (
                _format_number(entry.get("censored_at"), ".0f")
                if entry.get("censored_at") is not None
                else "-"
            )
            interval_text = (
                _format_number(entry.get("eval_interval_median"), ".0f")
                if entry.get("eval_interval_median") is not None
                else "NA"
            )
            lines.append(
                f"  {str(entry.get('run'))[:35]:<36} "
                f"{str(entry.get('mode'))[:11]:<12} {target_text:>10} "
                f"{step_text:>10} {str(entry.get('method') or '-')[:17]:<18} "
                f"{censored_text:>10} {interval_text:>8}"
            )
    for cell in as_sequence(report.get("cells")):
        if not isinstance(cell, Mapping):
            continue
        reach_rate = cell.get("reach_rate")
        rate_text = _format_number(reach_rate, ".0%") if reach_rate is not None else "NA"
        if cell.get("steps_mean") is not None:
            steps_text = f"，达标步数 Mean={_format_number(cell.get('steps_mean'), '.1f')}"
            if cell.get("steps_std") is not None:
                steps_text += f"±{_format_number(cell.get('steps_std'), '.1f')}"
        else:
            steps_text = "，无达标运行（条件步数不可得）"
        lines.append(
            f"  {cell.get('label')}: 达标 {cell.get('n_reached')}/"
            f"{cell.get('n_runs')}（{rate_text}）{steps_text}"
        )
    for pair in as_sequence(report.get("pairs")):
        if not isinstance(pair, Mapping) or not pair.get("available"):
            continue
        cells = list(as_sequence(pair.get("cells")))
        delta_text = _format_number(pair.get("mean_delta_steps"), "+.1f")
        p_text = (
            f"配对 t p={_format_number(pair.get('p_value'), '.3g')}"
            if pair.get("p_value") is not None
            else "配对 t 不可得"
        )
        sign_text = (
            f"，符号检验 p={_format_number(pair.get('sign_test_p_value'), '.3g')}"
            if pair.get("sign_test_p_value") is not None
            else ""
        )
        censoring_marker = " [differential-censoring]" if pair.get("differential_censoring") else ""
        lines.append(
            f"  {' → '.join(str(item) for item in cells)}: "
            f"Δ步数(后者-前者)={delta_text}，n={pair.get('n_pairs_both_reached')}"
            f"（{p_text}{sign_text}）{censoring_marker}"
        )
    lines.extend(f"  [warn] {caveat}" for caveat in as_sequence(report.get("caveats")))
    lines.extend(f"  [note] {advisory}" for advisory in as_sequence(report.get("advisories")))
    prereg = as_mapping(report.get("preregistration"))
    status = str(prereg.get("status") or "not_preregistered")
    if status == "consistent":
        lines.append("  预注册核对: OK（分析目标与训练前冻结的 time_to_quality 一致）")
    else:
        lines.extend(
            f"  [time-to-quality-prereg] [warn] {advisory}"
            for advisory in as_sequence(prereg.get("advisories"))
        )
    lines.append(f"  说明：{report.get('note')}")
    lines.append(
        "  解读边界：首达步数回答「多快到达目标质量」，与共同步数单点、"
        "时均损失、final 三者互为补充；目标本身的选择决定结论，必须与"
        "预注册一起声明；删失运行未进入步数统计，达标比例才是无删失偏差的第一读数"
    )
    return lines


__all__ = [
    "BASIS_ABSOLUTE",
    "BASIS_UNIGRAM_RELATIVE",
    "DERIVED_METRIC",
    "TIME_TO_QUALITY_SCHEMA",
    "first_passage_step",
    "format_time_to_quality_summary",
    "metric_is_lower_better",
    "resolve_run_targets",
    "run_time_to_quality_analysis",
    "validate_time_to_quality_options",
]
