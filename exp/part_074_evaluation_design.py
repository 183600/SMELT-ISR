from __future__ import annotations

# 评估窗口功效规划 + 预注册 data.evaluation_design 块
# （docs/data_processing_methodology_improvements_v2.md §8 的 P3 项，
# v5 §3 遗留清单承接；2026-12-11 批次 v6）。
#
# 动机：固定评估窗口（fixed_eval_batch）沿评估序列等间距排布，
# 窗口指标常随数据顺序渐变（主题相邻、同域块聚集），正自相关
# （window_lag1_autocorrelation）会让「把 n 个窗口当独立样本」的
# 标准误偏小、置信区间偏窄。分析层已有事后校正
# （_ar1_effective_windows：n_eff = n(1-ρ)/(1+ρ)，只放宽不收窄），
# 但设计层一直是空白：跑完才发现有效窗口数撑不起目标 CI 宽度，
# 只能追加运行或事后放宽声明——后者正是选择性报告的入口。
#
# 本模块把同一个 AR(1) 有效样本量模型搬到训练之前：
#
# 1. plan_evaluation_windows：给定评估 split 的合法窗口起点数、
#    目标 CI 半宽（相对口径）、试点估计的逐窗口相对 sd 与 ρ̂1，
#    反解达标所需的最少窗口数（并换算 --eval-batches），同时披露
#    「目标在该切分上是否可达」；规划模型与事后校正共用
#    _ar1_effective_windows，设计和分析不会各自持有一套口径；
# 2. 预注册 data.evaluation_design 块：训练前冻结设计输入
#    （target_ci_width / 试点统计量 / confidence），schema 校验
#    结构与取值域，训练入口用实际数据重算设计并核对——实际评估
#    窗口数少于所需时拒绝启动，声明 planned_eval_batches 与
#    命令行不一致时拒绝启动；
# 3. audit_evaluation_design_realized：最终评估后用实际逐窗口
#    损失复算 ρ̂1，与冻结的试点 ρ̂1 对照。实测自相关高于设计
#    假设、或实际窗口数低于设计所需时显式告警并给出修正后的
#    有效窗口数/膨胀因子——只披露，不改写任何已计算指标。
#
# 约束（与既有批次一致）：全部只读；默认关闭（不声明该预注册
# 块时行为完全不变）；JSON 字段只增不改；schema 以
# smelt-isr/evaluation-design(-audit)/v1 命名；不使用全局随机数。

import argparse
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ._helpers import _finite_float
from .part_011_metrics import (
    _EVAL_WINDOW_AUTOCORRELATION,
    _ar1_effective_windows,
    _lag1_autocorrelation,
)
from .part_019_diagnostics import _format_finite
from .part_025_statistics import _t_critical
from .part_033_preregistration_core import _preregistration_finite_number

# 该块参与规划/核对/审计的 schema 版本；字段变更时递增。
_EVALUATION_DESIGN_SCHEMA_VERSION = 1

# 预注册 data.evaluation_design 的键。前三个是设计输入（必填），
# 其余可选；未声明的键按默认值核对，不能靠漏写绕过冻结。
_EVALUATION_DESIGN_KEYS = (
    "target_ci_width",
    "pilot_window_sd_relative",
    "pilot_lag1_autocorrelation",
    "confidence",
    "min_effective_windows",
    "planned_eval_batches",
    "pilot_source",
    "note",
)

# 必填键：缺少任何一个，设计就冻结不了一个可核对的目标。
_EVALUATION_DESIGN_REQUIRED_KEYS = (
    "target_ci_width",
    "pilot_window_sd_relative",
    "pilot_lag1_autocorrelation",
)

_EVALUATION_DESIGN_DEFAULT_CONFIDENCE = 0.95

# 与分析层「有效窗口 < 3 不给 p 值」的纪律一致
# （_ar1_adjusted_mean_test 的 _MIN_SEEDS_FOR_STATS）：设计阶段
# 就不允许把有效窗口数规划到该线以下。
_EVALUATION_DESIGN_DEFAULT_MIN_EFFECTIVE = 3.0

# 规划的有效窗口数上限：目标过窄/sd 过大时，超过该上限的
# 「达标窗口数」对原型实验已无意义，直接判不可达并披露原因，
# 避免产出天量 --eval-batches 建议或长时间二分搜索。
_EVALUATION_DESIGN_MAX_EFFECTIVE_WINDOWS = 100_000.0


def evaluation_design_schema_error(block: object) -> Optional[str]:
    """校验预注册 ``data.evaluation_design`` 块的结构与取值域。

    只检查「块自身是否完整、可判定」；与当前命令行/数据的
    一致性由 ``preregistration_evaluation_design_error`` 在训练
    入口核对。结构错误必须在这里拦截：缺 ``target_ci_width``
    的块无法说明「多窄的区间才算达标」，缺试点统计量的块无法
    复算所需窗口数——两者都会让设计退化为事后说明。
    """
    if not isinstance(block, dict):
        return "data.evaluation_design 必须是对象"
    unknown = sorted(set(block) - set(_EVALUATION_DESIGN_KEYS))
    if unknown:
        return "data.evaluation_design 含未知键（拼写错误会让设计静默失效）: " + ", ".join(unknown)
    missing = [key for key in _EVALUATION_DESIGN_REQUIRED_KEYS if key not in block]
    if missing:
        return "data.evaluation_design 缺少必需字段: " + ", ".join(missing)
    for key in ("target_ci_width", "pilot_window_sd_relative"):
        error = _preregistration_finite_number(
            block[key],
            f"data.evaluation_design.{key}",
            minimum=0.0,
        )
        if error is not None:
            return error
        if float(block[key]) <= 0.0:
            return f"data.evaluation_design.{key} 必须是正数（相对口径的比例）"
    error = _preregistration_finite_number(
        block["pilot_lag1_autocorrelation"],
        "data.evaluation_design.pilot_lag1_autocorrelation",
        minimum=-1.0,
        maximum=1.0,
    )
    if error is not None:
        return error
    confidence = block.get("confidence", _EVALUATION_DESIGN_DEFAULT_CONFIDENCE)
    error = _preregistration_finite_number(
        confidence,
        "data.evaluation_design.confidence",
        minimum=0.0,
        maximum=1.0,
    )
    if error is not None:
        return error
    if not 0.5 < float(confidence) < 1.0:
        return (
            "data.evaluation_design.confidence 必须落在 (0.5, 1)"
            "（过低的置信水平等价于事后放宽判定标准）"
        )
    min_effective = block.get(
        "min_effective_windows",
        _EVALUATION_DESIGN_DEFAULT_MIN_EFFECTIVE,
    )
    error = _preregistration_finite_number(
        min_effective,
        "data.evaluation_design.min_effective_windows",
        minimum=0.0,
    )
    if error is not None:
        return error
    if float(min_effective) < 2.0:
        return (
            "data.evaluation_design.min_effective_windows 必须 >= 2"
            "（低于 2 个有效窗口的显著性声明没有可解释的自由度）"
        )
    planned_batches = block.get("planned_eval_batches")
    if planned_batches is not None and (
        isinstance(planned_batches, bool)
        or not isinstance(planned_batches, int)
        or planned_batches <= 0
    ):
        return (
            "data.evaluation_design.planned_eval_batches 必须是"
            "正整数（声明正式运行打算使用的 --eval-batches）"
        )
    for key in ("pilot_source", "note"):
        value = block.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            return (
                f"data.evaluation_design.{key} 必须是非空字符串（留空等于没有说明，删除该键即可）"
            )
    return None


def _evaluation_design_n_eff(
    n_windows: int,
    rho1: float,
) -> Optional[float]:
    """设计模型下的有效窗口数；与分析层共用同一实现。

    返回 None 表示 ρ̂1 ≈ 1（完全平滑的窗口序列）：AR(1) 有效
    窗口数退化为 1，任何目标宽度都不可达。设计层对任何
    0 < ρ̂1 < 1 都按 n_eff = n·(1-ρ)/(1+ρ) 折算（只放宽不收窄：
    ρ̂1 <= 0 时取 n）；_EVAL_WINDOW_AUTOCORRELATION 只是分析层
    的提示阈值，不改变设计层的有效窗口数与膨胀因子披露口径——
    设计和审计统一报告实际 √(n/n_eff)。
    """
    effective, _ = _ar1_effective_windows(int(n_windows), rho1)
    if rho1 >= 0.999:
        return None
    return float(effective)


def _evaluation_design_half_width(
    n_eff: float,
    sd_relative: float,
    alpha: float,
) -> Optional[float]:
    """AR(1) 模型下 n_eff 个有效窗口的相对 CI 半宽。

    se = s_rel / sqrt(n_eff)：膨胀因子 sqrt(n / n_eff) 与
    1/sqrt(n) 相乘后恰好只剩 1/sqrt(n_eff)，因此达标条件只依赖
    有效窗口数。t 临界值与分析层共用 _t_critical（对同一 p 值
    实现二分求根），设计承诺与事后检验不会各持一套分布。
    """
    if n_eff <= 1.0:
        return None
    critical = _t_critical(n_eff - 1.0, alpha)
    if critical is None:
        return None
    return float(critical) * float(sd_relative) / math.sqrt(n_eff)


def _evaluation_design_invalid_plan(reason: str) -> Dict[str, object]:
    return {
        "schema": (f"smelt-isr/evaluation-design/v{_EVALUATION_DESIGN_SCHEMA_VERSION}"),
        "achievable": False,
        "unachievable_reason": "invalid_inputs",
        "note": reason,
        "warnings": [],
    }


def _solve_required_windows(
    available_starts: int,
    target_ci_width: float,
    sd_relative: float,
    rho1: float,
    confidence: float,
    min_effective_windows: float,
) -> Dict[str, object]:
    """达标窗口数求解核心：规划与实测审计共用的唯一实现。

    达标条件 hw(n_eff) = t_{1-α/2, n_eff-1} * s_rel / sqrt(n_eff)
    ≤ target 对 n_eff 单调递减，直接在连续 n_eff 上二分求最小
    可行值，再按 AR(1) 有效窗口映射的精确逆映射回整数窗口数
    n = ceil(n_eff*(1+ρ)/(1-ρ))——任何 ρ>0 都要做该逆映射（与
    达标校验的 n_eff = n·(1-ρ)/(1+ρ) 互逆）。ci_inflation_at_required
    始终报告实际 √(n/n_eff)（effective < n 时；否则 1.0），与
    分析层提示阈值 0.3 解耦：阈值只用于文字提示，不改变数值
    口径。整数化只会让有效窗口数不变或更大，因此整数解必然
    仍达标；达标校验保留作数值边界的显式披露。
    """
    alpha = 1.0 - confidence
    solution: Dict[str, object] = {
        "achievable": False,
        "available_starts": int(available_starts),
    }
    if available_starts <= 0:
        solution["unachievable_reason"] = "eval_split_too_small"
        return solution
    if rho1 >= 0.999:
        solution["unachievable_reason"] = "pilot_autocorrelation_degenerate"
        return solution
    max_windows = min(
        int(available_starts),
        int(_EVALUATION_DESIGN_MAX_EFFECTIVE_WINDOWS),
    )
    # AR(1) 有效窗口映射 n_eff = n·(1-ρ)/(1+ρ) 的精确逆：规划
    # n = ceil(n_eff·(1+ρ)/(1-ρ)) 后，同一 ρ 下的有效窗口数恰为
    # n_eff，达标校验必然通过。任何 ρ>0 都必须做逆映射，否则达标
    # 校验（用同一 AR(1) 公式折算有效窗口）会误报
    # integer_rounding_unresolved；0.3 阈值只是分析层的文字提示，
    # 不改变这里的映射或下方实际膨胀因子的披露。
    ratio = (1.0 + rho1) / (1.0 - rho1) if rho1 > 0.0 else 1.0
    lower_eff = max(float(min_effective_windows), 1.0 + 1e-9)
    upper_eff = _evaluation_design_n_eff(max_windows, rho1)
    if upper_eff is None or upper_eff <= lower_eff:
        solution["unachievable_reason"] = (
            "pilot_autocorrelation_degenerate"
            if upper_eff is not None and upper_eff <= 1.0
            else "target_unreachable_within_available_starts"
        )
        return solution
    upper_eff = min(upper_eff, _EVALUATION_DESIGN_MAX_EFFECTIVE_WINDOWS)
    lower_width = _evaluation_design_half_width(lower_eff, sd_relative, alpha)
    upper_width = _evaluation_design_half_width(upper_eff, sd_relative, alpha)
    if upper_width is None or (lower_width is not None and lower_width <= target_ci_width):
        required_eff = lower_eff
    elif upper_width > target_ci_width:
        solution["unachievable_reason"] = "target_unreachable_within_available_starts"
        solution["max_evaluable_windows"] = int(max_windows)
        solution["expected_ci_half_width_at_max"] = upper_width
        return solution
    else:
        low = lower_eff
        high = upper_eff
        for _ in range(100):
            mid = 0.5 * (low + high)
            width = _evaluation_design_half_width(mid, sd_relative, alpha)
            if width is None or width > target_ci_width:
                low = mid
            else:
                high = mid
            if high - low <= 1e-6:
                break
        required_eff = high
    required_windows = max(
        int(math.ceil(required_eff * ratio)),
        int(math.ceil(lower_eff * ratio)),
    )
    required_windows = min(required_windows, int(available_starts))
    effective_at_required = _evaluation_design_n_eff(required_windows, rho1)
    width_at_required = (
        _evaluation_design_half_width(effective_at_required, sd_relative, alpha)
        if effective_at_required is not None
        else None
    )
    if effective_at_required is None or (
        width_at_required is None or width_at_required > target_ci_width
    ):
        # 整数化向上取整后仍超目标只可能来自 ρ̂1≈1 的数值边界；
        # 显式披露，不假装达标。
        solution["unachievable_reason"] = "integer_rounding_unresolved"
        solution["required_windows_candidate"] = required_windows
        solution["expected_ci_half_width_at_required"] = width_at_required
        return solution
    naive_width = _evaluation_design_half_width(float(required_windows), sd_relative, alpha)
    inflation = 1.0
    if (
        effective_at_required is not None
        and effective_at_required > 0.0
        and effective_at_required < float(required_windows)
    ):
        # 始终披露实际方差膨胀因子 sqrt(n/n_eff)：规划阶段 0<ρ<0.3
        # 已按 AR(1) 放大所需窗口数，若这里仍写 1.0 会与
        # expected_ci_half_width_* 之差自相矛盾（T3-1）。
        inflation = math.sqrt(float(required_windows) / effective_at_required)
    solution.update(
        {
            "achievable": True,
            "required_effective_windows": float(required_eff),
            "required_windows": int(required_windows),
            "required_eval_batches": None,
            "effective_windows_at_required": effective_at_required,
            "expected_ci_half_width_at_required": width_at_required,
            "expected_ci_half_width_no_adjustment": naive_width,
            "ci_inflation_at_required": inflation,
        }
    )
    return solution


def plan_evaluation_windows(
    eval_split_bytes: int,
    seq_len: int,
    batch_size: int,
    target_ci_width: float,
    pilot_window_sd_relative: float,
    pilot_lag1_autocorrelation: float,
    confidence: float = _EVALUATION_DESIGN_DEFAULT_CONFIDENCE,
    min_effective_windows: float = (_EVALUATION_DESIGN_DEFAULT_MIN_EFFECTIVE),
) -> Dict[str, object]:
    """评估窗口功效规划：由目标 CI 半宽反解最少窗口数。

    输入全部来自训练前可冻结的量：评估 split 的字节数决定合法
    窗口起点上限（fixed_eval_batch 的 num_starts = 字节数 -
    seq_len，窗口不重复起点）；逐窗口相对 sd 与 ρ̂1 来自试点
    运行（eval_windows.json 逐窗口损失或跨运行窗口配对差值）。
    输出写进预注册 ``data.evaluation_design`` 后由训练入口复核。

    口径与边界：

    - 目标宽度与 sd 都是**相对口径**（相对窗口统计量均值），
      与 --compare 的 min_effect / equivalence_margin 同一单位；
    - 规划模型只覆盖「窗口数不足导致的区间过宽」，不修正
      选型偏差（checkpoint 按 val 指标挑选）与种子间波动
      （后者由预注册 power 块管理）；
    - ρ̂1 > 0 时按 AR(1) 有效窗口模型规划所需窗口数
      n = ceil(n_eff·(1+ρ)/(1-ρ))，并始终披露实际膨胀因子
      √(n/n_eff)；_EVAL_WINDOW_AUTOCORRELATION (0.3) 只是分析层
      的提示阈值，不会让设计层「低于阈值就不调整」。设计承诺
      与实测审计的 realized.ci_inflation 同口径：任何正 ρ̂1 都会
      在窗口数与半宽上体现，实测 ρ̂1 高于试点假设时由 realized
      审计显式披露；
    - 不可达（起点不足、ρ̂1 ≈ 1、t 临界值不存在）时给出原因，
      不输出无法兑现的「建议窗口数」。
    """
    try:
        split_bytes = int(eval_split_bytes)
        window_bytes = int(seq_len)
        windows_per_batch = int(batch_size)
    except (TypeError, ValueError, OverflowError):
        return _evaluation_design_invalid_plan("eval_split_bytes / seq_len / batch_size 必须是整数")
    if split_bytes <= 0 or window_bytes <= 0:
        return _evaluation_design_invalid_plan("评估 split 字节数与 seq_len 必须为正")
    if windows_per_batch <= 0:
        return _evaluation_design_invalid_plan("batch_size 必须为正整数")
    sd_relative = _finite_float(pilot_window_sd_relative)
    if sd_relative is None or sd_relative <= 0.0:
        return _evaluation_design_invalid_plan("pilot_window_sd_relative 必须是正数")
    rho_value = _finite_float(pilot_lag1_autocorrelation)
    if rho_value is None or not -1.0 <= rho_value <= 1.0:
        return _evaluation_design_invalid_plan("pilot_lag1_autocorrelation 必须落在 [-1, 1]")
    level = _finite_float(confidence)
    if level is None or not 0.5 < level < 1.0:
        return _evaluation_design_invalid_plan("confidence 必须落在 (0.5, 1)")
    min_effective = _finite_float(min_effective_windows)
    if min_effective is None or min_effective < 2.0:
        return _evaluation_design_invalid_plan("min_effective_windows 必须 >= 2")
    if float(target_ci_width) <= 0.0 or not math.isfinite(float(target_ci_width)):
        return _evaluation_design_invalid_plan("target_ci_width 必须是正的有限数")
    available_starts = max(0, split_bytes - window_bytes)
    inputs: Dict[str, object] = {
        "eval_split_bytes": split_bytes,
        "seq_len": window_bytes,
        "batch_size": windows_per_batch,
        "target_ci_width": float(target_ci_width),
        "pilot_window_sd_relative": sd_relative,
        "pilot_lag1_autocorrelation": rho_value,
        "confidence": level,
        "min_effective_windows": min_effective,
    }
    plan: Dict[str, object] = {
        "schema": (f"smelt-isr/evaluation-design/v{_EVALUATION_DESIGN_SCHEMA_VERSION}"),
        "inputs": inputs,
        "available_starts": available_starts,
        "ar1_model": {
            "formula": "n_eff = n*(1-rho)/(1+rho)",
            "adjustment_threshold": _EVAL_WINDOW_AUTOCORRELATION,
            "note": (
                "与分析层 _ar1_effective_windows 同一有效窗口实现："
                "任何 0<rho<1 都按 n*(1-rho)/(1+rho) 折算并披露实际"
                "膨胀因子 sqrt(n/n_eff)（只放宽不收窄，负相关不用于"
                "收窄）；adjustment_threshold 仅是分析层的提示阈值，"
                "不改变设计层数值口径"
            ),
        },
        "warnings": [],
    }
    solution = _solve_required_windows(
        available_starts,
        float(target_ci_width),
        sd_relative,
        rho_value,
        level,
        min_effective,
    )
    plan.update(
        {key: value for key, value in solution.items() if key not in ("required_eval_batches",)}
    )
    if not solution.get("achievable"):
        plan["note"] = {
            "eval_split_too_small": (
                "评估 split 没有任何合法窗口起点（字节数 <= seq_len）；"
                "增大 val_fraction 或换更长的语料"
            ),
            "pilot_autocorrelation_degenerate": (
                "试点 ρ̂1 ≈ 1（完全平滑的窗口序列）：AR(1) 有效窗口数"
                "退化为 1，任何目标宽度都不可达；请检查试点统计量是否"
                "来自常数/退化序列"
            ),
            "target_unreachable_within_available_starts": (
                "在该切分的可用起点内，即使取遍全部窗口也达不到目标"
                "CI 半宽；请放宽 target_ci_width、增大 val_fraction，"
                "或核对试点 sd/ρ̂1 是否来自可比的口径"
            ),
            "integer_rounding_unresolved": (
                "整数化后仍无法满足目标（数值边界）；请微调目标宽度或试点输入后重算"
            ),
            "invalid_inputs": plan.get("note"),
        }.get(
            str(solution.get("unachievable_reason")),
            "目标在该切分上不可达",
        )
        return plan
    required_windows = int(solution["required_windows"])
    required_batches = int(math.ceil(required_windows / windows_per_batch))
    plan["required_eval_batches"] = required_batches
    if required_batches * windows_per_batch > available_starts:
        plan["warnings"].append(
            f"所需 --eval-batches={required_batches} 的名义窗口数"
            f"（{required_batches * windows_per_batch}）超过合法起点"
            f"（{available_starts}）：fixed_eval_batch 会去重到"
            "无重复起点，实际窗口数以 required_windows 为准"
        )
    plan["note"] = (
        "required_windows 是达到目标 CI 半宽的最少窗口数"
        "（AR(1) 有效样本量模型，与分析层事后校正同一实现）；"
        "expected_ci_half_width_no_adjustment 是同窗口数下忽略"
        "自相关会声称的宽度——两者之差就是「不规划自相关」的"
        "乐观偏差"
    )
    return plan


def evaluation_design_mode_error(args: argparse.Namespace) -> Optional[str]:
    """校验 ``--plan-evaluation-windows`` 与设计输入旗标的搭配。

    规划是训练前的只读准备证据：不能与训练/评估/只读入口混用
    （混用时其中一个入口会被静默忽略）；设计输入缺失时规划
    无法冻结，缺一项都直接拒绝，不静默用默认值顶替——试点
    统计量是设计的核心声明，默认值会让「看起来冻结了」的
    设计实际上从未被声明过。
    """
    if not bool(getattr(args, "plan_evaluation_windows", False)):
        used = [
            flag
            for flag, value in (
                (
                    "--eval-design-target-ci-width",
                    getattr(args, "eval_design_target_ci_width", None),
                ),
                (
                    "--eval-design-pilot-sd-relative",
                    getattr(args, "eval_design_pilot_sd_relative", None),
                ),
                (
                    "--eval-design-pilot-lag1",
                    getattr(args, "eval_design_pilot_lag1", None),
                ),
                (
                    "--eval-design-pilot-source",
                    getattr(args, "eval_design_pilot_source", None),
                ),
            )
            if value is not None
        ]
        if used:
            return (
                " / ".join(used) + " 只能配合 --plan-evaluation-windows 使用："
                "它们是规划模式的声明输入，单独传入不会参与任何"
                "训练或评估"
            )
        return None
    conflicts = [
        flag
        for flag, active in (
            ("--compare", getattr(args, "compare", None) is not None),
            (
                "--final-test-comparison",
                getattr(args, "final_test_comparison", None) is not None,
            ),
            (
                "--evaluate-test",
                bool(getattr(args, "evaluate_test", False)),
            ),
            ("--resume", getattr(args, "resume", None) is not None),
            ("--sanity-only", bool(getattr(args, "sanity_only", False))),
            (
                "--statistical-baseline",
                bool(getattr(args, "statistical_baseline", False)),
            ),
            (
                "--suite-modes",
                getattr(args, "suite_modes", None) is not None,
            ),
            (
                "--suite-ablation",
                bool(getattr(args, "suite_ablation", False)),
            ),
            (
                "--suite-baseline-tuning",
                bool(getattr(args, "suite_baseline_tuning", False)),
            ),
            (
                "--suite-cleaning-ablation",
                bool(getattr(args, "suite_cleaning_ablation", False)),
            ),
            ("--plan-design", bool(getattr(args, "plan_design", False))),
            (
                "--design-readiness",
                bool(getattr(args, "design_readiness", False)),
            ),
            (
                "--write-data-plan",
                getattr(args, "write_data_plan", None) is not None,
            ),
            (
                "--check-data-plan",
                getattr(args, "check_data_plan", None) is not None,
            ),
            (
                "--write-data-manifest",
                getattr(args, "write_data_manifest", None) is not None,
            ),
            (
                "--data-manifest",
                getattr(args, "data_manifest", None) is not None,
            ),
        )
        if active
    ]
    if conflicts:
        return (
            "--plan-evaluation-windows 是只读规划入口，不能与以下"
            "训练/评估/只读入口同时使用: " + ", ".join(conflicts)
        )
    if getattr(args, "data", None) is None:
        return "--plan-evaluation-windows 需要 --data：窗口数取决于评估 split 的实际字节数"
    missing = [
        flag
        for flag, value in (
            (
                "--eval-design-target-ci-width",
                getattr(args, "eval_design_target_ci_width", None),
            ),
            (
                "--eval-design-pilot-sd-relative",
                getattr(args, "eval_design_pilot_sd_relative", None),
            ),
            (
                "--eval-design-pilot-lag1",
                getattr(args, "eval_design_pilot_lag1", None),
            ),
        )
        if value is None
    ]
    if missing:
        return (
            "--plan-evaluation-windows 需要显式给出 "
            + ", ".join(missing)
            + "：目标 CI 宽度与试点统计量是设计声明，缺失时不能"
            "静默使用默认值"
        )
    for flag, value, low, high, inclusive_low in (
        (
            "--eval-design-target-ci-width",
            getattr(args, "eval_design_target_ci_width", None),
            0.0,
            None,
            False,
        ),
        (
            "--eval-design-pilot-sd-relative",
            getattr(args, "eval_design_pilot_sd_relative", None),
            0.0,
            None,
            False,
        ),
        (
            "--eval-design-pilot-lag1",
            getattr(args, "eval_design_pilot_lag1", None),
            -1.0,
            1.0,
            True,
        ),
    ):
        number = _finite_float(value)
        # -1 是合法 lag-1 自相关（完全交替序列）：schema 与
        # plan_evaluation_windows 都按闭区间 [-1, 1] 接受，CLI 必须
        # 与之同口径；target_ci_width/sd 仍要求严格正数。
        lower_invalid = number is None or (
            number < low if inclusive_low else number <= low
        )
        if lower_invalid or (high is not None and number > high):
            if inclusive_low and high is not None:
                bound = f"[{low:g}, {high:g}]"
            elif high is not None:
                bound = f"({low:g}, {high:g}]"
            else:
                bound = f"(> {low:g}]"
            return f"{flag}={value!r} 必须落在 {bound}"
    level = _finite_float(getattr(args, "eval_design_confidence", None))
    if level is None or not 0.5 < level < 1.0:
        return "--eval-design-confidence 必须落在 (0.5, 1)"
    min_effective = _finite_float(getattr(args, "eval_design_min_effective_windows", None))
    if min_effective is None or min_effective < 2.0:
        return "--eval-design-min-effective-windows 必须 >= 2"
    return None


def build_evaluation_design_plan_from_args(
    args: argparse.Namespace,
    dataset: object,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """从规划模式的命令行与真实数据管线生成设计计划与预注册块。

    使用与训练入口完全相同的数据管线构造数据集（切分比例、
    群组分隔符、清洗开关全部一致），因此 ``available_starts``
    与正式运行的 fixed_eval_batch 口径逐位一致；切分改变后
    重算出的窗口数随之改变，设计块必须随新切分重新冻结。
    块里的 ``planned_eval_batches`` 按求解结果预填，训练入口会
    逐字核对它与 --eval-batches 一致。
    """
    val_bytes = int(len(getattr(dataset, "val")))
    seq_len = int(getattr(dataset, "seq_len"))
    plan = plan_evaluation_windows(
        val_bytes,
        seq_len,
        int(getattr(args, "batch_size", 1)),
        float(args.eval_design_target_ci_width),
        float(args.eval_design_pilot_sd_relative),
        float(args.eval_design_pilot_lag1),
        confidence=float(args.eval_design_confidence),
        min_effective_windows=float(args.eval_design_min_effective_windows),
    )
    block: Dict[str, object] = {
        "target_ci_width": float(args.eval_design_target_ci_width),
        "pilot_window_sd_relative": float(args.eval_design_pilot_sd_relative),
        "pilot_lag1_autocorrelation": float(args.eval_design_pilot_lag1),
        "confidence": float(args.eval_design_confidence),
        "min_effective_windows": float(args.eval_design_min_effective_windows),
    }
    if getattr(args, "eval_design_pilot_source", None):
        block["pilot_source"] = str(args.eval_design_pilot_source)
    if plan.get("achievable") and plan.get("required_eval_batches"):
        block["planned_eval_batches"] = int(plan["required_eval_batches"])
    return plan, block


def preregistration_evaluation_design_error(
    block: object,
    args: argparse.Namespace,
    dataset: object,
) -> Optional[str]:
    """训练入口核对预注册 ``data.evaluation_design`` 与本次运行。

    三道核对全部基于真实数据集与真实命令行：

    1. 结构与取值域（同一 schema 函数，防绕过）；
    2. 用冻结的设计输入 + 实际 val 切分重算规划：目标在该
       切分上不可达、或实际评估窗口数少于所需窗口数时拒绝
       启动——「冻结了设计却用更少的窗口跑」会让目标 CI 宽度
       从一开始就不成立，这必须发生在训练前而不是写论文时；
    3. 声明了 ``planned_eval_batches`` 时与 ``--eval-batches``
       逐字核对：设计冻结后偷偷缩小评估窗口集合与改数据指纹
       同属协议替换。

    未声明该块（None/缺失）时返回 None：评估设计规划是自愿
    采纳的增强协议，旧预注册不受影响。
    """
    if block is None:
        return None
    schema_error = evaluation_design_schema_error(block)
    if schema_error is not None:
        return schema_error
    if not isinstance(block, dict):
        return "evaluation_design 块必须是对象（dict）"
    val_bytes = int(len(getattr(dataset, "val")))
    seq_len = int(getattr(dataset, "seq_len"))
    batch_size = int(getattr(args, "batch_size", 0) or 0)
    if batch_size <= 0:
        return "--batch-size 必须为正整数（评估窗口换算需要）"
    plan = plan_evaluation_windows(
        val_bytes,
        seq_len,
        batch_size,
        float(block["target_ci_width"]),
        float(block["pilot_window_sd_relative"]),
        float(block["pilot_lag1_autocorrelation"]),
        confidence=float(block.get("confidence", _EVALUATION_DESIGN_DEFAULT_CONFIDENCE)),
        min_effective_windows=float(
            block.get(
                "min_effective_windows",
                _EVALUATION_DESIGN_DEFAULT_MIN_EFFECTIVE,
            )
        ),
    )
    if not plan.get("achievable"):
        return (
            "预注册 data.evaluation_design 在当前 val 切分上不可达"
            f"（{plan.get('unachievable_reason')}）：{plan.get('note')}；"
            "评估设计不能在冻结后悄悄放弃，如需新设计请重新预注册"
        )
    required_windows = int(plan["required_windows"])
    required_batches = int(plan["required_eval_batches"])
    available_starts = int(plan["available_starts"])
    requested_windows = batch_size * int(getattr(args, "eval_batches", 0) or 0)
    effective_windows = min(requested_windows, available_starts)
    if effective_windows < required_windows:
        return (
            "预注册 data.evaluation_design 要求至少 "
            f"{required_windows} 个评估窗口（--eval-batches>="
            f"{required_batches}），当前 --eval-batches × "
            f"--batch-size 只提供 {effective_windows} 个（合法起点"
            f"共 {available_starts} 个）：冻结设计后不得用更少的"
            "评估窗口运行；如需缩减评估协议请重新预注册"
        )
    declared_batches = block.get("planned_eval_batches")
    if declared_batches is not None:
        current_batches = int(getattr(args, "eval_batches", 0) or 0)
        if int(declared_batches) != current_batches:
            return (
                "预注册 data.evaluation_design.planned_eval_batches="
                f"{declared_batches} 与当前 --eval-batches="
                f"{current_batches} 不一致：评估窗口集合由 "
                "batch_size × eval_batches 决定，冻结后不得替换"
            )
    return None


def audit_evaluation_design_realized(
    block: object,
    window_losses: Sequence[object],
    available_starts: Optional[int] = None,
) -> Dict[str, object]:
    """最终评估后核对「实测窗口序列」与冻结的评估设计。

    输入是最终评估的逐窗口损失（eval_windows.json 的 windows
    列表，同一前向记录，不重新评估）。核对三件事：

    - 实测 ρ̂1 是否高于冻结的试点假设：是则按统一 AR(1) 有效窗口
      模型披露修正后的有效窗口数与膨胀因子 √(n/n_eff)——设计的
      达标承诺建立在试点 ρ̂1 上，实测更高意味着已交付的有效窗口
      数与 CI 半宽偏离设计假设；实测 ρ̂1 跨过分析层提示阈值
      （_EVAL_WINDOW_AUTOCORRELATION）时升级为
      autocorrelation_exceeds_design 并明确披露「实际 CI 比设计
      目标更宽」，低于阈值时仍披露实际膨胀因子与半宽变化，只记
      警告备查、不虚报违规；
    - 实际窗口数是否达到冻结设计所需的窗口数（重算规划）；
    - 实测序列自身的 AR(1) 调整后相对 CI 半宽，作为「该运行
      实际交付的评估精度」的直接证据（与设计目标同口径对照）。

    只读：不改写任何已计算指标，不参与任何硬门判定；结论
    随 evaluation_design_audit.json / config.json 归档。
    """
    losses = [float(value) for value in window_losses if _finite_float(value) is not None]
    audit: Dict[str, object] = {
        "schema": (f"smelt-isr/evaluation-design-audit/v{_EVALUATION_DESIGN_SCHEMA_VERSION}"),
        "n_windows_realized": len(losses),
        "warnings": [],
    }
    if not isinstance(block, dict):
        audit["status"] = "invalid_block"
        audit["ok"] = False
        audit["note"] = "预注册 evaluation_design 块损坏，无法核对"
        return audit
    declared_rho = _finite_float(block.get("pilot_lag1_autocorrelation"))
    declared_target = _finite_float(block.get("target_ci_width"))
    declared_confidence = float(block.get("confidence", _EVALUATION_DESIGN_DEFAULT_CONFIDENCE))
    audit["declared"] = {
        "target_ci_width": declared_target,
        "pilot_window_sd_relative": _finite_float(block.get("pilot_window_sd_relative")),
        "pilot_lag1_autocorrelation": declared_rho,
        "confidence": declared_confidence,
    }
    if len(losses) < 4:
        audit["status"] = "insufficient_windows"
        audit["ok"] = False
        audit["note"] = (
            "有效窗口记录不足 4 条，无法估计实测 ρ̂1；评估设计审计不可用（不改变任何已计算指标）"
        )
        return audit
    values = torch.tensor(losses, dtype=torch.float64)
    realized_rho = _lag1_autocorrelation(values)
    realized_eff: Optional[float] = None
    realized_inflation = 1.0
    if realized_rho is not None:
        realized_eff, _ = _ar1_effective_windows(len(losses), realized_rho)
    if realized_eff is not None and 0.0 < realized_eff < float(len(losses)):
        # 披露口径与规划端一致：始终给出实际 sqrt(n/n_eff)，不再因
        # ρ̂1 低于 0.3 而强制写 1.0（T3-1）。
        realized_inflation = math.sqrt(float(len(losses)) / realized_eff)
    mean_loss = _finite_float(values.mean().item())
    sd_loss = _finite_float(values.std(unbiased=True).item())
    sd_relative = None
    if mean_loss is not None and sd_loss is not None and mean_loss != 0.0:
        try:
            sd_relative = sd_loss / abs(mean_loss)
        except OverflowError:
            sd_relative = None
        if sd_relative is not None and not math.isfinite(sd_relative):
            sd_relative = None
    realized_width = None
    naive_width = None
    if realized_eff is not None and sd_relative is not None:
        realized_width = _evaluation_design_half_width(
            realized_eff, sd_relative, 1.0 - declared_confidence
        )
        naive_width = _evaluation_design_half_width(
            float(len(losses)), sd_relative, 1.0 - declared_confidence
        )
    audit["realized"] = {
        "lag1_autocorrelation": realized_rho,
        "effective_windows": realized_eff,
        "ci_inflation": realized_inflation,
        "window_sd_relative": sd_relative,
        "expected_ci_half_width_ar1": realized_width,
        "expected_ci_half_width_no_adjustment": naive_width,
    }
    warnings: List[str] = []
    status = "consistent"
    if realized_rho is None:
        status = "insufficient_windows"
        warnings.append(
            "实测窗口序列无法估计 ρ̂1（不足 4 条/非有限/零方差）；不能宣称满足冻结设计的自相关假设"
        )
    elif (
        declared_rho is not None
        and realized_rho > float(declared_rho)
        and realized_rho >= _EVAL_WINDOW_AUTOCORRELATION
    ):
        # 实测 ρ̂1 跨过分析层提示阈值时升级状态：此时膨胀明显超出
        # 试点假设，直接按「实测自相关高于设计」披露。低于阈值但
        # 仍高于试点假设的漂移走下一分支：按统一 AR(1) 模型披露实际
        # 膨胀因子并记录备查，实际半宽是否超目标由下方 realized_width
        # 检查独立判定，不再声称「CI 宽度不受影响」。
        status = "autocorrelation_exceeds_design"
        warnings.append(
            f"实测 ρ̂1={realized_rho:.3f} 高于冻结设计的试点假设 "
            f"{declared_rho:.3f}：实际有效窗口数 "
            f"{realized_eff:.1f}、膨胀因子 "
            f"{realized_inflation:.2f}；实际 CI 比设计目标更宽，"
            "应在报告中披露，必要时以新试点重新预注册"
        )
    elif declared_rho is not None and realized_rho > float(declared_rho):
        warnings.append(
            f"实测 ρ̂1={realized_rho:.3f} 高于冻结设计的试点假设 "
            f"{declared_rho:.3f}，但仍低于分析层提示阈值 "
            f"{_EVAL_WINDOW_AUTOCORRELATION}：按统一 AR(1) 有效窗口"
            f"模型，实测 {len(losses)} 个窗口折算为有效窗口 "
            f"{realized_eff:.1f} 个、半宽膨胀因子 "
            f"{realized_inflation:.2f}；规划与实测审计同口径披露该"
            "差异（记录备查）"
        )
    # 用冻结的设计输入 + 实际起点数重算所需窗口数，核对本次
    # 实际窗口数是否达标（与训练入口同一求解核心）。
    required_windows: Optional[int] = None
    declared_sd = _finite_float(block.get("pilot_window_sd_relative"))
    if (
        declared_target is not None
        and declared_sd is not None
        and declared_rho is not None
        and available_starts is not None
        and int(available_starts) > 0
    ):
        solution = _solve_required_windows(
            int(available_starts),
            float(declared_target),
            float(declared_sd),
            float(declared_rho),
            declared_confidence,
            float(
                block.get(
                    "min_effective_windows",
                    _EVALUATION_DESIGN_DEFAULT_MIN_EFFECTIVE,
                )
            ),
        )
        if solution.get("achievable"):
            required_windows = int(solution["required_windows"])
    audit["required_windows"] = required_windows
    audit["available_starts"] = int(available_starts) if available_starts is not None else None
    if required_windows is not None and len(losses) < required_windows:
        if status == "consistent":
            status = "windows_below_design"
        warnings.append(
            f"实际评估窗口数 {len(losses)} 低于冻结设计所需的 "
            f"{required_windows} 个：本次运行未满足预注册的评估"
            "精度设计（不改变已计算指标，但不得声称达到目标 CI 宽度）"
        )
    if (
        declared_target is not None
        and realized_width is not None
        and realized_width > float(declared_target)
        and status == "consistent"
    ):
        status = "width_exceeds_design"
        warnings.append(
            f"实测 AR(1) 调整后相对 CI 半宽 ≈{realized_width:.4g} "
            f"高于冻结目标 {declared_target:.4g}：试点统计量低估了"
            "本次运行的实际波动；披露该差距，勿按设计目标解释区间"
        )
    audit["status"] = status
    audit["ok"] = status == "consistent"
    audit["warnings"] = warnings
    audit["note"] = (
        "实测审计只披露设计与现实的差距，不改写任何已计算指标；"
        "realized.expected_ci_half_width_ar1 是按实测 ρ̂1 与逐窗口"
        "损失复算的相对半宽，与设计目标同口径可直接对照"
    )
    return audit


def format_evaluation_design_summary(
    plan: Dict[str, object],
) -> List[str]:
    """评估窗口设计的一行式摘要（规划模式打印）。"""
    lines: List[str] = []
    inputs = plan.get("inputs") or {}
    if plan.get("achievable"):
        lines.append(
            "[eval-design] 可达：需要至少 "
            f"{plan.get('required_windows')} 个评估窗口"
            f"（--eval-batches >= {plan.get('required_eval_batches')}，"
            f"每批 {inputs.get('batch_size')} 个窗口）"
        )
        lines.append(
            "[eval-design] 目标 CI 半宽 "
            f"{_format_finite(inputs.get('target_ci_width'), 'g')}"
            f"；在所需窗口数下的预期半宽 "
            f"{_format_finite(plan.get('expected_ci_half_width_at_required'), 'g')}"
            "（忽略自相关同窗口数会声称 "
            f"{_format_finite(plan.get('expected_ci_half_width_no_adjustment'), 'g')}"
            "）"
        )
        lines.append(
            "[eval-design] 有效窗口数 "
            f"{_format_finite(plan.get('effective_windows_at_required'), '.1f')}"
            f"，AR(1) 膨胀因子 "
            f"{_format_finite(plan.get('ci_inflation_at_required'), '.2f')}"
            f"（合法起点 {plan.get('available_starts')} 个）"
        )
    else:
        lines.append(
            f"[eval-design] 不可达（{plan.get('unachievable_reason')}）：{plan.get('note')}"
        )
    for warning in plan.get("warnings") or []:
        lines.append(f"[eval-design] [warn] {warning}")
    return lines


def format_evaluation_design_audit_summary(
    audit: Dict[str, object],
) -> List[str]:
    """实测评估设计审计的一行式摘要（训练结束打印）。"""
    lines: List[str] = []
    status = audit.get("status")
    realized = audit.get("realized") or {}
    if status == "consistent":
        lines.append(
            "[eval-design] 实测核对一致：n="
            f"{audit.get('n_windows_realized')}，"
            "ρ̂1="
            f"{_format_finite(realized.get('lag1_autocorrelation'), '.3f')}"
            "，AR(1) 调整后相对 CI 半宽 ≈"
            f"{_format_finite(realized.get('expected_ci_half_width_ar1'), 'g')}"
        )
    else:
        lines.append(f"[eval-design] [warn] 实测核对未完全满足设计（{status}）")
    for warning in audit.get("warnings") or []:
        lines.append(f"[eval-design] [warn] {warning}")
    return lines
