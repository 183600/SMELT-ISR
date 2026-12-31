"""分析计划覆盖审计（结果分析的方法学自检）。

本模块回答一个统计报告通常不回答的问题：**这份结论是用什么方法
得到的，哪些方法学保障没有生效**。

统计量本身（p 值、置信区间、效应量）只说明「在给定口径下数据与
零假设有多不相容」，不说明口径本身是否事先声明、是否可归因、是否
经得起多重比较与选择性停止的校正。本模块把分析期实际生效的
方法学保障逐项审计成机器可读记录，随 ``comparison_analysis.json``
落盘，使读者能判断结论的证据等级，而不是只看显著性。

审计维度（每一项给出 ``status`` / ``severity`` / ``evidence`` /
``message`` / ``remedy``）：

===========================  ==========================================
维度                          对应的方法学保障
===========================  ==========================================
``preregistration``          分析集合与训练前预注册的确证单元一致
``hypothesis_alignment``     方向与最小效应是事先声明的
``baseline_selection``       对照基线是事先声明的（防 baseline shopping）
``equivalence_margin``       TOST 等价界是事先声明的（防事后放宽）
``controlled_variables``     受控变量逐项一致，结论可归因
``provenance``               代码/环境/数据来源同源
``multiplicity``             多重比较有层级化 FWER/FDR 控制
``equivalence_testing``      区分「无差异」与「证据不足」
``power``                    观测效应的功效达到目标
``blinding``                 分析期偏好被匿名化阻断
``negative_controls``        分析管线本身有置换零分布校验
``sequential_correction``    重复查看结果的 I 类错误膨胀被校正
``multiverse``               残余分析者自由度被多重宇宙分析量化
``meta_analysis``            跨套件异质性被量化
``null_results``             零结果被显性登记（防文件柜效应）
``run_integrity``            运行完整、无失败/数值污染
``effect_calibration``       效应量标签经过领域校准（防通用阈值误读）
``curve_phenotypes``         收敛表型异质性被量化（防把收敛时机差异当方法差异）
``type_sm_error``            显著结论的符号/量级可信度被量化（防把显著性选择下的夸大读成真实幅度）
``seed_stability``           结论对种子抽样的敏感性被穷举量化（防把「恰好抽到的种子」当成稳定结论）
``resampling_adequacy``      bootstrap 区间边界的蒙特卡洛误差被量化（防把重分噪声当成统计证据）
``time_to_quality``          收敛速度用预注册目标的首达步数量化（防把「看到曲线后挑的里程碑」当成速度证据）
``trajectory_analysis``      训练轨迹效应量演化被描述（防只看终点、把「过程一致」误读成「终点偶然显著」）
===========================  ==========================================

结论强度分级：

- ``confirmatory``：无 blocking/major 缺口，可作确证结论；
- ``supportive``：无 blocking 缺口，但存在 major 缺口，结论有支撑
  但不足以独立成立；
- ``exploratory``：存在 blocking 缺口，结论只能作探索性证据。

本模块是 exec 组合的 ``exp/part_*.py`` 拆分文件之外的独立可导入
模块，ruff 与 mypy 都会检查这里的代码。
"""

from collections.abc import Mapping
from typing import Any

from exp._helpers import _finite_float, _format_finite
from exp.analysis._coerce import as_mapping, as_sequence
from exp.part_022_comparison_protocol import _TARGET_POWER
from exp.part_076_comparison_family import report_unique_contrasts

ANALYSIS_COVERAGE_SCHEMA = "smelt-isr/analysis-plan-coverage/v1"

STATUS_APPLIED = "applied"
STATUS_PARTIAL = "partial"
STATUS_MISSING = "missing"
STATUS_UNEVALUABLE = "not_evaluable"

SEVERITY_BLOCKING = "blocking"
SEVERITY_MAJOR = "major"
SEVERITY_MINOR = "minor"
SEVERITY_INFO = "info"

_SEVERITY_RANK = {
    SEVERITY_BLOCKING: 0,
    SEVERITY_MAJOR: 1,
    SEVERITY_MINOR: 2,
    SEVERITY_INFO: 3,
}

# 目标功效复用主统计管线的权威定义（part_022_comparison_protocol）：
# 覆盖审计判定「功效达标」时必须与功效规划用同一个目标值。
_MAX_LISTED_ERRORS = 5

_EXTENSION_KEYS = (
    "meta_analysis",
    "sequential_testing",
    "negative_controls",
    "multiverse_analysis",
    "blinding",
    "bayesian",
    "pcurve",
    "effect_size_calibration",
    "curve_phenotypes",
    "type_sm_error",
    "seed_stability",
    "bootstrap_diagnostics",
    "time_to_quality",
    "trajectory_analysis",
)


def _all_contrasts(analysis: Mapping[str, Any]) -> list[Any]:
    """本轮分析的全部唯一对比：主对比 + 未被去重的参考基线对比。

    功效、元分析、零结果登记（以及择优膨胀审计）关心的是同一批
    唯一对比。``--compare-baseline`` 可能与单因子对比重叠，报告会
    同时保留 ``contrasts`` 与 ``reference_contrasts``（重复的基线
    成员带 ``family_overlap_shared=True``）；直接拼接会把同一假设
    计两次，与 ``family_overlap`` / ``contrast_deduplication`` 披露
    的唯一对比数矛盾。这里复用 ``report_unique_contrasts`` 的同一
    去重身份（无序臂对 + factor/design/effect_name + metric）。
    """
    return list(report_unique_contrasts(analysis))


def _dimension(
    key: str,
    title: str,
    status: str,
    severity: str,
    message: str,
    **extra: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "key": key,
        "title": title,
        "status": status,
        "severity": severity,
        "message": message,
        "evidence": {},
        "remedy": None,
    }
    payload.update(extra)
    return payload


def _preregistration_dimension(
    preregistration_coverage: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if preregistration_coverage is None:
        return _dimension(
            "preregistration",
            "预注册覆盖",
            STATUS_MISSING,
            SEVERITY_MAJOR,
            "未提供 --compare-preregistration：无法核对分析集合是否"
            "覆盖训练前预注册的确证单元，缺臂/缺种子不会被发现",
            remedy="用 --compare-preregistration 指向冻结的预注册文件重跑本轮对比",
        )
    coverage = as_mapping(preregistration_coverage)
    ok = coverage.get("ok")
    errors = [str(item) for item in as_sequence(coverage.get("errors"))]
    if ok is True:
        return _dimension(
            "preregistration",
            "预注册覆盖",
            STATUS_APPLIED,
            SEVERITY_INFO,
            "分析集合与训练前预注册的确证单元逐项对齐",
            evidence={"ok": True, "n_errors": len(errors)},
        )
    if ok is False:
        detail = "；".join(errors[:_MAX_LISTED_ERRORS]) if errors else "存在未列明的偏离"
        return _dimension(
            "preregistration",
            "预注册覆盖",
            STATUS_MISSING,
            SEVERITY_BLOCKING,
            f"分析集合偏离训练前预注册（{detail}）：偏离后的显著性不能作确证结论",
            evidence={"ok": False, "errors": errors},
            remedy="补齐缺失的运行单元后重跑；确需偏离时用 "
            "--allow-preregistration-coverage-deviation 并在结论中"
            "标注 override",
        )
    return _dimension(
        "preregistration",
        "预注册覆盖",
        STATUS_UNEVALUABLE,
        SEVERITY_MINOR,
        "预注册覆盖核对未给出可判定的结论（ok 不是 True/False）：偏离无法被机器判定，只能人工复核",
        evidence={"ok": ok, "errors": errors},
        remedy="人工逐项核对预注册文件与分析集合后，在结论中说明核对结论",
    )


def _hypothesis_alignment_dimension(
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    alignment = as_mapping(analysis.get("hypothesis_alignment"))
    n_checks = alignment.get("n_checks")
    checks = as_sequence(alignment.get("checks"))
    status_counts = as_mapping(alignment.get("status_counts"))
    refuted = [str(item) for item in as_sequence(alignment.get("refuted"))]
    n_checked = int(n_checks) if isinstance(n_checks, int) else len(checks)
    if n_checked <= 0:
        return _dimension(
            "hypothesis_alignment",
            "预注册假设对齐",
            STATUS_MISSING,
            SEVERITY_MAJOR,
            "没有任何对比能与训练前声明的方向/最小效应对齐："
            "「方向对但幅度太小」与「方向根本没验过」不可区分",
            remedy="训练前用 --primary-metric / --hypothesis-direction / "
            "--hypothesis-min-effect 声明假设后重跑",
        )
    if refuted:
        return _dimension(
            "hypothesis_alignment",
            "预注册假设对齐",
            STATUS_PARTIAL,
            SEVERITY_MAJOR,
            "以下对比的观测方向与预注册方向显著相反（假设被数据推翻，"
            "不能靠事后改写解释）：" + "；".join(refuted),
            evidence={
                "n_checks": n_checked,
                "status_counts": dict(status_counts),
            },
            remedy="如实报告假设被推翻；若要提出新解释，作为新的预注册假设重新实验",
        )
    return _dimension(
        "hypothesis_alignment",
        "预注册假设对齐",
        STATUS_APPLIED,
        SEVERITY_INFO,
        f"{n_checked} 个对比已与训练前声明的方向/最小效应对齐核对",
        evidence={
            "n_checks": n_checked,
            "status_counts": dict(status_counts),
        },
    )


def _baseline_selection_dimension(
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    baseline = as_mapping(analysis.get("baseline_preregistration"))
    ok = baseline.get("ok")
    mismatch = bool(baseline.get("mismatch"))
    declared = [str(item) for item in as_sequence(baseline.get("declared_modes"))]
    if mismatch:
        return _dimension(
            "baseline_selection",
            "对照基线的事前声明",
            STATUS_MISSING,
            SEVERITY_BLOCKING,
            "分析期选用的对照基线与训练前预注册的基线不一致"
            "（baseline shopping）：显著性/等价性结论失去意义",
            evidence={"declared_modes": declared},
            remedy="改用预注册基线重跑分析，或统一训练前声明后重跑",
        )
    if ok is True:
        return _dimension(
            "baseline_selection",
            "对照基线的事前声明",
            STATUS_APPLIED,
            SEVERITY_INFO,
            "对照基线与训练前预注册一致",
            evidence={"declared_modes": declared},
        )
    if not declared:
        return _dimension(
            "baseline_selection",
            "对照基线的事前声明",
            STATUS_MISSING,
            SEVERITY_MAJOR,
            "没有任何运行预注册对照基线：事后换一个更弱的臂当基线，"
            "任何显著性与等价性结论都可以被操纵",
            evidence={"declared_modes": declared},
            remedy="训练前用 --hypothesis-baseline 声明对照臂后重跑",
        )
    return _dimension(
        "baseline_selection",
        "对照基线的事前声明",
        STATUS_UNEVALUABLE,
        SEVERITY_MINOR,
        "预注册基线的核对无法判定（旧运行缺记录或声明不一致）：不能虚报基线已锁定",
        evidence={"declared_modes": declared, "ok": ok},
        remedy="统一 --hypothesis-baseline 后重跑；旧数据只能作探索性证据",
    )


def _equivalence_margin_dimension(
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    margin = as_mapping(analysis.get("equivalence_margin_preregistration"))
    status = str(margin.get("status") or "unverifiable")
    evidence = {
        "status": status,
        "current_margin": margin.get("current_margin"),
        "declared_values": margin.get("declared_values"),
    }
    if status == "consistent":
        missing_runs = [str(item) for item in as_sequence(margin.get("missing_runs"))]
        invalid_runs = [str(item) for item in as_sequence(margin.get("invalid_runs"))]
        margin_ok = margin.get("ok")
        # 兼容旧报告/测试构造的 margin 摘要：没有显式 ok 且没有
        # missing/invalid 运行时，仍按一致处理；只要报告明确列出
        # 无法核对的运行（或 ok=False），就不能写成全体一致的 applied。
        if margin_ok is not False and not missing_runs and not invalid_runs:
            return _dimension(
                "equivalence_margin",
                "等价界的事前声明",
                STATUS_APPLIED,
                SEVERITY_INFO,
                "TOST 等价界与训练前预注册值一致",
                evidence=evidence,
            )
        evidence["ok"] = margin_ok
        evidence["missing_runs"] = missing_runs
        evidence["invalid_runs"] = invalid_runs
        details = []
        if missing_runs:
            details.append("缺少预注册等价界的运行: " + ", ".join(missing_runs))
        if invalid_runs:
            details.append("预注册等价界无效的运行: " + ", ".join(invalid_runs))
        return _dimension(
            "equivalence_margin",
            "等价界的事前声明",
            STATUS_PARTIAL,
            SEVERITY_MINOR,
            "当前等价界与已记录运行一致，但并非全部运行可核对（"
            + ("；".join(details) if details else "报告标记 ok=False")
            + "）：等价结论只能视为对已记录运行有效",
            evidence=evidence,
            remedy="为缺失/无效运行补齐预注册等价界，或只对已记录运行主张等价",
        )
    if status == "widened_post_hoc":
        return _dimension(
            "equivalence_margin",
            "等价界的事前声明",
            STATUS_MISSING,
            SEVERITY_BLOCKING,
            "分析期使用的等价界宽于训练前预注册值：等价结论可以被事后制造，只能作探索性结果",
            evidence=evidence,
            remedy="改用预注册等价界重跑分析",
        )
    if status == "inconsistent_declarations":
        return _dimension(
            "equivalence_margin",
            "等价界的事前声明",
            STATUS_MISSING,
            SEVERITY_MAJOR,
            "不同运行预注册了不同的等价界：无法确定统一的事先声明口径",
            evidence=evidence,
            remedy="统一 --equivalence-margin 后重跑",
        )
    if status == "narrowed_post_hoc":
        return _dimension(
            "equivalence_margin",
            "等价界的事前声明",
            STATUS_PARTIAL,
            SEVERITY_MINOR,
            "分析期等价界严于预注册值（更严格）：不构成制造等价的风险，但仍不是训练前声明的口径",
            evidence=evidence,
        )
    missing_runs = [str(item) for item in as_sequence(margin.get("missing_runs"))]
    invalid_runs = [str(item) for item in as_sequence(margin.get("invalid_runs"))]
    evidence["missing_runs"] = missing_runs
    evidence["invalid_runs"] = invalid_runs
    if missing_runs and not margin.get("declared_values"):
        message = (
            "没有任何运行记录训练前声明的等价界（未显式传 --equivalence-margin "
            "且未由预注册声明，或旧运行未记录来源）：无法核对等价界是否被"
            "事后调整；等价结论只能作为探索性证据"
        )
    else:
        message = (
            "没有可用的预注册等价界记录：无法核对等价界是否被事后调整；等价结论只能作为探索性证据"
        )
    return _dimension(
        "equivalence_margin",
        "等价界的事前声明",
        STATUS_MISSING,
        SEVERITY_MINOR,
        message,
        evidence=evidence,
        remedy="训练前显式声明 --equivalence-margin（或写入预注册文件）后重跑；旧数据只能作探索性证据",
    )


def _controlled_variables_dimension(
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    controlled = as_mapping(analysis.get("controlled"))
    design = as_mapping(analysis.get("single_factor_design"))
    violations = as_sequence(controlled.get("violations"))
    design_violations = as_sequence(design.get("design_violations"))
    unchecked = [str(item) for item in as_sequence(controlled.get("unchecked_keys"))]
    evidence = {
        "n_violations": len(violations),
        "design_violations": [str(item) for item in design_violations],
        "unchecked_keys": unchecked,
    }
    if design_violations:
        return _dimension(
            "controlled_variables",
            "受控变量与可归因性",
            STATUS_MISSING,
            SEVERITY_BLOCKING,
            "模型结构/数据口径/训练协议在运行间不一致（"
            + "、".join(str(item) for item in design_violations)
            + "）：这些运行不是同一个实验单元，统计显著也不能归因到"
            "待验证模块",
            evidence=evidence,
            remedy="统一设置后重跑，或把该键显式声明为实验因子后按多水平单因子分析",
        )
    if violations:
        return _dimension(
            "controlled_variables",
            "受控变量与可归因性",
            STATUS_MISSING,
            SEVERITY_BLOCKING,
            f"声明因子之外有 {len(violations)} 项协议不一致：结论无法归因到待验证模块",
            evidence=evidence,
            remedy="统一这些设置后重跑，或在 --compare-factors 中显式声明为因子",
        )
    if unchecked:
        return _dimension(
            "controlled_variables",
            "受控变量与可归因性",
            STATUS_PARTIAL,
            SEVERITY_MINOR,
            f"{len(unchecked)} 项协议在所有运行中都未记录，无法核对一致性（不能算作已控制）",
            evidence=evidence,
            remedy="重跑时记录完整协议快照，或在结论中标注该项未核对",
        )
    return _dimension(
        "controlled_variables",
        "受控变量与可归因性",
        STATUS_APPLIED,
        SEVERITY_INFO,
        "声明因子之外的协议项在全部运行间逐项一致",
        evidence=evidence,
    )


def _provenance_dimension(analysis: Mapping[str, Any]) -> dict[str, Any]:
    provenance = as_mapping(analysis.get("provenance"))
    mismatches = as_sequence(provenance.get("mismatches"))
    unchecked = [str(item) for item in as_sequence(provenance.get("unchecked_keys"))]
    evidence = {
        "n_mismatches": len(mismatches),
        "unchecked_keys": unchecked,
        "commits_differ": provenance.get("commits_differ"),
    }
    if mismatches:
        return _dimension(
            "provenance",
            "运行环境与代码一致性",
            STATUS_MISSING,
            SEVERITY_MAJOR,
            f"{len(mismatches)} 项可复现性来源在不同运行间不一致"
            "（代码版本/数值环境/确定性开关）：结果不能当作同一实验",
            evidence=evidence,
            remedy="在同一环境重跑全部运行单元",
        )
    if unchecked:
        return _dimension(
            "provenance",
            "运行环境与代码一致性",
            STATUS_PARTIAL,
            SEVERITY_MINOR,
            f"{len(unchecked)} 项可复现性来源在所有运行中都未记录，无法核对同源",
            evidence=evidence,
            remedy="重跑时记录完整环境快照",
        )
    return _dimension(
        "provenance",
        "运行环境与代码一致性",
        STATUS_APPLIED,
        SEVERITY_INFO,
        "全部运行来自同一份代码与同一数值环境",
        evidence=evidence,
    )


def _multiplicity_dimension(analysis: Mapping[str, Any]) -> dict[str, Any]:
    extensions = as_mapping(analysis.get("result_extensions"))
    hierarchy = as_mapping(extensions.get("hierarchical_multiplicity"))
    if not hierarchy:
        return _dimension(
            "multiplicity",
            "多重比较控制",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "报告中没有层级化多重比较记录：跨对比的 I 类错误率未受控",
            remedy="在 --compare 报告中检查 [hierarchical-fwer] 小节",
        )
    layers = as_mapping(hierarchy.get("layers"))
    primary = as_mapping(layers.get("primary"))
    secondary = as_mapping(layers.get("secondary"))
    exploratory = as_mapping(layers.get("exploratory"))
    excluded = as_sequence(hierarchy.get("excluded"))
    primary_size = int(primary.get("family_size") or 0)
    secondary_size = int(secondary.get("family_size") or 0)
    exploratory_size = int(exploratory.get("family_size") or 0)
    evidence = {
        "primary_family_size": primary_size,
        "secondary_family_size": secondary_size,
        "exploratory_family_size": exploratory_size,
        "n_excluded": len(excluded),
    }
    if primary_size == 0 and secondary_size == 0 and exploratory_size > 0:
        return _dimension(
            "multiplicity",
            "多重比较控制",
            STATUS_PARTIAL,
            SEVERITY_MAJOR,
            "全部对比都落在探索层（BH-FDR q=0.10）：探索层结果只作假设生成，不能作确证结论",
            evidence=evidence,
            remedy="在训练前声明 --primary-metric / --hypothesis-"
            "direction / --hypothesis-baseline，使主假设进入 primary 层",
        )
    return _dimension(
        "multiplicity",
        "多重比较控制",
        STATUS_APPLIED,
        SEVERITY_INFO,
        f"主假设层 {primary_size} 个、次要假设层 {secondary_size} 个、"
        f"探索层 {exploratory_size} 个对比已按层级校正",
        evidence=evidence,
    )


def _equivalence_testing_dimension(
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    margin = analysis.get("equivalence_margin")
    entries = as_sequence(analysis.get("power_equivalence"))
    if margin is None:
        return _dimension(
            "equivalence_testing",
            "等价性检验",
            STATUS_MISSING,
            SEVERITY_MAJOR,
            "本轮分析没有等价界：不显著只能读作「未发现差异」，不能读作「没有差异」",
            remedy="用 --equivalence-margin 声明可接受的差异幅度后重跑",
        )
    if not entries:
        return _dimension(
            "equivalence_testing",
            "等价性检验",
            STATUS_PARTIAL,
            SEVERITY_MINOR,
            "声明了等价界，但没有可用的 TOST 判定（样本量或对比数不足）：等价性无法判定",
            evidence={"equivalence_margin": margin},
            remedy="补齐运行单元后重跑，使 TOST 有足够配对种子",
        )
    return _dimension(
        "equivalence_testing",
        "等价性检验",
        STATUS_APPLIED,
        SEVERITY_INFO,
        f"已用 TOST 区分「证据支持无实质差异」与「未发现差异」，共 {len(entries)} 项",
        evidence={"equivalence_margin": margin, "n_entries": len(entries)},
    )


def _power_dimension(analysis: Mapping[str, Any]) -> dict[str, Any]:
    contrasts = _all_contrasts(analysis)
    evaluated = 0
    underpowered: list[str] = []
    for contrast in contrasts:
        if not isinstance(contrast, Mapping):
            continue
        power = _finite_float(contrast.get("power_at_effect"))
        if power is None:
            continue
        evaluated += 1
        if power < _TARGET_POWER:
            label = f"{contrast.get('baseline')}→{contrast.get('variant')}"
            underpowered.append(f"{label}（功效≈{power:.2f}）")
    if evaluated == 0:
        return _dimension(
            "power",
            "统计功效",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "没有可用的功效估计：无法判断「不显著」是效应为零还是样本量不足",
            remedy="在对比报告中检查 [stats] 与 [equivalence] 小节的功效列",
        )
    if underpowered:
        return _dimension(
            "power",
            "统计功效",
            STATUS_PARTIAL,
            SEVERITY_MAJOR,
            f"{len(underpowered)}/{evaluated} 个对比对观测效应的功效"
            f"低于 {_TARGET_POWER:.0%}：其「不显著」是样本量不足的"
            "预期结果，不能读作「无效应」",
            evidence={"n_evaluated": evaluated, "underpowered": underpowered},
            remedy="按报告给出的 seeds_needed 补足种子后重跑",
        )
    return _dimension(
        "power",
        "统计功效",
        STATUS_APPLIED,
        SEVERITY_INFO,
        f"{evaluated} 个对比对观测效应的功效均达到 {_TARGET_POWER:.0%}",
        evidence={"n_evaluated": evaluated},
    )


def _blinding_dimension(
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    status = as_mapping(analysis.get("blinding_status"))
    applied = bool(status.get("applied"))
    mixed = bool(status.get("mixed"))
    evidence = {
        "applied": applied,
        "mixed": mixed,
        "mapping_sha256": status.get("mapping_sha256"),
    }
    if applied:
        return _dimension(
            "blinding",
            "盲分析",
            STATUS_APPLIED,
            SEVERITY_INFO,
            "本轮分析在盲标签上进行：分析期偏好（事后换指标/放宽等价界/挑基线）被匿名化阻断",
            evidence=evidence,
        )
    if mixed:
        return _dimension(
            "blinding",
            "盲分析",
            STATUS_MISSING,
            SEVERITY_BLOCKING,
            "只有部分运行被匿名化：混合盲分析等于没有盲分析",
            evidence=evidence,
            remedy="把全部参与对比的运行一起匿名化后重新分析",
        )
    return _dimension(
        "blinding",
        "盲分析",
        STATUS_MISSING,
        SEVERITY_MAJOR,
        "本轮分析使用真实标签：分析期偏好无法靠事后审计排除",
        evidence=evidence,
        remedy="用 --blind-analysis 指向盲分析映射重跑，或在预注册中声明豁免理由",
    )


def _negative_controls_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("negative_controls"))
    if enabled_extensions.get("negative_controls") and report:
        return _dimension(
            "negative_controls",
            "负对照与置换零分布",
            STATUS_APPLIED,
            SEVERITY_INFO,
            "已用标签置换零分布校验观测差异，并逐对比核对参数检验与置换检验的一致性",
            evidence={
                "global_p_value": report.get("global_p_value"),
                "n_contrasts_checked": report.get("n_contrasts_checked"),
            },
        )
    return _dimension(
        "negative_controls",
        "负对照与置换零分布",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有负对照：无法确认观测差异超出标签置换下的偶然范围",
        remedy="用 --negative-controls 重跑本轮分析",
    )


def _sequential_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("sequential_analysis"))
    if enabled_extensions.get("sequential_testing") and report:
        return _dimension(
            "sequential_correction",
            "序贯检验与选择性停止",
            STATUS_APPLIED,
            SEVERITY_INFO,
            "已按查看次数做 α 花费校正（Armitage–McPherson 精确标定，FWER = α）",
            evidence={
                "n_looks": report.get("n_looks"),
                "boundary": report.get("boundary"),
            },
        )
    return _dimension(
        "sequential_correction",
        "序贯检验与选择性停止",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有序贯校正：若分析过程中曾反复查看结果并据此决定是否继续，I 类错误率会被膨胀",
        remedy="若存在重复查看，用 --sequential-testing 声明查看次数后"
        "重跑；确证实验应事先声明停止规则",
    )


def _multiverse_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("multiverse_analysis"))
    if enabled_extensions.get("multiverse_analysis") and report:
        if report.get("available"):
            verdict_counts = as_mapping(report.get("verdict_counts"))
            counts_text = ", ".join(
                f"{key}={value}" for key, value in sorted(verdict_counts.items())
            )
            message = (
                "已用多重宇宙分析（specification curve）枚举同样可辩护的"
                f"分析口径；裁决分布：{counts_text}"
            )
            if report.get("n_divergent") or report.get("n_primary_outlier"):
                message += "（存在方向分歧或主口径离群，见 multiverse_analysis 条目）"
            return _dimension(
                "multiverse",
                "多重宇宙稳健性（规范曲线）",
                STATUS_APPLIED,
                SEVERITY_INFO,
                message,
                evidence={
                    "n_contrasts": report.get("n_contrasts"),
                    "verdict_counts": report.get("verdict_counts"),
                },
            )
        return _dimension(
            "multiverse",
            "多重宇宙稳健性（规范曲线）",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "已请求多重宇宙分析但不可用：" + str(report.get("reason") or "未知原因"),
        )
    return _dimension(
        "multiverse",
        "多重宇宙稳健性（规范曲线）",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有多重宇宙分析：无法核对「换一个同样可辩护的分析口径"
        "（指标 × 稳健估计量），结论方向与预注册主口径是否仍然一致」，"
        "残余的分析者自由度未被量化",
        remedy="用 --multiverse-analysis 重跑本轮对比",
    )


def _meta_analysis_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("meta_analysis"))
    contrasts = _all_contrasts(analysis)
    n_contrasts = len(contrasts)
    # 原始元分析结果没有 available 字段：有内容即视为可用。
    meta_available = bool(report.get("available")) if "available" in report else bool(report)
    evidence = {
        "n_contrasts": n_contrasts,
        "requested": bool(enabled_extensions.get("meta_analysis")),
        "available": meta_available,
    }
    if meta_available:
        return _dimension(
            "meta_analysis",
            "跨套件异质性",
            STATUS_APPLIED,
            SEVERITY_INFO,
            "已给出跨对比随机效应汇总与异质性（τ²/I²/预测区间）",
            evidence=evidence,
        )
    if enabled_extensions.get("meta_analysis"):
        return _dimension(
            "meta_analysis",
            "跨套件异质性",
            STATUS_MISSING,
            SEVERITY_MINOR,
            "已请求元分析但汇总不可用："
            + str(report.get("reason") or "可用套件不足（缺效应量或标准误）"),
            evidence=evidence,
            remedy="确认各对比有非零标准误（配对差值不应在所有种子上完全相同）后重跑",
        )
    if n_contrasts <= 1:
        return _dimension(
            "meta_analysis",
            "跨套件异质性",
            STATUS_UNEVALUABLE,
            SEVERITY_INFO,
            "本轮只有一个对比，不存在跨套件异质性问题",
            evidence=evidence,
        )
    return _dimension(
        "meta_analysis",
        "跨套件异质性",
        STATUS_MISSING,
        SEVERITY_MINOR,
        f"本轮有 {n_contrasts} 个对比但没有元分析汇总：不同套件之间的效应异质性未被量化",
        evidence=evidence,
        remedy="用 --meta-analysis 重跑本轮分析以给出随机效应汇总",
    )


def _null_results_dimension(analysis: Mapping[str, Any]) -> dict[str, Any]:
    contrasts = _all_contrasts(analysis)
    null_labels = [
        f"{contrast.get('baseline')}→{contrast.get('variant')}"
        for contrast in contrasts
        if isinstance(contrast, Mapping)
        and not contrast.get("significant")
        and not contrast.get("equivalent")
    ]
    if not null_labels:
        return _dimension(
            "null_results",
            "零结果显性登记",
            STATUS_APPLIED,
            SEVERITY_INFO,
            "本轮没有未显著且未等价的对比",
            evidence={"n_null_results": 0},
        )
    return _dimension(
        "null_results",
        "零结果显性登记",
        STATUS_APPLIED,
        SEVERITY_INFO,
        f"{len(null_labels)} 个零结果（未显著且未等价）会被追加到 "
        "null_results_registry.jsonl，防止只报显著结果的文件柜效应",
        evidence={"n_null_results": len(null_labels), "labels": null_labels},
    )


def _selection_inflation_dimension(analysis: Mapping[str, Any]) -> dict[str, Any]:
    """跨臂择优的选择膨胀审计：多个变体共享同一基线时的 winner's curse。

    Holm 家族校正保护的是预注册的固定检验家族；当报告方式是
    「跑 K 个变体挑最好的那个」时，报告的效应会被臂间择优系统性
    抬高。该维度检查这种结构是否存在、以及是否补做了
    ``selection_inflation`` 审计（由 ``scripts/analyze_selection.py``
    或库入口 ``run_selection_inflation_analysis`` 产出并注入报告）。
    """
    report = as_mapping(analysis.get("selection_inflation"))
    variants_by_baseline: dict[str, set[str]] = {}
    for contrast in _all_contrasts(analysis):
        if not isinstance(contrast, Mapping) or contrast.get("confounded"):
            continue
        baseline = contrast.get("baseline")
        variant = contrast.get("variant")
        if baseline is None or variant is None:
            continue
        variants_by_baseline.setdefault(str(baseline), set()).add(str(variant))
    multi = {baseline: arms for baseline, arms in variants_by_baseline.items() if len(arms) >= 2}
    if report:
        # 只有真正算出结果的审计才算「已执行」：审计块存在但没有任何
        # 可评估的组（共同种子不足、臂无法配对）时，不能写成已补做。
        n_evaluable = int(report.get("n_evaluable_groups") or 0)
        if report.get("available") and n_evaluable > 0:
            return _dimension(
                "selection_inflation",
                "跨臂择优选择膨胀审计",
                STATUS_APPLIED,
                SEVERITY_INFO,
                "已对「变体 vs 同一基线」的对比补做择优膨胀审计（maxT 选择校正 p、"
                "膨胀因子与赢家稳定性），可核对报告的最优臂是否只是挑出来的",
                evidence={
                    "n_evaluable_groups": n_evaluable,
                    "verdict_counts": report.get("verdict_counts"),
                },
            )
        return _dimension(
            "selection_inflation",
            "跨臂择优选择膨胀审计",
            STATUS_UNEVALUABLE,
            SEVERITY_INFO,
            f"择优膨胀审计已运行，但没有可评估的对比组（可评估 {n_evaluable} 组）："
            f"{report.get('reason') or '共同种子不足或臂无法配对'}",
            evidence={"n_evaluable_groups": n_evaluable, "reason": report.get("reason")},
        )
    if multi:
        baselines = sorted(multi)
        return _dimension(
            "selection_inflation",
            "跨臂择优选择膨胀审计",
            STATUS_MISSING,
            SEVERITY_MINOR,
            f"{len(baselines)} 个基线各有 ≥2 个变体参与对比"
            f"（如 {baselines[0]}），但没有择优膨胀审计：报告的最优臂"
            "效应可能被「挑最好」这一动作抬高，无法与纯择优噪声区分",
            evidence={"baselines_with_multiple_variants": baselines},
            remedy="用 scripts/analyze_selection.py 对已落盘的 "
            "comparison_analysis.json 补做择优膨胀审计，并把产出的 "
            "selection_inflation 块并回报告",
        )
    return _dimension(
        "selection_inflation",
        "跨臂择优选择膨胀审计",
        STATUS_UNEVALUABLE,
        SEVERITY_INFO,
        "没有多个变体共享同一基线的对比结构，臂间择优不适用",
    )


def _run_integrity_dimension(analysis: Mapping[str, Any]) -> dict[str, Any]:
    failure_rates = as_mapping(analysis.get("failure_rates"))
    numerical = as_mapping(analysis.get("numerical_failures"))
    duplicate_cells = as_sequence(analysis.get("duplicate_seed_cells"))
    conflict_cells = as_sequence(analysis.get("deterministic_conflict_cells"))
    n_failed = int(failure_rates.get("n_failed") or 0)
    n_runs = int(failure_rates.get("n_runs") or 0)
    evidence = {
        "n_runs": n_runs,
        "n_failed": n_failed,
        "n_numerical_failures": len(as_sequence(numerical.get("runs"))),
        "n_duplicate_seed_cells": len(duplicate_cells),
        "n_deterministic_conflict_cells": len(conflict_cells),
    }
    if n_failed > 0 or conflict_cells:
        return _dimension(
            "run_integrity",
            "运行完整性",
            STATUS_MISSING,
            SEVERITY_MAJOR,
            f"{n_failed} 个运行失败、{len(conflict_cells)} 个实验单元存在"
            "确定性复跑冲突：失败运行的极端赋值会改变结论方向",
            evidence=evidence,
            remedy="补齐失败运行后重跑；已用 attrition_bounds 给出部分识别界时须同时报告该界",
        )
    if duplicate_cells:
        return _dimension(
            "run_integrity",
            "运行完整性",
            STATUS_PARTIAL,
            SEVERITY_MINOR,
            f"{len(duplicate_cells)} 个实验单元存在重复种子：伪重复会被"
            "折叠到单个观测（n(seed) 列会显示折叠后的样本量）",
            evidence=evidence,
            remedy="核对重复种子的成因（同一配置被启动了两次）",
        )
    return _dimension(
        "run_integrity",
        "运行完整性",
        STATUS_APPLIED,
        SEVERITY_INFO,
        "全部运行成功且无确定性复跑冲突",
        evidence=evidence,
    )


def _effect_calibration_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("effect_size_calibration"))
    if enabled_extensions.get("effect_size_calibration") and report:
        if report.get("available"):
            domain = as_mapping(report.get("domain"))
            n_contrasts = len(as_sequence(report.get("contrasts")))
            return _dimension(
                "effect_calibration",
                "效应量领域校准",
                STATUS_APPLIED,
                SEVERITY_INFO,
                "已把 Cohen 通用 small/medium/large 阈值与本领域效应"
                "分布并排校准，逐对比给出领域内分位数",
                evidence={
                    "domain_source": domain.get("source"),
                    "n_domain_effects": domain.get("n_effects"),
                    "n_contrasts": n_contrasts,
                },
            )
        return _dimension(
            "effect_calibration",
            "效应量领域校准",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "已请求效应量校准但不可用：" + str(report.get("reason") or "未知原因"),
            remedy="提供更多包含 hedges_g 的对比或历史对比报告后重跑",
        )
    return _dimension(
        "effect_calibration",
        "效应量领域校准",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有效应量领域校准：Cohen 的 0.2/0.5/0.8 通用阈值来自行为"
        "科学经验值，在效应普遍偏小的路由消融领域可能把「领域内很"
        "大」的差异读成 small",
        remedy="用 --effect-size-calibration（可配 "
        "--effect-size-calibration-from 指向历史对比报告）重跑本轮分析",
    )


def _curve_phenotype_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("curve_phenotype"))
    if enabled_extensions.get("curve_phenotypes") and report:
        if report.get("available"):
            clusters = as_sequence(report.get("clusters"))
            verdict_text = ", ".join(
                f"{cluster.get('label')}={cluster.get('n_runs')}"
                for cluster in clusters
                if isinstance(cluster, Mapping)
            )
            return _dimension(
                "curve_phenotypes",
                "收敛表型异质性",
                STATUS_APPLIED,
                SEVERITY_INFO,
                "已用 DTW + 层次聚类枚举损失曲线的收敛表型"
                f"（{verdict_text}）；逐臂种子散落在不同表型时会显式提示",
                evidence={
                    "n_clustered": report.get("n_clustered"),
                    "n_clusters": len(clusters),
                },
            )
        return _dimension(
            "curve_phenotypes",
            "收敛表型异质性",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "已请求曲线表型聚类但不可用：" + str(report.get("reason") or "未知原因"),
        )
    return _dimension(
        "curve_phenotypes",
        "收敛表型异质性",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有收敛表型分析：时均/终值指标对「早快晚慢 vs 晚快早慢」"
        "盲视，两臂差异可能混入收敛时机差异而未被量化",
        remedy="用 --curve-phenotype 重跑本轮分析",
    )


def _time_to_quality_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("time_to_quality"))
    if enabled_extensions.get("time_to_quality") and report:
        prereg = as_mapping(report.get("preregistration"))
        status = str(prereg.get("status") or "not_preregistered")
        cells = as_sequence(report.get("cells"))
        cells_text = ", ".join(
            f"{cell.get('label')}={cell.get('n_reached')}/{cell.get('n_runs')}"
            for cell in cells
            if isinstance(cell, Mapping)
        )
        if status == "consistent":
            message = (
                "已用预注册目标的首达步数量化收敛速度（达标比例与条件步数"
                "分开报告）；分析目标与训练前冻结的 time_to_quality 一致"
            )
            severity = SEVERITY_INFO
            return _dimension(
                "time_to_quality",
                "收敛速度的首达步量化",
                STATUS_APPLIED,
                severity,
                message,
                evidence={
                    "cells": cells_text,
                    "preregistration": status,
                },
            )
        if status == "mismatch":
            return _dimension(
                "time_to_quality",
                "收敛速度的首达步量化",
                STATUS_MISSING,
                SEVERITY_MAJOR,
                "分析使用的质量目标与预注册声明的 time_to_quality 不一致："
                "看到曲线后改目标可以给每个方法各挑一个最好看的里程碑，"
                "该首达步结论只能作探索性证据",
                evidence={"preregistration": status},
                remedy="按预注册目标重跑分析；确需改目标时先更新预注册并重跑实验",
            )
        return _dimension(
            "time_to_quality",
            "收敛速度的首达步量化",
            STATUS_PARTIAL,
            SEVERITY_MAJOR,
            "已计算首达步数，但目标未随预注册冻结（"
            f"{cells_text or '无分组统计'}）：未冻结的目标无法排除"
            "「看到曲线后挑里程碑」，速度结论只能作探索性证据",
            evidence={"preregistration": status},
            remedy="在预注册文件声明 time_to_quality 块后重跑本轮分析（确证性使用）",
        )
    return _dimension(
        "time_to_quality",
        "收敛速度的首达步量化",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有时间-质量分析：时均损失把「早期下降快」与「最终水平低」"
        "混在一个数里，收敛速度缺少「多少步到达预注册目标质量」的"
        "直接口径",
        remedy="用 --time-to-quality（或 --time-to-quality-rel-unigram）重跑本轮分析",
    )


def _trajectory_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    """训练轨迹效应演化扩展的覆盖审计。

    轨迹分析是描述性扩展：报告存在的 ``trajectory_analysis`` 块时
    必须被审计，不能因为 mainflow 传入的 ``enabled_extensions`` 与
    ``_EXTENSION_KEYS`` 不一致就被静默忽略（旧实现即漏掉该键）。
    不可用报告同样要披露原始原因（例如逐运行验证点不足）。
    """
    report = as_mapping(analysis.get("trajectory_analysis"))
    excluded = as_sequence(report.get("excluded_runs"))
    requested = bool(enabled_extensions.get("trajectory_analysis"))
    evidence = {
        "requested": requested,
        "available": bool(report.get("available")) if report else False,
        "n_common_seeds": report.get("n_common_seeds"),
        "n_common_steps": report.get("n_common_steps"),
        "n_excluded_runs": len(excluded),
    }
    if report and report.get("available"):
        message = (
            "已对 "
            f"{report.get('n_common_seeds')} 个共同种子 × "
            f"{report.get('n_common_steps')} 个验证步做轨迹效应分析"
            f"（{report.get('baseline_mode')} → {report.get('variant_mode')}），"
            "可区分「过程一致」与「仅在终点偶然显著」"
        )
        if excluded:
            message += (
                f"；另有 {len(excluded)} 个运行因曲线数据不可用被排除"
                "（见 trajectory_analysis.excluded_runs）"
            )
        return _dimension(
            "trajectory_analysis",
            "训练轨迹效应演化",
            STATUS_APPLIED,
            SEVERITY_INFO,
            message,
            evidence={
                **evidence,
                "first_significant_step": report.get("first_significant_step"),
                "common_steps": report.get("common_steps"),
            },
        )
    if report:
        reason = str(report.get("reason") or "未知原因")
        return _dimension(
            "trajectory_analysis",
            "训练轨迹效应演化",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "轨迹分析不可用：" + reason,
            evidence={
                **evidence,
                "reason": reason,
                "exclusion_summary": report.get("exclusion_summary"),
            },
        )
    if requested:
        return _dimension(
            "trajectory_analysis",
            "训练轨迹效应演化",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "已请求轨迹分析但报告缺少 trajectory_analysis 结果：无法审计该扩展是否生效",
            evidence=evidence,
        )
    return _dimension(
        "trajectory_analysis",
        "训练轨迹效应演化",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有训练轨迹效应分析：只看最终验证点无法区分「效应自始至终稳定」"
        "与「仅在终点偶然出现」，也无法判断效应何时首次显著",
        remedy="用 --trajectory 或 --trajectory-alpha 重跑本轮对比分析",
    )


def _type_sm_error_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("type_sm_error"))
    if enabled_extensions.get("type_sm_error") and report:
        if report.get("available"):
            verdict_counts = as_mapping(report.get("verdict_counts"))
            counts_text = ", ".join(
                f"{key}={value}" for key, value in sorted(verdict_counts.items())
            )
            message = (
                "已用 Type S/M 错误分析量化「显著结论的符号错误概率与"
                f"幅度夸大倍数」；裁决分布：{counts_text}"
            )
            max_exaggeration = report.get("max_exaggeration_factor")
            if max_exaggeration is not None:
                message += (
                    f"（最大预期夸大 {_format_finite(max_exaggeration, '.2f')}×，"
                    f"最大 Type S {_format_finite(report.get('max_type_s_error'), '.1%')}）"
                )
            return _dimension(
                "type_sm_error",
                "显著结论的符号/量级可信度",
                STATUS_APPLIED,
                SEVERITY_INFO,
                message,
                evidence={
                    "n_evaluable": report.get("n_evaluable"),
                    "n_significant": report.get("n_significant"),
                    "max_exaggeration_factor": max_exaggeration,
                    "max_type_s_error": report.get("max_type_s_error"),
                },
            )
        return _dimension(
            "type_sm_error",
            "显著结论的符号/量级可信度",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "已请求 Type S/M 分析但不可用：" + str(report.get("reason") or "未知原因"),
            remedy="确认对比带 se/df 且设计效应可解析（预注册最小效应或 --type-sm-effect）后重跑",
        )
    return _dimension(
        "type_sm_error",
        "显著结论的符号/量级可信度",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有 Type S/M 分析：低功效设计下「显著」结果的符号可能出错、"
        "幅度被系统性夸大（winner's curse），该风险未被量化",
        remedy="用 --type-sm-error（可配 --type-sm-effect 指定设计效应）重跑本轮分析",
    )


def _seed_stability_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("seed_stability"))
    if enabled_extensions.get("seed_stability") and report:
        if report.get("available"):
            verdict_counts = as_mapping(report.get("verdict_counts"))
            counts_text = ", ".join(
                f"{key}={value}" for key, value in sorted(verdict_counts.items())
            )
            message = f"已用全部平衡对半切分量化结论对种子抽样的敏感性；裁决分布：{counts_text}"
            n_unstable = int(report.get("n_direction_unstable") or 0) + int(
                report.get("n_significance_unstable") or 0
            )
            if n_unstable:
                message += (
                    f"（{n_unstable} 个对比的方向/显著性对种子抽样敏感，见 seed_stability 条目）"
                )
            return _dimension(
                "seed_stability",
                "种子抽样稳定性",
                STATUS_APPLIED,
                SEVERITY_INFO,
                message,
                evidence={
                    "n_contrasts": report.get("n_contrasts"),
                    "n_evaluable_contrasts": report.get("n_evaluable_contrasts"),
                    "verdict_counts": report.get("verdict_counts"),
                },
            )
        return _dimension(
            "seed_stability",
            "种子抽样稳定性",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "已请求种子稳定性诊断但不可用：" + str(report.get("reason") or "未知原因"),
            remedy="确认对比带逐种子配对差值且种子数足够后重跑",
        )
    return _dimension(
        "seed_stability",
        "种子抽样稳定性",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有种子抽样稳定性诊断：leave-one-out 只覆盖「删种子」，"
        "不覆盖「换一批同样大小的种子结论是否还成立」，"
        "「恰好抽到的种子」与「稳定结论」不可区分",
        remedy="用 --seed-stability 重跑本轮分析",
    )


def _resampling_adequacy_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("bootstrap_diagnostics"))
    if enabled_extensions.get("bootstrap_diagnostics") and report:
        if report.get("available"):
            verdict_counts = as_mapping(report.get("verdict_counts"))
            counts_text = ", ".join(
                f"{key}={value}" for key, value in sorted(verdict_counts.items())
            )
            message = (
                "已量化 bootstrap 区间边界的蒙特卡洛误差"
                f"（B={report.get('n_bootstrap')}×"
                f"{report.get('replications')} 次独立复制）；裁决分布：{counts_text}"
            )
            n_increase = int(report.get("verdict_counts", {}).get("increase_b") or 0)
            if n_increase:
                message += (
                    f"（{n_increase} 个对比的重分次数不足以把 MC 误差压到目标以内，"
                    "见 bootstrap_diagnostics 条目）"
                )
            return _dimension(
                "resampling_adequacy",
                "重分充分性（bootstrap MC 误差）",
                STATUS_APPLIED,
                SEVERITY_INFO,
                message,
                evidence={
                    "n_evaluable": report.get("n_evaluable"),
                    "verdict_counts": report.get("verdict_counts"),
                },
            )
        return _dimension(
            "resampling_adequacy",
            "重分充分性（bootstrap MC 误差）",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "已请求重分充分性诊断但不可用：" + str(report.get("reason") or "未知原因"),
        )
    return _dimension(
        "resampling_adequacy",
        "重分充分性（bootstrap MC 误差）",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有重分充分性诊断：报告中的 bootstrap/置换区间沿用约定"
        "重分次数，「区间边界已稳定」没有证据支撑，重分噪声可能被"
        "误读成统计证据",
        remedy="用 --bootstrap-diagnostics 重跑本轮分析",
    )


def _bayesian_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("bayesian"))
    if enabled_extensions.get("bayesian") and report:
        if report.get("available"):
            n_evaluable = int(report.get("n_evaluable") or 0)
            n_contrasts = int(report.get("n_contrasts") or 0)
            verdict_counts = as_mapping(report.get("verdict_counts"))
            n_evidence = sum(
                v
                for k, v in verdict_counts.items()
                if k in ("evidence_for_effect", "evidence_for_null")
            )
            return _dimension(
                "bayesian",
                "JZS 贝叶斯补充证据",
                STATUS_APPLIED,
                SEVERITY_INFO,
                f"已对 {n_evaluable}/{n_contrasts} 个对比做 JZS 贝叶斯补充（Cauchy r={report.get('prior', {}).get('scale') if isinstance(report.get('prior'), Mapping) else report.get('prior_scale')}），"
                f"{n_evidence} 个对比的证据足以偏向 H1 或 H0；BF10 与 P(H1|D) 作为频率论 p 值/TOST 的互补，不改变任何判定",
                evidence={
                    "n_evaluable": n_evaluable,
                    "n_contrasts": n_contrasts,
                    "verdict_counts": verdict_counts,
                    "max_bf10": report.get("max_bf10"),
                    "max_posterior_prob_alternative": report.get("max_posterior_prob_alternative"),
                },
            )
        return _dimension(
            "bayesian",
            "JZS 贝叶斯补充证据",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "已请求贝叶斯补充分析但不可用：" + str(report.get("reason") or "未知原因"),
        )
    return _dimension(
        "bayesian",
        "JZS 贝叶斯补充证据",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有贝叶斯补充分析：频率论 p 值只能说明「与零假设不相容」，不能直接给出「效应存在」或「支持零假设」的后验概率；BF10、P(H1|D)、P(δ>0|D) 与后验区间可作为互补证据",
        remedy="用 --bayesian（配合 --bayesian-prior-scale，先验尺度需预先声明）重跑本轮对比分析",
    )


def _pcurve_dimension(
    analysis: Mapping[str, Any],
    enabled_extensions: Mapping[str, bool],
) -> dict[str, Any]:
    report = as_mapping(analysis.get("pcurve"))
    if enabled_extensions.get("pcurve") and report:
        if report.get("available"):
            pcurve = as_mapping(report.get("pcurve_tests"))
            verdict = str(pcurve.get("verdict") or "not_evaluable")
            n_sig = int(report.get("n_significant") or 0)
            n_contrasts = int(report.get("n_contrasts") or 0)
            return _dimension(
                "pcurve",
                "p-curve 证据价值与选择性汇报检测",
                STATUS_APPLIED,
                SEVERITY_INFO,
                f"已对 {n_sig}/{n_contrasts} 个显著对比做 p-curve 分析：{verdict}。右偏检验 p={_format_finite((pcurve.get('right_skew_test') or {}).get('p_value'))}，平坦检验 p={_format_finite((pcurve.get('flatness_test') or {}).get('p_value'))}",
                evidence={
                    "n_significant": n_sig,
                    "n_contrasts": n_contrasts,
                    "verdict": verdict,
                    "right_skew_p_value": (pcurve.get("right_skew_test") or {}).get("p_value"),
                    "flatness_p_value": (pcurve.get("flatness_test") or {}).get("p_value"),
                },
            )
        return _dimension(
            "pcurve",
            "p-curve 证据价值与选择性汇报检测",
            STATUS_UNEVALUABLE,
            SEVERITY_MINOR,
            "已请求 p-curve 分析但不可用：" + str(report.get("reason") or "未知原因"),
        )
    return _dimension(
        "pcurve",
        "p-curve 证据价值与选择性汇报检测",
        STATUS_MISSING,
        SEVERITY_MINOR,
        "没有 p-curve 分析：只报显著结果的可见集合可能存在选择性汇报，p-curve 右偏/平坦检验可评估证据价值与检测 p-hacking 风险",
        remedy="用 --pcurve（可配 --pcurve-holm 使用校正后 p 值）重跑本轮对比分析",
    )


def analysis_plan_coverage(
    analysis: Mapping[str, Any],
    *,
    preregistration_coverage: Mapping[str, Any] | None = None,
    enabled_extensions: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """审计本轮对比分析实际生效的方法学保障。

    ``analysis`` 是 ``print_comparison_analysis`` 返回的结构化结果
    （``comparison_analysis.json`` 的同构 payload）。可选地传入
    ``preregistration_coverage``（``--compare-preregistration`` 的核对
    结果）与 ``enabled_extensions``（本轮显式开启的可选分析）。

    返回结构：

    - ``dimensions``：逐维度的 ``status``/``severity``/``evidence``/
      ``message``/``remedy``；
    - ``conclusion_strength``：``confirmatory`` / ``supportive`` /
      ``exploratory``；
    - ``action_items``：按严重度排序的可执行补救动作。

    该函数只做审计与说明，不修改任何统计量，也不改变既有判定。
    """
    requested_extensions = {
        str(key): bool(value) for key, value in (enabled_extensions or {}).items()
    }
    extensions = {key: requested_extensions.get(key, False) for key in _EXTENSION_KEYS}
    # 不在 _EXTENSION_KEYS 里的扩展键不静默丢弃：保留请求标记并
    # 单列 unaudited_extensions，使 mainflow 与覆盖维度的漂移可见
    # （旧实现只保留白名单键，trajectory_analysis 被无声忽略）。
    unaudited_extensions = sorted(key for key in requested_extensions if key not in _EXTENSION_KEYS)
    for key in unaudited_extensions:
        extensions[key] = requested_extensions[key]
    dimensions = [
        _preregistration_dimension(preregistration_coverage),
        _hypothesis_alignment_dimension(analysis),
        _baseline_selection_dimension(analysis),
        _equivalence_margin_dimension(analysis),
        _controlled_variables_dimension(analysis),
        _provenance_dimension(analysis),
        _multiplicity_dimension(analysis),
        _equivalence_testing_dimension(analysis),
        _power_dimension(analysis),
        _blinding_dimension(analysis),
        _negative_controls_dimension(analysis, extensions),
        _sequential_dimension(analysis, extensions),
        _multiverse_dimension(analysis, extensions),
        _meta_analysis_dimension(analysis, extensions),
        _selection_inflation_dimension(analysis),
        _null_results_dimension(analysis),
        _run_integrity_dimension(analysis),
        _effect_calibration_dimension(analysis, extensions),
        _curve_phenotype_dimension(analysis, extensions),
        _type_sm_error_dimension(analysis, extensions),
        _seed_stability_dimension(analysis, extensions),
        _resampling_adequacy_dimension(analysis, extensions),
        _bayesian_dimension(analysis, extensions),
        _pcurve_dimension(analysis, extensions),
        _time_to_quality_dimension(analysis, extensions),
        _trajectory_dimension(analysis, extensions),
    ]
    gaps = [
        dimension
        for dimension in dimensions
        if dimension["status"] in (STATUS_MISSING, STATUS_PARTIAL)
        and dimension["severity"] in (SEVERITY_BLOCKING, SEVERITY_MAJOR)
    ]
    blocking = [dimension for dimension in gaps if dimension["severity"] == SEVERITY_BLOCKING]
    if blocking:
        strength = "exploratory"
    elif gaps:
        strength = "supportive"
    else:
        strength = "confirmatory"
    action_items = sorted(
        (
            {
                "key": dimension["key"],
                "title": dimension["title"],
                "severity": dimension["severity"],
                "action": dimension["remedy"],
                "detail": dimension["message"],
            }
            for dimension in gaps
            if dimension.get("remedy")
        ),
        key=lambda item: _SEVERITY_RANK.get(str(item["severity"]), 9),
    )
    return {
        "schema": ANALYSIS_COVERAGE_SCHEMA,
        "metric": analysis.get("metric"),
        "n_runs": analysis.get("n_runs"),
        "enabled_extensions": extensions,
        "unaudited_extensions": unaudited_extensions,
        "dimensions": dimensions,
        "n_applied": sum(1 for dimension in dimensions if dimension["status"] == STATUS_APPLIED),
        "n_gaps": len(gaps),
        "gaps": [
            {
                "key": dimension["key"],
                "title": dimension["title"],
                "status": dimension["status"],
                "severity": dimension["severity"],
                "message": dimension["message"],
            }
            for dimension in gaps
        ],
        "conclusion_strength": strength,
        "action_items": action_items,
        "note": (
            "结论强度分级只反映「分析方法学保障是否齐备」，不替代"
            "人工审阅：即使分级为 confirmatory，也仍需核对报告中的"
            "解读边界说明"
        ),
    }


def format_coverage_summary(coverage: Mapping[str, Any]) -> list[str]:
    """把覆盖审计渲染成终端可打印的多行文本。"""
    lines: list[str] = []
    strength = str(coverage.get("conclusion_strength") or "unknown")
    lines.append(
        f"分析计划覆盖：{coverage.get('n_applied')}/"
        f"{len(as_sequence(coverage.get('dimensions')))} 项方法学保障已生效，"
        f"{coverage.get('n_gaps')} 项存在缺口；结论强度={strength}"
    )
    for dimension in as_sequence(coverage.get("dimensions")):
        if not isinstance(dimension, Mapping):
            continue
        status = str(dimension.get("status"))
        severity = str(dimension.get("severity"))
        marker = {
            STATUS_APPLIED: "OK",
            STATUS_PARTIAL: "PARTIAL",
            STATUS_MISSING: "MISSING",
            STATUS_UNEVALUABLE: "N/A",
        }.get(status, status)
        lines.append(
            f"  [{marker}/{severity}] {dimension.get('title')}：{dimension.get('message')}"
        )
    unaudited = [str(item) for item in as_sequence(coverage.get("unaudited_extensions"))]
    if unaudited:
        lines.append(
            "  [unaudited] 以下扩展已请求但未纳入覆盖维度（请同步 "
            "_EXTENSION_KEYS 与维度实现）: " + ", ".join(unaudited)
        )
    for item in as_sequence(coverage.get("action_items")):
        if not isinstance(item, Mapping):
            continue
        lines.append(f"  → [{item.get('severity')}] {item.get('title')}：{item.get('action')}")
    lines.append(f"  说明：{coverage.get('note')}")
    return lines
