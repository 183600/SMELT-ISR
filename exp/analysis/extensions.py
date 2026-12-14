"""已实现但此前无法从 CLI 触达的结果分析扩展。

本模块把散落在 ``exp/part_*.py`` 里、只能被测试调用的纯分析能力
接成 ``--compare`` 的正式入口：

- ``run_meta_analysis``：跨对比的随机效应元分析（DerSimonian-Laird），
  给出 τ²/I²/Cochran's Q 与预测区间，量化不同套件之间的效应异质性；
- ``run_sequential_analysis``：重复查看结果后的 α 花费校正，防止
  「看到显著就停」把 I 类错误率撑大；
- ``run_negative_controls``：标签置换零分布 + 参数检验与置换检验的
  逐对比一致性核对，确认「观测到的差异」超出偶然范围、且分析管线
  本身没有系统性偏移。

三个扩展都是**只读**的：不重新训练、不修改任何已有统计量，只在
``comparison_analysis.json`` 里追加新字段。
"""

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

from exp.analysis._coerce import as_finite_float, as_mapping, as_sequence
from exp.analysis._format import format_finite as _format_number
from exp.part_050_meta import meta_analyze_contrasts
from exp.part_054_negative_controls import (
    run_label_permutation_control,
    run_zero_weight_control,
)

META_ANALYSIS_SCHEMA = "smelt-isr/meta-analysis-extension/v1"
SEQUENTIAL_SCHEMA = "smelt-isr/sequential-analysis/v1"
NEGATIVE_CONTROLS_SCHEMA = "smelt-isr/negative-controls/v1"

_ALPHA = 0.05
_MIN_LOOKS = 1
_MAX_BOUNDARY_SCALE = 20.0
_BOUNDARY_SCALE_STEPS = 200
_SEQUENTIAL_BOUNDARY_SHAPES = (
    "obrien_fleming",
    "pocock",
    "wang_tsiatis",
)


def _normal_sf(z: float) -> float:
    """标准正态上尾概率 P(Z > z)。"""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _normal_quantile(probability: float) -> float:
    """标准正态分位数（二分法，仅用于 alpha 临界值）。"""
    if not 0.0 < probability < 1.0:
        raise ValueError("分位数概率必须落在 (0, 1)")
    low = -40.0
    high = 40.0
    for _ in range(_BOUNDARY_SCALE_STEPS):
        middle = (low + high) / 2.0
        if _normal_sf(middle) > probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def run_meta_analysis(
    contrasts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """跨对比随机效应元分析。

    每个对比贡献一个效应量（``delta``）与标准误（``se``）；混杂或
    缺标准误的对比被剔除并记录在 ``excluded`` 里，不静默丢弃。
    套件数不足时返回 ``available=False`` 并说明原因，而不是中断
    整轮分析。
    """
    payload: dict[str, Any] = {
        "schema": META_ANALYSIS_SCHEMA,
        "available": False,
        "reason": None,
        "result": None,
        "summary": None,
        "excluded": [],
    }
    records = [dict(contrast) for contrast in contrasts if isinstance(contrast, Mapping)]
    try:
        result = meta_analyze_contrasts(records)
    except ValueError as error:
        payload["reason"] = str(error)
        payload["n_contrasts"] = len(records)
        return payload
    payload["available"] = True
    payload["result"] = result
    payload["excluded"] = [dict(entry) for entry in as_sequence(result.get("excluded"))]
    payload["summary"] = format_meta_summary(result)
    payload["n_contrasts"] = len(records)
    return payload


def format_meta_summary(result: Mapping[str, Any]) -> str:
    """把元分析结果渲染成可打印的简短文本。"""
    random_effects = as_mapping(result.get("random_dl"))
    heterogeneity = as_mapping(result.get("heterogeneity"))
    prediction = as_mapping(result.get("prediction_interval"))
    fixed = as_mapping(result.get("fixed"))
    lines = [
        f"元分析（{result.get('method')}，k={result.get('k')}）",
        "  随机效应汇总: θ̂="
        f"{_format_number(random_effects.get('estimate'))} "
        f"(SE={_format_number(random_effects.get('se'))}, "
        f"95% CI [{_format_number(random_effects.get('ci95_low'))}, "
        f"{_format_number(random_effects.get('ci95_high'))}])",
        "  固定效应汇总: θ̂="
        f"{_format_number(fixed.get('estimate'))} "
        f"(SE={_format_number(fixed.get('se'))})",
        "  异质性: "
        f"Q={_format_number(heterogeneity.get('q'))} "
        f"(df={heterogeneity.get('df')}, "
        f"p={_format_number(heterogeneity.get('p_value'), '.4f')}), "
        f"I²={_format_number(heterogeneity.get('i_squared'), '.1%')}, "
        f"H²={_format_number(heterogeneity.get('h_squared'))}, "
        f"τ²={_format_number(heterogeneity.get('tau_squared'))}",
        "  预测区间: ["
        f"{_format_number(prediction.get('low'))}, "
        f"{_format_number(prediction.get('high'))}]",
    ]
    excluded = as_sequence(result.get("excluded"))
    if excluded:
        details = "; ".join(
            f"{entry.get('label', entry.get('index'))}（{entry.get('reason')}）"
            for entry in excluded
            if isinstance(entry, Mapping)
        )
        lines.append(f"  已剔除套件: {details}")
    lines.append(f"  {result.get('note')}")
    return "\n".join(lines)


def _boundary_shape(information_fraction: float, shape: str) -> float:
    """单次查看的边界形状（未做 union bound 标定）。"""
    if shape == "obrien_fleming":
        return 1.0 / math.sqrt(information_fraction)
    if shape == "wang_tsiatis":
        return math.pow(information_fraction, -0.25)
    if shape == "pocock":
        return 1.0
    raise ValueError(
        "未知序贯边界形状: "
        + repr(shape)
        + "，可用: "
        + " / ".join(_SEQUENTIAL_BOUNDARY_SHAPES)
    )


def _solve_boundary_scale(
    shape_values: Sequence[float],
    alpha: float,
) -> float:
    """标定边界缩放因子，使各次查看的越界概率之和恰好等于 alpha。

    这给出 **union bound** 口径的群体序贯边界：无论分析者在哪一次
    查看后停止，总的 I 类错误率都不超过 alpha。O'Brien-Fleming 形状
    在早期查看时更保守、末期更宽松，但 union bound 标定后末期边界
    仍严于未标定的名义 alpha。
    """

    def total(scale: float) -> float:
        return sum(2.0 * _normal_sf(scale * value) for value in shape_values)

    low = 0.05
    high = _MAX_BOUNDARY_SCALE
    if total(low) < alpha:
        return low
    for _ in range(_BOUNDARY_SCALE_STEPS):
        middle = (low + high) / 2.0
        if total(middle) > alpha:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def compute_sequential_boundaries(
    n_looks: int,
    alpha: float = _ALPHA,
    shape: str = "obrien_fleming",
    *,
    boundary_type: str | None = None,
) -> list[dict[str, Any]]:
    """给出 ``n_looks`` 次查看的群体序贯边界。

    信息分数按等分近似（``t_k = k / K``）：种子是逐步加入的，
    实际信息增量并不严格等分，这里取保守的等分近似并在报告中
    声明。``boundary_type`` 是旧接口的兼容别名。
    """
    if boundary_type is not None:
        shape = boundary_type
    try:
        looks = int(n_looks)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("序贯查看次数必须是整数") from error
    if looks < _MIN_LOOKS:
        raise ValueError("序贯查看次数必须至少为 1")
    try:
        alpha_value = float(alpha)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("序贯显著性水平必须是有限数值") from error
    if not math.isfinite(alpha_value) or not 0.0 < alpha_value < 1.0:
        raise ValueError("序贯显著性水平必须落在 (0, 1) 内")
    z_alpha = _normal_quantile(alpha_value / 2.0)
    shape_values = [
        z_alpha * _boundary_shape(index / looks, shape)
        for index in range(1, looks + 1)
    ]
    scale = _solve_boundary_scale(shape_values, alpha_value)
    boundaries: list[dict[str, Any]] = []
    for index, value in enumerate(shape_values, start=1):
        critical_z = scale * value
        critical_p = 2.0 * _normal_sf(critical_z)
        boundaries.append(
            {
                "look": index,
                "information_fraction": index / looks,
                "critical_z": critical_z,
                "critical_p": critical_p,
                "efficacy_z": critical_z,
                "efficacy_p": critical_p,
                "futility_z": None,
                "shape": shape,
            }
        )
    return boundaries


def run_sequential_analysis(
    contrasts: Sequence[Mapping[str, Any]],
    *,
    n_looks: int | None = None,
    alpha: float = _ALPHA,
    shape: str = "obrien_fleming",
) -> dict[str, Any]:
    """对「可能反复查看过结果」的分析做 α 花费校正。

    ``n_looks`` 是分析者在最终分析前查看过中间结果的次数；缺省时
    取对比中出现过的不同种子数（保守假设：每加一个种子就查看一次）。

    给出三种口径：

    - ``bonferroni``：``p × K`` 的 union bound 校正（最保守）；
    - ``boundary``：按所选形状标定后的群体序贯边界（末期比
      Bonferroni 宽松，但仍保证 FWER ≤ alpha）；
    - ``unchanged``：未做任何查看的最终分析（单次查看）。
    """
    records = [dict(contrast) for contrast in contrasts if isinstance(contrast, Mapping)]
    if n_looks is None:
        seeds = {seed for contrast in records for seed in as_sequence(contrast.get("paired_seeds"))}
        looks = max(len(seeds), _MIN_LOOKS)
    else:
        try:
            looks = int(n_looks)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("序贯查看次数必须是整数") from error
        if looks < _MIN_LOOKS:
            raise ValueError("序贯查看次数必须至少为 1")
    boundaries = compute_sequential_boundaries(looks, alpha=alpha, shape=shape)
    final_boundary = boundaries[-1]
    entries: list[dict[str, Any]] = []
    n_changed = 0
    for contrast in records:
        p_value = as_finite_float(contrast.get("p_value"))
        if p_value is None:
            continue
        label = f"{contrast.get('baseline')}→{contrast.get('variant')}"
        bonferroni_p = min(1.0, p_value * looks)
        significant_unchanged = p_value <= alpha
        significant_bonferroni = bonferroni_p <= alpha
        significant_boundary = final_boundary["critical_p"] >= p_value
        if significant_unchanged and not significant_bonferroni:
            n_changed += 1
        entries.append(
            {
                "label": label,
                "p_value": p_value,
                "p_value_bonferroni": bonferroni_p,
                "critical_p_final": final_boundary["critical_p"],
                "significant_unchanged": significant_unchanged,
                "significant_bonferroni": significant_bonferroni,
                "significant_boundary": significant_boundary,
                "verdict": _sequential_verdict(
                    significant_unchanged,
                    significant_bonferroni,
                    significant_boundary,
                ),
            }
        )
    return {
        "schema": SEQUENTIAL_SCHEMA,
        "available": True,
        "n_looks": looks,
        "alpha": alpha,
        "boundary": shape,
        "boundaries": boundaries,
        "critical_z_final": final_boundary["critical_z"],
        "critical_p_final": final_boundary["critical_p"],
        "n_contrasts": len(entries),
        "n_significance_changed": n_changed,
        "entries": entries,
        "note": (
            "信息分数按等分近似（t_k = k/K）；边界经 union bound 标定，"
            "保证 K 次查看下 FWER ≤ alpha。若分析期间只做了一次最终"
            "查看（没有中间查看），本校正可以不做。"
        ),
    }


def _sequential_verdict(
    unchanged: bool,
    bonferroni: bool,
    boundary: bool,
) -> str:
    if unchanged and bonferroni and boundary:
        return "significant_under_all_corrections"
    if unchanged and boundary:
        return "significant_under_boundary_only"
    if unchanged:
        return "significant_only_without_correction"
    return "not_significant"


def format_sequential_summary(report: Mapping[str, Any]) -> list[str]:
    """把序贯校正结果渲染成终端可打印的多行文本。"""
    lines = [
        f"[sequential] 序贯检验 α 花费校正（{report.get('boundary')} 形状，"
        f"K={report.get('n_looks')} 次查看，α={report.get('alpha')}；"
        f"末期临界 z={_format_number(report.get('critical_z_final'), '.4f')}，"
        f"临界 p={_format_number(report.get('critical_p_final'), '.4g')}）"
    ]
    changed = int(report.get("n_significance_changed") or 0)
    if changed:
        lines.append(
            f"  [warn] {changed} 个对比在未校正时显著、union bound 校正后"
            "不再显著：若分析期间曾反复查看结果并据此决定是否继续，"
            "这类「显著」可能是选择性停止造成的"
        )
    for entry in as_sequence(report.get("entries")):
        if not isinstance(entry, Mapping):
            continue
        if not entry.get("significant_unchanged"):
            continue
        marker = "  [significant]"
        if not entry.get("significant_bonferroni"):
            marker = "  [significant-without-correction]"
        lines.append(
            f"{marker} {entry.get('label')}：p={_format_number(entry.get('p_value'), '.4g')}"
            f"，校正后 p={_format_number(entry.get('p_value_bonferroni'), '.4g')}"
            f"（{entry.get('verdict')}）"
        )
    lines.append(f"  说明：{report.get('note')}")
    return lines


def format_negative_controls_summary(report: Mapping[str, Any]) -> list[str]:
    """把负对照结果渲染成终端可打印的多行文本。"""
    lines = [
        f"[negative-controls] 负对照与置换零分布（指标={report.get('metric')}，"
        f"判定={report.get('verdict')}）"
    ]
    if not report.get("available"):
        lines.append(f"  不可用：{report.get('reason')}")
    else:
        global_p = report.get("global_p_value")
        lines.append(
            "  标签置换零分布下最大单元间差异的 p 值="
            f"{_format_number(global_p, '.4g')}"
            + (
                "（观测差异超出偶然范围）"
                if global_p is not None and global_p <= _ALPHA
                else "（观测差异未超出偶然范围）"
            )
        )
    checked = int(report.get("n_contrasts_checked") or 0)
    disagreements = int(report.get("n_significance_disagreements") or 0)
    lines.append(
        f"  参数检验与置换检验逐对比核对：{checked} 个对比，{disagreements} 个显著性判定不一致"
    )
    for entry in as_sequence(report.get("disagreements")):
        if not isinstance(entry, Mapping):
            continue
        lines.append(
            f"    [discrepant] {entry.get('label')}：参数检验 p="
            f"{_format_number(entry.get('p_value_parametric'), '.4g')}，"
            f"置换检验 p={_format_number(entry.get('p_value_randomization'), '.4g')}"
        )
    lines.extend(f"  [warn] {advisory}" for advisory in as_sequence(report.get("advisories")))
    zwc = report.get("zero_weight_control")
    if isinstance(zwc, Mapping) and zwc.get("applicable"):
        lines.append(
            "  零权重负对照：匹配 "
            f"{zwc.get('n_zeroed_params', 0)} 个参数键（"
            f"{zwc.get('n_zeroed_elements', 0)} 个元素，模式 "
            f"{zwc.get('patterns', [])}），源自 {zwc.get('source', '未知')}"
        )
    elif isinstance(zwc, Mapping):
        lines.append(f"  零权重负对照不可用：{zwc.get('reason', '未知原因')}")
    return lines


def _collect_contrast_entries(
    contrasts: Sequence[Mapping[str, Any]],
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    """逐对比校准：参数检验与置换检验的显著性一致性核对。"""
    entries: list[dict[str, Any]] = []
    for contrast in contrasts:
        if not isinstance(contrast, Mapping):
            continue
        parametric = as_finite_float(contrast.get("p_value"))
        randomized = as_finite_float(contrast.get("randomization_p_value"))
        if parametric is None or randomized is None:
            continue
        parametric_significant = parametric <= _ALPHA
        randomized_significant = randomized <= _ALPHA
        label = f"{contrast.get('baseline')}→{contrast.get('variant')}"
        entry = {
            "label": label,
            "p_value_parametric": parametric,
            "p_value_randomization": randomized,
            "p_value_gap": abs(parametric - randomized),
            "significant_parametric": parametric_significant,
            "significant_randomization": randomized_significant,
            "agree": parametric_significant == randomized_significant,
        }
        entries.append(entry)
        if not entry["agree"]:
            payload["n_significance_disagreements"] += 1
            payload["disagreements"].append(entry)
    return entries


def _run_zero_weight_control_for_runs(
    run_rows: Sequence[Mapping[str, Any]],
    metric: str,
) -> dict[str, Any] | None:
    """零权重负对照：从首个运行目录的 best.pt 加载模型权重，输出零化
    计划（哪些权重若置零会对验证损失产生影响），用于验证延迟合并
    机制中各组件的必要性。只读，不修改任何已有文件。
    """
    first_path = None
    for row in run_rows:
        if isinstance(row, Mapping) and row.get("path"):
            first_path = str(row["path"])
            break
    if not first_path:
        return None
    best_ckpt = Path(first_path) / "best.pt"
    if best_ckpt.exists():
        return run_zero_weight_control(
            checkpoint_path=str(best_ckpt),
            metric=metric,
        )
    return {
        "applicable": False,
        "control_type": "zero_weight",
        "reason": (
            f"首个运行目录 {first_path} 下未找到 best.pt；"
            "零权重负对照需要模型权重才能给出零化计划。"
        ),
        "source": None,
        "matched_keys": [],
        "n_zeroed_params": 0,
        "n_zeroed_elements": 0,
        "patterns": [],
    }


def run_negative_controls(
    rows: Sequence[Mapping[str, Any]],
    contrasts: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    n_permutations: int = 1000,
    seed: int = 20261129,
) -> dict[str, Any]:
    """负对照：标签置换零分布 + 参数检验/置换检验一致性核对。

    两部分：

    1. **全局零分布**：把判定指标在实验单元之间随机重排，得到
       「没有任何真实差异时各单元之间最大差异」的分布；观测差异
       落在这个分布的尾部之外，才谈得上超出偶然范围。
    2. **逐对比校准**：把参数检验（t/Welch）的 p 值与配对符号翻转
       置换检验的 p 值并列。两者在正态性成立时应接近；显著性与
       否不一致说明结论依赖于小样本正态近似。
    """
    payload: dict[str, Any] = {
        "schema": NEGATIVE_CONTROLS_SCHEMA,
        "metric": metric,
        "available": False,
        "reason": None,
        "global_p_value": None,
        "global_permutation": None,
        "n_contrasts_checked": 0,
        "n_significance_disagreements": 0,
        "disagreements": [],
        "max_p_value_gap": None,
        "verdict": "not_evaluable",
        "advisories": [],
    }
    advisories: list[str] = payload["advisories"]
    run_rows = [dict(row) for row in rows if isinstance(row, Mapping)]
    permutation = run_label_permutation_control(
        run_rows,
        metric,
        n_permutations=int(n_permutations),
        seed=int(seed),
    )
    if not permutation.get("applicable"):
        payload["reason"] = str(permutation.get("reason") or "置换零分布不可用")
        advisories.append(
            "标签置换零分布不可用："
            + payload["reason"]
            + "（至少需要两个实验单元且各单元有可用指标值）"
        )
    else:
        payload["available"] = True
        payload["global_permutation"] = permutation
        payload["global_p_value"] = as_finite_float(permutation.get("p_value"))
        payload["verdict"] = "consistent"

    entries = _collect_contrast_entries(contrasts, payload)
    payload["n_contrasts_checked"] = len(entries)
    gaps = [entry["p_value_gap"] for entry in entries]
    payload["max_p_value_gap"] = max(gaps) if gaps else None
    if payload["n_significance_disagreements"]:
        payload["verdict"] = "discrepant"
        advisories.append(
            f"{payload['n_significance_disagreements']}/{len(entries)} 个对比的"
            "参数检验与置换检验显著性判定不一致：结论依赖于小样本"
            "正态近似，应以置换检验口径复核"
        )
    if (
        payload["available"]
        and payload["global_p_value"] is not None
        and payload["global_p_value"] > _ALPHA
    ):
        advisories.append(
            "标签置换零分布下最大单元间差异并不罕见"
            f"（p={payload['global_p_value']:.3f}）：观测差异可能"
            "来自偶然，不能只凭 t 检验的 p 值宣称有效应"
        )

    zero_weight_result = _run_zero_weight_control_for_runs(run_rows, metric)
    if zero_weight_result is not None:
        payload["zero_weight_control"] = zero_weight_result
        if zero_weight_result.get("applicable"):
            advisories.append(
                "零权重负对照：检测到 "
                f"{zero_weight_result.get('n_zeroed_params', 0)} 个可零化参数"
                f"（共 {zero_weight_result.get('n_zeroed_elements', 0)} 个元素，"
                f"匹配模式 {zero_weight_result.get('patterns', [])}）。"
                "按 application_steps 置零后重新评估：若验证损失显著变差，"
                "说明被零化组件（如第二轮路由/专家下投影/合并权重）对任务"
                "有贡献；若损失基本不变，该组件未贡献可检出信息，对应"
                "延迟合并环节可能可被简化。"
            )
        else:
            advisories.append(f"零权重负对照不可用：{zero_weight_result.get('reason', '未知原因')}")

    return payload
