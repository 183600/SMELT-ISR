"""已实现但此前无法从 CLI 触达的结果分析扩展。

本模块把散落在 ``exp/part_*.py`` 里、只能被测试调用的纯分析能力
接成 ``--compare`` 的正式入口：

- ``run_meta_analysis``：跨对比的随机效应元分析（DerSimonian-Laird
  为主口径，并列给出 REML 敏感性估计，见 ``exp.analysis.reml_meta``），
  给出 τ²/I²/Cochran's Q 与预测区间，量化不同套件之间的效应异质性；
- ``run_sequential_analysis``：重复查看结果后的 α 花费校正，防止
  「看到显著就停」把 I 类错误率撑大；边界用精确群体序贯标定
  （见 ``exp.analysis.sequential``），FWER 恰好等于 alpha；
- ``run_negative_controls``：标签置换零分布 + 种子区组内受限置换
  （配对符号翻转，见 ``exp.analysis.restricted_permutation``）+
  参数检验与置换检验的逐对比一致性核对，确认「观测到的差异」超出
  偶然范围、且分析管线本身没有系统性偏移。

三个扩展都是**只读**的：不重新训练、不修改任何已有统计量，只在
``comparison_analysis.json`` 里追加新字段。
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from exp._helpers import _stable_factor_key
from exp.analysis import reml_meta, restricted_permutation
from exp.analysis import sequential as sequential_exact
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


def run_meta_analysis(
    contrasts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """跨对比随机效应元分析（DL 主口径 + REML 敏感性并列）。

    每个对比贡献一个效应量（``delta``）与标准误（``se``）；混杂或
    缺标准误的对比被剔除并记录在 ``excluded`` 里，不静默丢弃。
    套件数不足时返回 ``available=False`` 并说明原因，而不是中断
    整轮分析。

    headline 口径仍是预注册声明的 DerSimonian-Laird（
    ``exp/part_050_meta``）；成功后会并列附加 ``reml_sensitivity``
    块（REML 迭代估计的 τ² 与汇总，见 ``exp.analysis.reml_meta``），
    用于核对 DL 的矩估计 τ² 在小 k 时是否偏乐观。新增字段只增不改。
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
    if not result.get("available", True):
        payload["reason"] = result.get("reason") or "unknown"
        payload["n_contrasts"] = len(records)
        return payload
    result["reml_sensitivity"] = _reml_sensitivity_block(result)
    payload["available"] = True
    payload["result"] = result
    payload["excluded"] = [dict(entry) for entry in as_sequence(result.get("excluded"))]
    payload["summary"] = format_meta_summary(result)
    payload["n_contrasts"] = len(records)
    return payload


def _reml_sensitivity_block(result: Mapping[str, Any]) -> dict[str, Any]:
    """从 DL 元分析结果构造 REML 敏感性块（不抛异常，失败给原因）。"""
    effects = as_sequence(result.get("effects"))
    variances = as_sequence(result.get("variances"))
    labels = as_sequence(result.get("labels")) or None
    try:
        reml_result = reml_meta.meta_analyze_reml(effects, variances, labels)
    except ValueError as error:
        return {"available": False, "reason": str(error)}
    random_reml = as_mapping(reml_result.get("random_reml"))
    tau_squared = as_finite_float(random_reml.get("tau_squared"))
    return {
        "available": True,
        "method": str(reml_result.get("method")),
        "k": reml_result.get("k"),
        "tau_squared": tau_squared,
        "tau": as_finite_float(random_reml.get("tau")),
        "estimate": as_finite_float(random_reml.get("estimate")),
        "se": as_finite_float(random_reml.get("se")),
        "ci95_low": as_finite_float(random_reml.get("ci95_low")),
        "ci95_high": as_finite_float(random_reml.get("ci95_high")),
        "p_value_two_sided": as_finite_float(random_reml.get("p_value_two_sided")),
        "tau_squared_dl": as_mapping(result.get("heterogeneity")).get("tau_squared"),
        "note": str(reml_result.get("note")),
    }


def format_meta_summary(result: Mapping[str, Any]) -> str:
    """把元分析结果渲染成可打印的简短文本。"""
    random_effects = as_mapping(result.get("random_dl"))
    heterogeneity = as_mapping(result.get("heterogeneity"))
    prediction = as_mapping(result.get("prediction_interval"))
    fixed = as_mapping(result.get("fixed"))
    # meta_analyze_contrasts 的结果没有 method / note 键：方法名取
    # 缺省值，说明行只在存在时输出（此前打印「元分析（None，k=3）」
    # 和一行「None」）。
    method = result.get("method") or "DerSimonian-Laird"
    lines = [
        f"元分析（{method}，k={result.get('k')}）",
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
    reml_sensitivity = as_mapping(result.get("reml_sensitivity"))
    if reml_sensitivity.get("available"):
        lines.append(
            "  REML 敏感性: "
            f"θ̂={_format_number(reml_sensitivity.get('estimate'))} "
            f"(SE={_format_number(reml_sensitivity.get('se'))}), "
            f"τ²={_format_number(reml_sensitivity.get('tau_squared'))}"
            f"（DL τ²={_format_number(reml_sensitivity.get('tau_squared_dl'))}）"
        )
    elif reml_sensitivity:
        lines.append(f"  REML 敏感性不可用：{reml_sensitivity.get('reason', '未知原因')}")
    note = result.get("note")
    if isinstance(note, str) and note.strip():
        lines.append(f"  {note}")
    return "\n".join(lines)


def compute_sequential_boundaries(
    n_looks: int | Sequence[float],
    alpha: float = _ALPHA,
    shape: str = "obrien_fleming",
    *,
    boundary_type: str | None = None,
) -> list[dict[str, Any]]:
    """给出群体序贯边界（精确标定，FWER 恰好 = alpha）。

    ``n_looks`` 可以是查看次数（信息分数等分 ``t_k = k / K``，旧
    接口；种子逐步加入时的保守近似），也可以是严格递增、末次为 1
    的信息分数序列（精确口径）。``boundary_type`` 是旧接口的兼容
    别名。

    标定从 union bound 升级为 **精确群体序贯边界**（Armitage–
    McPherson–Rowe 递归数值积分，见 ``exp.analysis.sequential``）：
    union bound 把各次查看的越界概率之和凑到 alpha，忽略了统计量
    之间的相关，边界系统性偏大；精确标定在同样的 FWER = alpha 下
    边界更紧、功效更高。输出记录保留旧字段（``critical_z`` /
    ``critical_p`` / …），新增 ``calibration``（标定方法）、
    ``cumulative_alpha``（到该次查看的累计越界概率）与
    ``incremental_alpha``（该次查看的条件花费）三个字段。
    """
    if boundary_type is not None:
        shape = boundary_type
    boundaries = sequential_exact.exact_shape_boundaries(n_looks, alpha, shape)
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
    - ``boundary``：按所选形状**精确标定**的群体序贯边界（末期比
      Bonferroni 宽松、比 union bound 紧，且 FWER 恰好 = alpha）；
    - ``unchanged``：未做任何查看的最终分析（单次查看）。
    """
    records = [dict(contrast) for contrast in contrasts if isinstance(contrast, Mapping)]
    if n_looks is None:
        # 旧运行/损坏 config 的 paired_seeds 可能是不可哈希记录（如 list），
        # 直接用 set 去重会抛 TypeError: unhashable type，打断整轮 --compare；
        # 统一经稳定键归一化后再计数（种子标签本身不参与序贯边界计算）。
        seeds = {
            _stable_factor_key(seed)
            for contrast in records
            for seed in as_sequence(contrast.get("paired_seeds"))
        }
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
        # 「校正后不再显著」按本模块的主口径（精确标定的序贯边界）
        # 计数，与 entry 的 verdict 一致；此前按 Bonferroni 计数，通过
        # 边界但未通过 Bonferroni 的对比会被同时报告为「校正后仍显著」
        # 和「校正后不再显著」。
        if significant_unchanged and not significant_boundary:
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
            "信息分数按等分近似（t_k = k/K）；边界经精确群体序贯标定"
            "（递归数值积分），K 次查看下 FWER 恰好 = alpha，比 union "
            "bound 标定更紧。若分析期间只做了一次最终查看（没有中间"
            "查看），本校正可以不做。"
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
            f"  [warn] {changed} 个对比在未校正时显著、序贯校正后"
            "不再显著：若分析期间曾反复查看结果并据此决定是否继续，"
            "这类「显著」可能是选择性停止造成的"
        )
    for entry in as_sequence(report.get("entries")):
        if not isinstance(entry, Mapping):
            continue
        if not entry.get("significant_unchanged"):
            continue
        marker = "  [significant]"
        # 标记同样按序贯边界的主口径选择，与 verdict 一致。
        if not entry.get("significant_boundary"):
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
    paired = as_mapping(report.get("paired_permutation"))
    if paired:
        lines.append(f"  {restricted_permutation.format_paired_permutation_summary(paired)}")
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
        # run_negative_controls 已把「不可用」的原因同时写进 advisories
        # （上面带 [warn] 打印过）；这里只在该原因不在 advisories 里时
        # 才单独输出，避免同一句话在终端出现两次。
        unavailable = f"零权重负对照不可用：{zwc.get('reason', '未知原因')}"
        if unavailable not in {str(advisory) for advisory in as_sequence(report.get("advisories"))}:
            lines.append(f"  {unavailable}")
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
    first_row: Mapping[str, Any] | None = None
    for row in run_rows:
        if isinstance(row, Mapping) and row.get("path"):
            first_row = row
            break
    if first_row is None:
        return None
    first_path = str(first_row["path"])
    # 报告里用行标签（``row["run"]``）指代运行，不写真实路径：盲分析
    # 下 ``run`` 是盲标签，而 ``path`` 仍是真实目录，写进 advisory 与
    # comparison_analysis.json 会泄露被盲化的运行身份。
    display_name = str(first_row.get("run") or first_path)
    blinded = bool(first_row.get("blinding"))
    best_ckpt = Path(first_path) / "best.pt"
    if best_ckpt.exists():
        result = run_zero_weight_control(
            checkpoint_path=str(best_ckpt),
            metric=metric,
        )
        if blinded and isinstance(result, dict):
            result = dict(result)
            result["source"] = display_name
        return result
    return {
        "applicable": False,
        "control_type": "zero_weight",
        "reason": (
            f"首个运行目录（{display_name}）下未找到 best.pt；"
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
    """负对照：标签置换零分布 + 种子区组受限置换 + 一致性核对。

    三个部分：

    1. **全局零分布**：把判定指标在实验单元之间随机重排，得到
       「没有任何真实差异时各单元之间最大差异」的分布；观测差异
       落在这个分布的尾部之外，才谈得上超出偶然范围。注意全局重排
       假设所有运行值可交换——在随机化区组设计（同 seed 跨臂配对）
       下，种子效应会破坏该假设，因此只作参考口径。
    2. **种子区组受限置换**（``paired_permutation``）：对每个共同
       seed 的配对差值做符号翻转（见
       ``exp.analysis.restricted_permutation``），保留区组结构，
       是可交换性成立的零分布。与全局零分布的显著性判定不一致时
       给出 advisory。
    3. **逐对比校准**：把参数检验（t/Welch）的 p 值与配对符号翻转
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
        "paired_permutation": None,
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

    # 种子区组受限置换（配对符号翻转）：保留区组结构的零分布，
    # 与全局置换（pool 后重排）并列。两者显著性判定不一致时，
    # 优先信任受限置换——可交换性假设在配对结构内成立。
    paired = restricted_permutation.paired_sign_flip_null(
        run_rows,
        contrasts,
        metric=metric,
        n_permutations=int(n_permutations),
        seed=int(seed),
    )
    payload["paired_permutation"] = paired
    if paired.get("available"):
        paired_min_p = as_finite_float(paired.get("min_p_value"))
        global_p = payload["global_p_value"]
        if (
            paired_min_p is not None
            and global_p is not None
            and (paired_min_p <= _ALPHA) != (global_p <= _ALPHA)
        ):
            advisories.append(
                "全局置换零分布与种子区组受限置换的显著性判定不一致"
                f"（全局 p={global_p:.4f}，受限置换最小 p={paired_min_p:.4f}）："
                "全局重排假设所有运行值可交换，在随机化区组设计下会被"
                "种子效应破坏；应以受限置换（配对符号翻转）口径为准"
            )
    # 未覆盖的对比无论受限置换整体是否可用都要提示：部分对比可
    # 配对、部分不可时，未覆盖的对比此前只留在 JSON 里，终端摘要
    # 看不到它们没有受限置换证据。
    if paired.get("unresolved"):
        advisories.append(
            "种子区组受限置换未覆盖全部对比："
            + "；".join(
                f"{item.get('label')}（{item.get('reason')}）"
                for item in as_sequence(paired.get("unresolved"))
                if isinstance(item, Mapping)
            )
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
