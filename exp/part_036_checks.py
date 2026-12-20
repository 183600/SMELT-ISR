from __future__ import annotations

import datetime
from typing import Dict, List

from ._helpers import _finite_float, _mean, _write_json_atomically
from exp.part_019_diagnostics import _CURVE_MEAN_METRIC
from exp.part_022_comparison_protocol import _DEFAULT_EQUIVALENCE_MARGIN
from exp.part_025_statistics import _JZS_DEFAULT_PRIOR_SCALE
from exp.part_031_ablation_coverage import _IMBALANCE_EXTREME_MAJORITY



def imbalance_metric_advisory(
    rows: List[Dict[str, object]],
    metric: str,
) -> Dict[str, object]:
    """
    类别不平衡下的指标解读提示。

    类别不平衡时 accuracy / micro F1 会被高频类抬高；极度
    不平衡（多数类 ≥99.9%，约 1:1000 以上）时 ROC-AUC 的
    FPR 分母由海量负样本决定，随机水平仍是 0.5，而随机
    PR-AUC 只有约正的 prevalence（1:1000 时 ≈0.001）：此时
    排序判定只看 PR-AUC，且必须与 chance 水平对照，不能把
    PR-AUC 的绝对值当「准确率」读。检查基于每个运行
    metrics.jsonl 记录的 val_majority_accuracy（最高频类的
    support 占比）与 val_pr_auc_macro_chance（PR-AUC 随机
    水平 = 纳入类平均 prevalence，有 AUC 记录时可用）。
    """
    report: Dict[str, object] = {
        "metric": metric,
        "max_majority_accuracy": None,
        "most_imbalanced_run": None,
        "pr_auc_chance_mean": None,
        "pr_auc_over_chance": None,
        "advisories": [],
    }

    # JSON 允许 10**400 这类超出 float 范围的整数：按不可用值
    # 跳过，不能因为单个损坏记录让整份不平衡提示崩溃。
    entries = [
        (str(row.get("run")), value)
        for row in rows
        for value in [_finite_float(
            row.get("val_majority_accuracy")
        )]
        if value is not None
    ]

    # PR-AUC 随机水平：只统计记录了该字段的运行。
    chances = [
        value
        for row in rows
        for value in [_finite_float(
            row.get("val_pr_auc_macro_chance")
        )]
        if value is not None
    ]
    chance_mean = _mean(chances)
    report["pr_auc_chance_mean"] = chance_mean

    if not entries:
        return report

    most_imbalanced_run, max_majority = max(
        entries,
        key=lambda item: item[1],
    )
    report["max_majority_accuracy"] = max_majority
    report["most_imbalanced_run"] = most_imbalanced_run

    if max_majority >= _IMBALANCE_EXTREME_MAJORITY:
        chance_text = (
            "，macro PR-AUC 的随机水平≈平均 prevalence"
            f"≈{chance_mean:.4f}"
            if chance_mean is not None
            else ""
        )
        report["advisories"].append(
            f"最高频类占比达 {max_majority:.2%}"
            f"（{most_imbalanced_run}，val_majority_accuracy，"
            "约 1:1000 以上的极度不平衡）：accuracy 与 micro "
            "口径已被常数预测主导。字节语言模型的主指标仍应是 "
            "NLL / bits-per-byte（预注册口径），并辅以类平衡 "
            "val_macro_nll；PR-AUC 只作为诊断，必须报告相对"
            "随机水平（≈平均 prevalence）的 lift，而不是把"
            "PR-AUC 绝对值当归一化准确率"
            f"{chance_text}；PR-AUC 必须显著高于该随机水平"
        )
    elif max_majority >= _IMBALANCE_DOMINANT_MAJORITY:
        report["advisories"].append(
            f"最高频类占比达 {max_majority:.1%}"
            f"（{most_imbalanced_run}，val_majority_accuracy）："
            "accuracy 与 micro 口径已被常数预测主导；主指标应"
            "保持 NLL / bits-per-byte，辅以 macro NLL 与 macro "
            "F1 诊断。ROC-AUC 对 prevalence 不敏感，但高 AUC "
            "不保证低 prevalence 下有可用的 precision/recall；"
            "PR-AUC 需按 lift 解读"
        )
    elif max_majority >= _IMBALANCE_WEAK_MAJORITY:
        report["advisories"].append(
            f"最高频类占比达 {max_majority:.1%}"
            f"（{most_imbalanced_run}）：accuracy/micro 口径"
            "参考价值有限，应同时报告 macro F1"
        )

    base_metric = _common_step_metric_base(metric) or metric
    if (
        base_metric in ("val_token_accuracy", "val_micro_f1")
        and max_majority >= _IMBALANCE_WEAK_MAJORITY
    ):
        report["advisories"].append(
            f"当前主指标 {metric} 受多数类主导：若研究问题是"
            "语言建模似然，应保留 NLL / bits-per-byte 为主指标，"
            "把 accuracy / macro F1 / PR-AUC 作为辅助诊断；"
            "只有任务本身是分类决策时才应预注册分类指标"
        )

    # 似然口径同样是频率加权的：val_loss / val_ppl / bpb 按
    # token 数加权，高频字节几乎决定全部数值，稀有字节即使
    # 完全没学会也几乎不影响它。不平衡场景下判定必须同时看
    # 类平衡口径 val_macro_nll（对出现类等权，随机水平
    # log 词表大小）。
    frequency_weighted_metrics = (
        "val_loss",
        "val_ppl",
        "val_bits_per_byte",
        _CURVE_MEAN_METRIC,
    )
    if (
        base_metric in frequency_weighted_metrics
        and max_majority >= _IMBALANCE_WEAK_MAJORITY
    ):
        report["advisories"].append(
            f"当前主指标 {metric} 按 token 频率加权："
            f"最高频类占 {max_majority:.1%}，它几乎决定全部"
            "似然值，稀有字节学没学会都看不出来；不平衡场景"
            "请同时看类平衡口径 val_macro_nll"
            "（--compare-metric val_macro_nll，随机水平 "
            "log 词表大小）"
        )
    if base_metric == "val_macro_nll":
        report["advisories"].append(
            "当前主指标是类平衡似然（val_macro_nll，对评估集"
            "中出现的类等权）：它与频率加权的 val_loss 回答的"
            "问题不同（稀有字节 vs 整体似然），结论不一致时"
            "必须同时报告两者，不要只挑对自己有利的一个"
        )

    # PR-AUC 自身必须相对随机水平解读：正类越稀疏，随机
    # PR-AUC 越低，绝对值看起来「差」不代表模型无用。
    pr_values = [
        (str(row.get("run")), value)
        for row in rows
        for value in [_finite_float(row.get(metric))]
        if value is not None
    ]
    if metric == "val_pr_auc_macro" and pr_values:
        best_run, best_value = min(pr_values, key=lambda item: item[1])
        if chance_mean is not None:
            lift = best_value - chance_mean
            report["pr_auc_over_chance"] = (
                lift if math.isfinite(lift) else None
            )
            report["pr_auc_worst_run"] = best_run
            report["advisories"].append(
                "PR-AUC 的随机水平不是 0 而是≈平均 prevalence"
                f"（{chance_mean:.4f}）：当前最差运行 {best_run} "
                f"的 {metric}={best_value:.4f}，高出随机水平 "
                + (
                    f"{lift:+.4f}；"
                    if math.isfinite(lift)
                    else "（差值超出浮点范围，无法表示）；"
                )
                + "对比 PR-AUC 时应同时报告该差值（lift），"
                "而不是只看绝对值"
            )
        else:
            report["advisories"].append(
                "运行记录缺少 val_pr_auc_macro_chance：无法"
                "给出 PR-AUC 的随机水平参照；请用新版评估"
                "（不断更新代码）重跑，或手工核对该水平"
            )
    if (
        metric == "val_roc_auc_macro"
        and max_majority >= _IMBALANCE_WEAK_MAJORITY
    ):
        extreme = max_majority >= _IMBALANCE_EXTREME_MAJORITY
        report["advisories"].append(
            "类别不平衡下 ROC-AUC 本身不因负样本多而升高"
            "（TPR/FPR 均以真实类别为条件），但高 ROC-AUC 仍"
            "可能对应低 precision/recall"
            + (
                "，随机水平 0.5 与 PR-AUC 随机水平相差"
                f"约 {max_majority:.0%} 量级的比例"
                if extreme
                else ""
            )
            + "；排序诊断请同时报告 PR-AUC 相对随机水平的 "
            "lift（--compare-metric val_pr_auc_macro_lift）"
        )

    return report



def same_seed_randomness_check(
    rows: List[Dict[str, object]],
) -> Dict[str, object]:
    """
    同种子跨运行核对初始化与首批训练数据是否逐位一致。

    统计比较假设：同一种子下，除声明因子外其余随机性来源
    相同。若共享初始化、结构分支初始化或首批训练数据指纹
    不一致，则同种子配对不再成立，显著差异不能归因到声明
    因子。旧运行缺指纹时只报告「无法核对」，不伪造一致。
    """
    groups: Dict[int, List[Dict[str, object]]] = {}
    for row in rows:
        if row.get("deterministic"):
            continue
        mode = str(row.get("mode") or "")
        if mode == "ngram":
            continue
        seed = row.get("seed")
        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
        ):
            continue
        groups.setdefault(seed, []).append(row)

    category_fields = (
        ("shared", "共享参数"),
        ("moe", "MoE 独有参数"),
        ("ffn", "稠密 FFN 独有参数"),
    )
    confounds: List[Dict[str, object]] = []
    unverified: List[str] = []
    seed_groups: List[Dict[str, object]] = []
    checked_groups = 0

    for seed in sorted(groups):
        entries = groups[seed]
        if len(entries) < 2:
            continue
        checked_groups += 1
        group_confounds: List[Dict[str, object]] = []
        group_unverified: List[str] = []

        initializations = []
        missing_init_runs = []
        for row in entries:
            init = row.get("init_fingerprints")
            if isinstance(init, dict):
                initializations.append((row, init))
            else:
                missing_init_runs.append(str(row.get("run")))
        if len(initializations) < 2:
            group_unverified.append(
                "种子 " + str(seed) + " 的运行缺少初始化指纹"
                + (
                    "（"
                    + ", ".join(missing_init_runs)
                    + "）"
                    if missing_init_runs
                    else ""
                )
            )
        else:
            if missing_init_runs:
                # 同一个种子组里只要有一半有指纹还不足以支撑
                # 「同起点」：缺少指纹的运行无法核对，必须显式
                # 列为未验证，不能因为其余运行一致就静默放过。
                group_unverified.append(
                    "种子 " + str(seed) + " 的以下运行缺少"
                    "初始化指纹，无法核对: "
                    + ", ".join(missing_init_runs)
                )
            schemes = sorted({
                str(init.get("scheme"))
                for _, init in initializations
                if init.get("scheme") is not None
            })
            if len(schemes) > 1:
                group_confounds.append({
                    "type": "initialization_scheme",
                    "seed": seed,
                    "values": {
                        str(row.get("run")): str(
                            init.get("scheme")
                        )
                        for row, init in initializations
                    },
                    "modes": sorted({
                        str(row.get("mode"))
                        for row, _ in initializations
                    }),
                })
            for category, label in category_fields:
                key = f"{category}_sha256"
                recorded = [
                    (
                        str(row.get("run")),
                        str(row.get("mode")),
                        str(init.get(key)),
                    )
                    for row, init in initializations
                    if init.get(key) is not None
                ]
                if len(recorded) < 2:
                    continue
                distinct = {digest for _, _, digest in recorded}
                if len(distinct) <= 1:
                    continue
                group_confounds.append({
                    "type": "initialization",
                    "category": category,
                    "label": label,
                    "seed": seed,
                    "values": {
                        run: digest
                        for run, _, digest in recorded
                    },
                    "modes": sorted({
                        mode for _, mode, _ in recorded
                    }),
                })

        traces = []
        missing_trace_runs = []
        for row in entries:
            trace = row.get("training_trace")
            if isinstance(trace, dict) and trace.get(
                "sha256"
            ) is not None:
                traces.append((row, trace))
            else:
                missing_trace_runs.append(str(row.get("run")))
        if len(traces) < 2:
            group_unverified.append(
                "种子 " + str(seed) + " 的运行缺少首批训练数据指纹"
                + (
                    "（"
                    + ", ".join(missing_trace_runs)
                    + "）"
                    if missing_trace_runs
                    else ""
                )
            )
        else:
            if missing_trace_runs:
                group_unverified.append(
                    "种子 " + str(seed) + " 的以下运行缺少"
                    "首批训练数据指纹，无法核对: "
                    + ", ".join(missing_trace_runs)
                )
            distinct = {
                str(trace.get("sha256"))
                for _, trace in traces
            }
            if len(distinct) > 1:
                group_confounds.append({
                    "type": "training_batch",
                    "seed": seed,
                    "values": {
                        str(row.get("run")): str(
                            trace.get("sha256")
                        )
                        for row, trace in traces
                    },
                    "modes": sorted({
                        str(row.get("mode"))
                        for row, _ in traces
                    }),
                })

        confounds.extend(group_confounds)
        unverified.extend(group_unverified)
        seed_groups.append({
            "seed": seed,
            "runs": [
                str(row.get("run")) for row in entries
            ],
            "confounds": len(group_confounds),
            "unverified": group_unverified,
        })

    return {
        "ok": not confounds,
        "groups_checked": checked_groups,
        "seed_groups": seed_groups,
        "confounds": confounds,
        "unverified": unverified,
    }



def annotate_factorial_confounds(
    factorial: Dict[str, object],
    controlled: Dict[str, object],
    coverage: Dict[str, object],
) -> None:
    """
    把受控变量违规、结构混杂与计算量不匹配挂到因子效应上。

    统计显著只说明数据里存在差异；若某个臂换了优化器/学习率/
    训练步数，或消融单元之间 k1/top_k 不同，或 B 的 FLOPs 远高
    于 local_base，这个差异就不能归因到待验证的组件。此时把
    ``claim`` 从「支持/有害/交互显著」降级为 ``confounded`` 或
    ``compute_confounded``，保留原始统计量供复核。若部分协议项
    在所有运行中都未记录，则降级为 ``unverified_controls``：
    「没记录」不等于「一致」，不能据此归因。
    """
    factorial["controlled_variables_ok"] = bool(
        controlled.get("ok")
    )
    positive_claims = {
        "supports_component",
        "harms_component",
        "interaction_detected",
    }

    if not controlled.get("ok"):
        for effect in factorial.get("effects", []):
            effect["controlled_variables_ok"] = False
            if effect.get("claim") in positive_claims:
                effect["claim"] = "confounded"
        factorial.setdefault("advisories", []).append(
            "受控变量检查存在违规：主效应/交互的差值混入了"
            "优化器/学习率/训练步数等非实验因子，不能据此"
            "声称组件有效"
        )

    unchecked_controls = [
        str(key)
        for key in (controlled.get("unchecked_keys") or [])
    ]
    if unchecked_controls:
        factorial["unchecked_control_keys"] = unchecked_controls
        for effect in factorial.get("effects", []):
            effect["uncontrolled_keys"] = list(
                unchecked_controls
            )
            if effect.get("claim") in positive_claims:
                effect["claim"] = "unverified_controls"
        factorial.setdefault("advisories", []).append(
            "以下控制项在所有运行中都没有记录，无法确认一致："
            + ", ".join(unchecked_controls)
            + "；把「未记录」当作「已控制」会把未知差异算进"
            "组件效应，显著结果不能归因"
        )

    if coverage.get("structural_confounds"):
        for effect in factorial.get("effects", []):
            effect["structural_confounded"] = True
            if effect.get("claim") in positive_claims | {
                "unverified_controls"
            }:
                effect["claim"] = "confounded"
        factorial.setdefault("advisories", []).append(
            "消融单元之间存在结构设置混杂：主效应/交互不能"
            "归因到待验证设计"
        )

    balance_confounds = coverage.get("balance_confounds") or []
    if balance_confounds:
        for effect in factorial.get("effects", []):
            effect["balance_confounded"] = True
            if effect.get("claim") in positive_claims | {
                "confounded",
                "unverified_controls",
            }:
                effect["claim"] = "balance_confounded"
        factorial.setdefault("advisories", []).append(
            "均衡损失强度（balance_coef × 有效路由宽度）在"
            "消融单元间不一致：主效应/交互混入均衡压力差异，"
            "不能归因到延迟合并或均衡损失本身"
        )

    attrition_confounds = coverage.get(
        "attrition_confounds"
    ) or []
    if attrition_confounds:
        affected_modes = set()
        for confound in attrition_confounds:
            affected_modes.update(
                str(mode)
                for mode in (confound.get("affected_modes") or [])
            )
        for effect in factorial.get("effects", []):
            involved = {
                "local_base",
                str(effect.get("delayed_mode")),
            }
            if not involved & affected_modes:
                continue
            effect["attrition_confounded"] = True
            if effect.get("claim") in positive_claims | {
                "unverified_controls",
                "confounded",
                "compute_confounded",
            }:
                effect["claim"] = "attrition_confounded"
        factorial.setdefault("advisories", []).append(
            "数值失败在消融单元间不平衡：幸存运行的条件均值"
            "不能直接归因到组件，须同时报告失败率或重跑"
        )

    randomness_confounds = coverage.get(
        "randomness_confounds"
    ) or []
    if randomness_confounds:
        affected_modes = set()
        for confound in randomness_confounds:
            affected_modes.update(
                str(mode)
                for mode in (confound.get("modes") or [])
            )
        for effect in factorial.get("effects", []):
            involved = {
                "local_base",
                str(effect.get("delayed_mode")),
            }
            if not involved & affected_modes:
                continue
            effect["randomness_confounded"] = True
            if effect.get("claim") in positive_claims | {
                "unverified_controls",
                "confounded",
                "compute_confounded",
            }:
                effect["claim"] = "randomness_confounded"
        factorial.setdefault("advisories", []).append(
            "同种子运行的初始化或首批训练数据不同：同种子配对"
            "假设不成立，主效应/交互不能归因到声明因子"
        )

    compute_confounds = {
        entry.get("delayed_mode")
        for entry in coverage.get("compute_parity", [])
        if not entry.get("matched")
    }
    compute_confounds.update(
        entry.get("delayed_mode")
        for entry in coverage.get("width_confounds", [])
    )
    compute_confounds.update(
        entry.get("delayed_mode")
        for entry in coverage.get("capacity_parity", [])
        if not entry.get("matched")
    )
    compute_confounds.discard(None)
    if compute_confounds:
        for effect in factorial.get("effects", []):
            if effect.get("delayed_mode") not in compute_confounds:
                continue
            effect["compute_confounded"] = True
            if effect.get("claim") in positive_claims | {
                "confounded",
                "unverified_controls",
            }:
                effect["claim"] = "compute_confounded"
        factorial.setdefault("advisories", []).append(
            "部分方案与 local_base 的计算量不匹配：这些方案的"
            "主效应混入计算量，须在等训练计算量指标上复核"
        )

    capacity_confounds = {
        entry.get("delayed_mode")
        for entry in coverage.get("capacity_parity", [])
        if not entry.get("matched")
    }
    capacity_confounds.discard(None)
    if capacity_confounds:
        for effect in factorial.get("effects", []):
            if effect.get("delayed_mode") not in capacity_confounds:
                continue
            effect["capacity_confounded"] = True
            if effect.get("claim") in positive_claims | {
                "confounded",
                "unverified_controls",
                "compute_confounded",
            }:
                effect["claim"] = "capacity_confounded"
        factorial.setdefault("advisories", []).append(
            "部分方案与 local_base 的参数量不匹配：即使 FLOPs "
            "对齐，多出的参数容量也可能带来收益，主效应不能"
            "归因到延迟合并本身"
        )



def _balance_width_profile(
    protocol: Dict[str, object],
) -> Optional[Dict[str, object]]:
    """
    估计一条运行的有效均衡宽度（每次路由调用的平均 top-k）。

    辅助损失在每次 ``SparseMoE.route`` 调用上约为 k（均匀路由
    下 E·sum(f_i P_i)=k），一个 Block 的 aux 是各次调用的均值：
    - smelt：每层一次路由，宽度 top_k；
    - A/B：第一轮 k1、第二轮每分支 k2，均值 (k1+k2)/2；
    - local_base：第一轮 k1、第二轮为对齐计算量的
      min(n_experts, k1*k2)；新实现把第二轮 aux 折算回 k2，
      旧实现（normalization="none"）未折算。
    该值是用于发现混杂的一阶近似，不替代实测路由统计。
    """
    if not isinstance(protocol, dict):
        return None

    mode = str(protocol.get("mode") or "")
    if mode not in {"smelt", "A", "B", "local_base"}:
        return None

    try:
        balance_coef = float(protocol.get("balance_coef"))
    except (TypeError, ValueError, OverflowError):
        return None
    if balance_coef < 0.0:
        return None

    def _as_int(key: str) -> Optional[int]:
        value = protocol.get(key)
        if value is None:
            return None
        try:
            parsed = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if parsed < 0:
            return None
        # 协议里的计数可能被手工/旧记录写成 10**400；int() 本身
        # 可以接受，但后续转成 float 计算强度会溢出。这里提前
        # 拒绝不可表示的计数，让该运行按「缺少可核对协议」跳过。
        try:
            numeric = float(parsed)
        except (OverflowError, ValueError):
            return None
        return parsed if math.isfinite(numeric) else None

    if mode == "smelt":
        top_k = _as_int("top_k")
        if top_k is None:
            return None
        return {
            "mode": mode,
            "balance_coef": balance_coef,
            "effective_width": float(top_k),
            "normalization": "not_applicable",
        }

    k1 = _as_int("k1")
    k2 = _as_int("k2")
    if k1 is None or k2 is None:
        return None

    if mode in {"A", "B"}:
        # 各自折半后再相加：k1+k2 可以先越过 float 上限，而
        # 真实平均宽度仍可能可表示。
        width = 0.5 * float(k1) + 0.5 * float(k2)
        normalization = "not_applicable"
    else:
        normalization = str(
            protocol.get("balance_width_normalization")
            or "none"
        )
        if normalization == _BALANCE_WIDTH_NORMALIZATION:
            second_width = k2
        else:
            n_experts = _as_int("n_experts")
            if n_experts is None:
                return None
            second_width = min(n_experts, k1 * k2)
        width = 0.5 * float(k1) + 0.5 * float(second_width)
    if not math.isfinite(width):
        return None

    return {
        "mode": mode,
        "balance_coef": balance_coef,
        "effective_width": width,
        "normalization": normalization,
    }



def balance_strength_report(
    rows: List[Dict[str, object]],
) -> Dict[str, object]:
    """
    核对跨运行的均衡损失强度 ``balance_coef × 有效路由宽度``。

    路由宽度不同本身不是问题（k1/k2 可以作为实验因子），但
    若宽度变化而均衡强度没有相应折算，方法效应就会与均衡
    压力混杂。系数为 0 的消融臂不施加均衡压力，不参与该
    强度比较（其全因子作用仍由消融覆盖检查负责）。
    """
    report: Dict[str, object] = {
        "applicable": False,
        # 是否真的完成了强度比较：两个早退分支（可比运行不足、
        # 施加均衡压力的有效臂不足）返回时 widths/strengths 根本
        # 没算，打印端不能把这种情况报成「一致」。
        "compared": False,
        "width_varied": False,
        "strength_varied": False,
        "confounded": False,
        "profiles": [],
        "advisories": [],
        "note": (
            "均衡强度 = balance_coef × 平均每次路由的 top-k；"
            "跨路由宽度比较时必须保持该乘积一致"
        ),
    }

    for row in rows:
        protocol = row.get("protocol")
        if not isinstance(protocol, dict):
            continue
        profile = _balance_width_profile(protocol)
        if profile is None:
            continue
        strength = (
            float(profile["balance_coef"])
            * float(profile["effective_width"])
        )
        if not math.isfinite(strength):
            # 合法但极大的 coef/width 相乘会越过 float 上限；
            # 无法参与强度比较，记录后跳过，不能写 inf。
            report.setdefault("invalid_profiles", []).append({
                "run": str(row.get("run")),
                "mode": profile["mode"],
                "reason": "balance_strength_not_finite",
            })
            continue
        report["profiles"].append({
            "run": str(row.get("run")),
            "mode": profile["mode"],
            "balance_coef": profile["balance_coef"],
            "effective_width": profile["effective_width"],
            "balance_strength": strength,
            "normalization": profile["normalization"],
        })

    profiles = report["profiles"]
    if len(profiles) < 2:
        return report

    # 均衡强度比较只看施加了均衡压力的臂：balance_coef=0 的
    # 对照臂强度恒为 0，把它算进极差会让「已按宽度折算 coef」
    # 的正确做法仍被误报为混杂（其全因子作用由消融覆盖检查
    # 负责）。少于两个有效臂时无法比较强度，直接返回。
    active_profiles = [
        profile
        for profile in profiles
        if float(profile["balance_coef"]) > 0.0
    ]
    if len(active_profiles) < 2:
        return report

    widths = [
        float(profile["effective_width"])
        for profile in active_profiles
    ]
    strengths = [
        float(profile["balance_strength"])
        for profile in active_profiles
    ]
    width_span = max(widths) - min(widths)
    strength_span = max(strengths) - min(strengths)
    # 到这里才真正做了跨臂比较：至少两个 coef>0 的臂参与了
    # 极差计算，报告允许据此给出「一致/不一致」的结论。
    report["compared"] = True
    strength_scale = max(
        1.0,
        max(abs(value) for value in strengths),
    )
    width_varied = width_span > 1e-9 * max(
        1.0,
        max(abs(value) for value in widths),
    )
    strength_varied = strength_span > 1e-9 * strength_scale

    report["width_varied"] = width_varied
    report["strength_varied"] = strength_varied
    report["applicable"] = width_varied

    if not width_varied or not strength_varied:
        return report

    report["confounded"] = True
    lowest = min(
        active_profiles,
        key=lambda item: float(item["balance_strength"]),
    )
    highest = max(
        active_profiles,
        key=lambda item: float(item["balance_strength"]),
    )
    ratio = (
        float(highest["balance_strength"])
        / float(lowest["balance_strength"])
        if float(lowest["balance_strength"]) > 0.0
        else None
    )
    if ratio is not None and math.isfinite(ratio):
        report["strength_ratio"] = ratio
    report["advisories"].append(
        "均衡强度随路由宽度变化但未被抵消："
        f"{lowest['run']}（mode={lowest['mode']}, "
        f"coef={float(lowest['balance_coef']):g}, "
        f"width={float(lowest['effective_width']):g}, "
        f"strength={float(lowest['balance_strength']):g}）"
        " vs "
        f"{highest['run']}（mode={highest['mode']}, "
        f"coef={float(highest['balance_coef']):g}, "
        f"width={float(highest['effective_width']):g}, "
        f"strength={float(highest['balance_strength']):g}）"
        + (
            f"，最高/最低={ratio:.2f}×"
            if ratio is not None
            else ""
        )
        + "。请按宽度折算 balance_coef（保持 "
        "balance_coef × width 不变）后重跑，否则路由宽度会"
        "与均衡强度混杂"
    )
    return report



def factorial_balance_strength(
    rows: List[Dict[str, object]],
) -> Dict[str, object]:
    eligible = []
    for row in rows:
        protocol = row.get("protocol")
        if not isinstance(protocol, dict):
            continue
        if str(protocol.get("mode") or "") not in {
            "local_base",
            *_DELAYED_MERGE_MODES,
        }:
            continue
        eligible.append(row)
    return balance_strength_report(eligible)



def _format_factorial_effect(effect: Dict[str, object]) -> str:
    """把一条因子效应格式化为控制台行（主分析/等计算量分析共用）。"""
    p_holm = effect.get("p_value_holm")
    if p_holm is not None:
        p_text = f"Holm p={_format_finite(p_holm)}"
    elif effect.get("p_value") is not None:
        p_text = f"p={_format_finite(effect.get('p_value'))}"
    else:
        p_text = "p=NA"
    ci_text = ""
    if (
        effect.get("ci95_low") is not None
        and effect.get("ci95_high") is not None
    ):
        ci_text = (
            " 95%CI=["
            f"{_format_finite(effect.get('ci95_low'), '+.4f')},"
            f"{_format_finite(effect.get('ci95_high'), '+.4f')}]"
        )
    adjusted_low = effect.get("ci_family_adjusted_low")
    adjusted_high = effect.get("ci_family_adjusted_high")
    adjusted_family = effect.get("ci_family_adjusted_family_size")
    if (
        adjusted_low is not None
        and adjusted_high is not None
        and isinstance(adjusted_family, int)
        and adjusted_family > 1
    ):
        ci_text += (
            "；同时95%CI=["
            f"{_format_finite(adjusted_low, '+.4f')},"
            f"{_format_finite(adjusted_high, '+.4f')}]"
            f"(Bonferroni α/{adjusted_family}，比Holm保守)"
        )
    qualifiers = []
    if effect.get("test") == "no_common_seeds":
        qualifiers.append("无共同种子，未做配对检验")
    elif not effect.get("aligned_seeds"):
        qualifiers.append("种子集合未完全对齐，仅共同子集")
    if effect.get("n_pairs", 0) < _MIN_SEEDS_FOR_STATS:
        qualifiers.append(
            f"配对种子 {effect.get('n_pairs', 0)} < "
            f"{_MIN_SEEDS_FOR_STATS}"
        )
    if (
        effect.get("randomization_method") == "exact"
        and effect.get("randomization_can_reach_significance")
        is False
    ):
        minimum = effect.get("randomization_min_attainable_p")
        required = effect.get("randomization_required_seeds")
        qualifiers.append(
            "精确符号翻转最小可达 p="
            + (
                _format_finite(minimum, ".3f")
                if isinstance(minimum, (int, float))
                else "NA"
            )
            + " > alpha（n="
            + str(effect.get("n_pairs", 0))
            + "）；"
            + (
                f"至少需 {required} 个独立种子"
                if required is not None
                else "需增加独立种子"
            )
            + "，不显著不能解读为无效应"
        )
    if effect.get("controlled_variables_ok") is False:
        qualifiers.append("受控变量检查未通过")
    if effect.get("uncontrolled_keys"):
        qualifiers.append(
            "未记录协议项: "
            + ", ".join(
                str(key)
                for key in effect["uncontrolled_keys"][:6]
            )
            + (
                " 等"
                if len(effect["uncontrolled_keys"]) > 6
                else ""
            )
        )
    if effect.get("structural_confounded"):
        qualifiers.append("消融结构设置混杂")
    if effect.get("compute_confounded"):
        qualifiers.append("计算量未对齐")
    if effect.get("capacity_confounded"):
        qualifiers.append("模型参数量未对齐")
    if effect.get("randomness_confounded"):
        qualifiers.append(
            "同种子初始化/训练数据不一致"
        )
    if effect.get("duplicate_seeds"):
        qualifiers.append("存在重复随机种子（已折叠）")
    if not effect.get("complete_seed_records", True):
        qualifiers.append(
            "存在未记录种子的运行（配对仅覆盖有种子子集）"
        )
    tost_holm = effect.get("tost_p_value_holm")
    if tost_holm is not None:
        margin_abs = effect.get("equivalence_margin_abs")
        margin_text = (
            f"±{_format_finite(margin_abs)}"
            if margin_abs is not None
            else "界=NA"
        )
        if effect.get("equivalent"):
            qualifiers.append(
                "等价 TOST Holm p="
                f"{_format_finite(tost_holm)}（{margin_text}）"
            )
        else:
            qualifiers.append(
                "未达等价 TOST Holm p="
                f"{_format_finite(tost_holm)}（{margin_text}）"
            )
    if effect.get("significant"):
        claim = {
            "supports_component": "支持该组件有效",
            "harms_component": "该组件显著变差",
            "interaction_detected": "交互显著",
            "confounded": "显著但受控变量/结构混杂，不能归因",
            "unverified_controls": (
                "显著但关键协议项未记录，不能归因"
            ),
            "compute_confounded": (
                "显著但计算量不匹配，需等计算量复核"
            ),
            "capacity_confounded": (
                "显著但参数量/容量不匹配，不能归因"
            ),
            "randomness_confounded": (
                "显著但同种子随机性未对齐，不能归因"
            ),
            "attrition_confounded": (
                "显著但数值失败率在单元间不平衡（幸存者偏差），"
                "不能归因"
            ),
        }.get(str(effect.get("claim")), "显著")
    else:
        claim = "不显著"
        if effect.get("mde_80") is not None:
            qualifiers.append(
                "80% 功效 MDE="
                f"{_format_finite(effect.get('mde_80'))}"
            )
    if effect.get("test") in (
        "paired_t",
        "welch_t",
    ) and effect.get("p_value") is not None:
        test_text = f"配对 t(n={effect.get('n_pairs', 0)})"
    else:
        test_text = "未检验"
    return (
        f"  [{effect['kind']}] {effect['design']} "
        f"{effect['description']}  "
        f"Δ={_format_finite(effect.get('mean_effect'), '+.4f')}  "
        f"{test_text} {p_text}{ci_text}  {claim}"
        + (
            "（" + "；".join(qualifiers) + "）"
            if qualifiers
            else ""
        )
    )



def equivalence_margin_preregistration(
    rows: List[Dict[str, object]],
    equivalence_margin: Optional[float],
) -> Dict[str, object]:
    """
    核对分析期使用的 TOST 等价界是否等于训练前预注册的界。

    等价界越宽，越容易把「不确定」判成「等价」；如果允许看到
    数据后再调宽 `--equivalence-margin`，等价性结论就可以被
    事后制造。训练入口已把等价界写入
    ``hypothesis_preregistration.equivalence_margin``，这里逐
    运行核对：

    - ``consistent``：当前界与全部新运行预注册值一致；
    - ``widened_post_hoc``：当前界宽于预注册界，等价结论只能
      作为探索性/非确证性结果；
    - ``narrowed_post_hoc``：当前界更窄（更严格），不构成
      「制造等价」的风险，但仍不是训练前声明的口径；
    - ``inconsistent_declarations``：不同运行预注册了不同界，
      无法裁决；
    - ``unverifiable``：旧运行没有记录，或缺当前界。
    """
    current = _finite_float(equivalence_margin)
    if current is not None and current <= 0.0:
        current = None

    declared: Dict[str, float] = {}
    missing: List[str] = []
    invalid: List[str] = []
    for row in rows:
        if _is_deterministic_run(row):
            continue
        run = str(row.get("run"))
        raw_value = row.get("hypothesis_equivalence_margin")
        if raw_value is None:
            missing.append(run)
            continue
        if isinstance(raw_value, bool) or not isinstance(
            raw_value, (int, float)
        ):
            invalid.append(run)
            continue
        # 超范围整数/非有限值按无效预注册处理，不能因为
        # 单个损坏运行让整份等价性核对崩溃。
        numeric = _finite_float(raw_value)
        if numeric is None or numeric <= 0.0:
            invalid.append(run)
            continue
        declared[run] = numeric

    values = sorted(set(declared.values()))
    report: Dict[str, object] = {
        "current_margin": current,
        "declared_margins": declared,
        "declared_values": values,
        "missing_runs": missing,
        "invalid_runs": invalid,
        "status": None,
        "ok": None,
        "widened_post_hoc": False,
        "advisories": [],
    }

    if not declared:
        report["status"] = "unverifiable"
        report["advisories"].append(
            "没有任何运行记录训练前预注册的等价界"
            "（旧版运行）：无法核对当前 --equivalence-margin "
            "是否被事后调整；等价结论只能作为探索性证据"
        )
        return report

    if len(values) > 1:
        report["status"] = "inconsistent_declarations"
        report["ok"] = False
        report["advisories"].append(
            "不同运行预注册的等价界不一致（"
            + ", ".join(format(value, "g") for value in values)
            + "）：无法确定统一的事先声明口径，等价结论只能"
            "作为探索性证据；请统一 --equivalence-margin 后重跑"
        )
        return report

    if not values:
        report["status"] = "unverifiable"
        report["ok"] = False
        report["advisories"].append(
            "没有运行预注册等价界，无法核对当前 --equivalence-margin"
        )
        return report

    declared_value = values[0]
    if current is None:
        report["status"] = "unverifiable"
        report["advisories"].append(
            "当前分析没有可用的等价界，无法与训练前预注册的 "
            f"{format(declared_value, 'g')} 核对"
        )
        return report

    if math.isclose(
        current,
        declared_value,
        rel_tol=1e-12,
        abs_tol=1e-15,
    ):
        report["status"] = "consistent"
        if missing or invalid:
            report["ok"] = None
            detail: List[str] = []
            if missing:
                detail.append(
                    "以下运行没有预注册等价界（旧版运行）: "
                    + ", ".join(missing)
                )
            if invalid:
                detail.append(
                    "以下运行的预注册等价界无效: "
                    + ", ".join(invalid)
                )
            report["advisories"].append(
                "当前等价界与已记录运行的预注册值一致，但"
                + "；".join(detail)
                + "：无法核对全部运行，等价结论只能视为对"
                "已记录运行有效"
            )
        else:
            report["ok"] = True
        return report

    report["ok"] = False
    if current > declared_value:
        report["status"] = "widened_post_hoc"
        report["widened_post_hoc"] = True
        report["advisories"].append(
            "当前等价界 "
            f"±{current:.4%} 宽于训练前预注册的 "
            f"±{declared_value:.4%}：事后放宽等价界会提高"
            "「等价」的判定率，本次等价性结论不能作为确证性"
            "证据；应使用预注册界，或把新界作为新的预注册"
            "假设重新实验"
        )
    else:
        report["status"] = "narrowed_post_hoc"
        report["advisories"].append(
            "当前等价界 "
            f"±{current:.4%} 窄于训练前预注册的 "
            f"±{declared_value:.4%}：更严格的界不会「制造」"
            "等价，但口径已不是训练前声明的那个；报告需"
            "注明两者差异"
        )
    return report



def resolve_preregistered_baseline(
    rows: List[Dict[str, object]],
    baseline_mode: Optional[str],
) -> Dict[str, object]:
    """
    核对「分析期选用的对照基线」与「训练前预注册的对照基线」。

    预注册了主指标/方向/最小效应、却没有预注册对照臂时，事后
    更换对照基线仍属于 baseline shopping：挑一个最容易战胜的
    臂当基线，任何显著性/等价性结论都失去意义。规则：

    - 各运行在 ``--hypothesis-baseline`` 里写入同一模式时，
      该模式是唯一合法的分析基线；``--compare-baseline`` 未
      显式指定或指定了别的模式都会在这里核对并提示；
    - 不同运行预注册了不同基线时不一致，无法自动裁决，保持
      调用方传入的基线并显式告警；
    - 旧运行没有该字段时保持 ``ok=None``，不虚报通过。
    """
    preregistered: Dict[str, str] = {}
    missing: List[str] = []
    for row in rows:
        if _is_deterministic_run(row):
            continue
        run = str(row.get("run"))
        declared = row.get("hypothesis_baseline")
        if isinstance(declared, str) and declared:
            preregistered[run] = declared
        else:
            missing.append(run)
    declared_modes = sorted(set(preregistered.values()))
    run_modes = {
        str(row.get("mode"))
        for row in rows
        if row.get("mode") is not None
    }
    report: Dict[str, object] = {
        "baseline_mode": baseline_mode,
        "preregistered_runs": preregistered,
        "declared_modes": declared_modes,
        "runs_without_preregistration": missing,
        "consistent": None,
        "auto_selected": False,
        "mismatch": False,
        "baseline_in_runs": None,
        "ok": None,
        "advisories": [],
    }

    if not declared_modes:
        return report

    if len(declared_modes) > 1:
        report["consistent"] = False
        report["ok"] = False
        report["advisories"].append(
            "各运行预注册的对照基线不一致（"
            + ", ".join(declared_modes)
            + "）；无法自动裁决，分析继续使用 "
            + (
                f"--compare-baseline={baseline_mode}，"
                if baseline_mode is not None
                else "当前对比集合的分组，"
            )
            + "但请先统一训练前声明并重跑，避免事后挑基线"
        )
        return report

    if not declared_modes:
        report["consistent"] = False
        report["ok"] = False
        report["advisories"].append(
            "没有运行预注册对照基线，无法自动裁决；"
            "请显式传 --compare-baseline 指定基线模式"
        )
        return report

    declared = declared_modes[0]
    report["baseline_in_runs"] = (
        declared in run_modes if run_modes else None
    )
    if baseline_mode is None:
        report["baseline_mode"] = declared
        report["auto_selected"] = True
        report["consistent"] = True
        report["ok"] = True
        report["advisories"].append(
            "未显式传 --compare-baseline，采用训练前预注册的"
            f"对照基线 {declared}（--hypothesis-baseline）"
        )
    elif baseline_mode == declared:
        report["consistent"] = True
        report["ok"] = True
    else:
        report["consistent"] = False
        report["mismatch"] = True
        report["ok"] = False
        report["advisories"].append(
            f"分析使用的对照基线 {baseline_mode} 与训练前预注册的"
            f" {declared} 不一致；事后更换对照基线属于 baseline "
            "shopping，显著性与等价性结论需在预注册基线上复核"
        )
    if report["baseline_in_runs"] is False:
        report["advisories"].append(
            f"预注册的对照基线 {declared} 不在本次对比集合中："
            "本次分析无法给出相对预注册基线的直接对比，请把该"
            "基线的运行一并加入 --compare"
        )
        if report["ok"] is True:
            report["ok"] = None
    if missing:
        report["advisories"].append(
            "以下运行没有预注册对照基线（旧版运行）: "
            + ", ".join(missing)
            + "：无法核对这些运行是否与其余运行声明了同一"
            "分析基线"
        )
        if report["ok"] is True:
            report["ok"] = None
    return report


_BLINDING_MAPPING_SCHEMA = "smelt-isr/blinding-mapping/v1"


def _blinding_mapping_digest(payload: Dict[str, object]) -> str:
    """
    盲分析映射文件的完整性摘要。

    摘要覆盖 ``unblindings`` 与 ``file_sha256`` 之外的**全部**
    字段：分配关系（run → 盲标签）在冻结后不可再改动；解盲
    记录是事后追加的留痕，不参与摘要，否则每次解盲都会作废
    上一次的完整性核对。
    """
    import hashlib as _hashlib

    digest_payload = {
        key: value
        for key, value in payload.items()
        if key not in ("unblindings", "file_sha256")
    }
    canonical = json.dumps(
        digest_payload,
        ensure_ascii=False,
        sort_keys=True,
    )
    return _hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def blind_analysis_plan(
    run_paths: Sequence[object],
    mapping_path: Path,
    *,
    analyst: Optional[str] = None,
    note: Optional[str] = None,
) -> Dict[str, object]:
    """
    生成盲分析映射（--blind-analysis 的可复用入口）。

    分析期 p-hacking 的一个主要来源是「知道哪个标签是自己提的
    方案」：看到 A/B 两组结果时，分析者会不自觉地给自己的方案
    更宽松的解读（事后换指标、放宽等价界、挑选对照基线）。
    盲分析把「生成结论」与「命名方案」拆开：

    1. 本函数先把每个运行目录映射成匿名编号（``run_001``…），
       把模式名哈希成 ``mode_<8hex>``，映射关系连同随机盐写入
       ``mapping_path``（schema ``smelt-isr/blinding-mapping/v1``）；
    2. 分析阶段用 :func:`apply_blind_labels` 把对比行匿名化后
       再跑 ``--compare``，报告里只有盲标签；
    3. 结论定稿后用 :func:`unblind_analysis` 解盲，时间戳与
       操作者随映射文件留痕，解盲后的报告必须原样引用盲分析
       阶段的统计量，不允许重新挑选口径。

    映射文件的完整性摘要（``file_sha256``）覆盖分配关系与盐；
    冻结后改动分配关系会被 :func:`load_blind_mapping` 拒绝。
    """
    import hashlib as _hashlib
    import secrets as _secrets

    paths = [str(Path(path)) for path in run_paths]
    if not paths:
        raise ValueError("盲分析至少需要一个运行目录")
    if len(set(paths)) != len(paths):
        raise ValueError("盲分析的运行目录列表存在重复项")
    seen_ids: Dict[str, str] = {}
    assignments: List[Dict[str, object]] = []
    salt = _secrets.token_hex(16)
    for index, run in enumerate(sorted(paths), start=1):
        blind_run_id = f"run_{index:03d}"
        if blind_run_id in seen_ids:
            raise ValueError(
                f"盲标签分配冲突: {blind_run_id}"
            )
        seen_ids[blind_run_id] = run
        mode = None
        config_path = Path(run) / "config.json"
        try:
            with open(config_path, encoding="utf-8") as handle:
                config = json.load(handle)
            args_config = config.get("args")
            if isinstance(args_config, dict):
                raw_mode = args_config.get("mode")
                if isinstance(raw_mode, str):
                    mode = raw_mode
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            mode = None
        mode_key = mode if mode is not None else ""
        blind_mode = (
            "mode_"
            + _hashlib.sha256(
                f"{salt}:{mode_key}".encode("utf-8")
            ).hexdigest()[:8]
        )
        assignments.append(
            {
                "run": run,
                "mode": mode,
                "blind_run_id": blind_run_id,
                "blind_mode": blind_mode,
            }
        )
    payload: Dict[str, object] = {
        "schema": _BLINDING_MAPPING_SCHEMA,
        "created_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "analyst": analyst,
        "note": note,
        "salt": salt,
        "assignments": assignments,
        "unblindings": [],
    }
    payload["file_sha256"] = _blinding_mapping_digest(payload)
    _atomic_json_write(Path(mapping_path), payload)
    print(
        f"[blinding] 盲分析映射已写入 {mapping_path}"
        f"（{len(assignments)} 个运行；file_sha256="
        f"{payload['file_sha256'][:12]}…）"
    )
    print(
        "[blinding] 分析阶段请用 apply_blind_labels(rows, "
        "mapping_path) 匿名化后再做 --compare；结论定稿前不得"
        "查看本映射，解盲用 unblind_analysis 留痕"
    )
    return payload


def _atomic_json_write(path: Path, payload: Dict[str, object]) -> None:
    """原子写出 JSON：先写临时文件再 os.replace，失败不留半截文件。"""
    _write_json_atomically(path, payload, sort_keys=True)


def load_blind_mapping(mapping_path: Path) -> Dict[str, object]:
    """
    读取并校验盲分析映射文件。

    校验内容：schema、分配关系与盐的完整性摘要（冻结后被改动
    即拒绝）、盲标签唯一性。任何校验失败抛 ``ValueError``，
    解盲流程必须基于未篡改的映射进行。
    """
    path = Path(mapping_path)
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"无法读取盲分析映射 {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"盲分析映射 {path} 顶层必须是 JSON 对象")
    if payload.get("schema") != _BLINDING_MAPPING_SCHEMA:
        raise ValueError(
            f"盲分析映射 {path} 的 schema 不是 "
            f"{_BLINDING_MAPPING_SCHEMA}: {payload.get('schema')}"
        )
    assignments = payload.get("assignments")
    if not isinstance(assignments, list) or not assignments:
        raise ValueError(f"盲分析映射 {path} 没有有效的分配关系")
    for entry in assignments:
        if not isinstance(entry, dict):
            raise ValueError(
                f"盲分析映射 {path} 的分配条目必须是对象"
            )
    expected = _blinding_mapping_digest(payload)
    recorded = payload.get("file_sha256")
    if recorded != expected:
        raise ValueError(
            f"盲分析映射 {path} 的完整性摘要不匹配（分配关系或"
            "盐在冻结后被改动）：解盲必须基于未被篡改的映射"
        )
    blind_run_ids = [
        str(entry.get("blind_run_id")) for entry in assignments
    ]
    if len(set(blind_run_ids)) != len(blind_run_ids):
        raise ValueError(
            f"盲分析映射 {path} 的盲运行编号不唯一"
        )
    return payload


def apply_blind_labels(
    rows: List[Dict[str, object]],
    mapping_path: Path,
) -> List[Dict[str, object]]:
    """
    按 :func:`blind_analysis_plan` 生成的映射匿名化对比行。

    返回**新的**行列表（不改动传入的 rows）：每行的 ``run``
    替换成盲编号、``mode`` 替换成盲模式，并写入 ``blinding``
    标记（含映射摘要），供 ``--compare`` 的 ``[blinding]``
    小节判定「本轮分析是否在盲标签上进行」。

    确定性基线（ngram）的识别依赖模式名，匿名化会掩盖它；
    这里在匿名化前把原行的确定性判定（``deterministic`` 标志
    或 ``mode == 'ngram'``）固化到盲行上，保证伪重复折叠、
    确定性冲突检测等逻辑在盲分析下行为不变。

    只匿名化 ``run`` / ``mode`` 两个字段：``hypothesis`` 等自由
    文本若包含方案名，仍会在报告里泄露身份——这类措辞应在
    预注册阶段固定为不指名方案的写法（见 ``blinding_status_report``
    的提示）。映射里没有的运行会抛 ``ValueError``，不允许
    「部分盲」的分析。
    """
    mapping = load_blind_mapping(mapping_path)
    by_run = {
        str(entry.get("run")): entry
        for entry in mapping.get("assignments") or []
        if isinstance(entry, dict)
    }
    blinded: List[Dict[str, object]] = []
    for row in rows:
        if not isinstance(row, dict):
            blinded.append(row)
            continue
        run = str(row.get("run"))
        entry = by_run.get(run)
        if entry is None:
            raise ValueError(
                f"运行 {run} 不在盲分析映射中：盲分析要求全部"
                "参与对比的运行都被匿名化，不允许部分盲"
            )
        blind_row = dict(row)
        blind_row["run"] = str(entry.get("blind_run_id"))
        blind_row["mode"] = str(entry.get("blind_mode"))
        deterministic = bool(row.get("deterministic")) or (
            str(row.get("mode")) == "ngram"
        )
        blind_row["deterministic"] = deterministic
        blind_row["blinding"] = {
            "enabled": True,
            "blind_run_id": blind_row["run"],
            "blind_mode": blind_row["mode"],
            "mapping_sha256": mapping.get("file_sha256"),
            "blinded_at": mapping.get("created_utc"),
        }
        blinded.append(blind_row)
    return blinded


def unblind_analysis(
    mapping_path: Path,
    *,
    analyst: Optional[str] = None,
    conclusion: Optional[str] = None,
) -> Dict[str, object]:
    """
    解盲并留痕：向映射文件追加一条解盲记录后写回。

    解盲记录（时间戳、操作者、结论说明）只追加、不覆盖；映射
    的完整性摘要不覆盖 ``unblindings``，因此追加解盲记录不会
    作废分配关系的校验。重复解盲是允许的（例如先内部评审再
    写作），但每次都会留下记录——报告应引用第一次解盲的时间。
    """
    mapping = load_blind_mapping(mapping_path)
    record: Dict[str, object] = {
        "unblinded_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "analyst": analyst,
        "conclusion": conclusion,
        "mapping_sha256": mapping.get("file_sha256"),
    }
    unblindings = mapping.get("unblindings")
    if not isinstance(unblindings, list):
        unblindings = []
    unblindings.append(record)
    mapping["unblindings"] = unblindings
    _atomic_json_write(Path(mapping_path), mapping)
    print(
        f"[blinding] 已解盲并记录: {mapping_path}"
        f"（第 {len(unblindings)} 次解盲，{record['unblinded_utc']}）"
    )
    return record


def blinding_status_report(
    rows: List[Dict[str, object]],
) -> Dict[str, object]:
    """
    判定本轮对比分析是否在盲标签上进行，并给出解读边界。

    ``--compare`` 本身不感知盲分析：分析者用
    :func:`apply_blind_labels` 匿名化对比行后再进入分析流程，
    各行携带 ``blinding`` 标记。该报告把「是否盲分析」写进
    ``comparison_analysis.json``：

    - 全部行都有标记 → ``applied=True``：结论中的 run/mode 都是
      盲标签，报告不得在解盲前指名具体方案；
    - 部分行有标记 → 混合状态，显式告警（部分盲等于没盲）；
    - 全部无标记 → 提示未启用盲分析及其风险，不判罚。
    """
    markers: List[Dict[str, object]] = []
    for row in rows:
        marker = row.get("blinding") if isinstance(row, dict) else None
        if isinstance(marker, dict) and marker.get("enabled"):
            markers.append(marker)
    n_rows = len(rows)
    n_blinded = len(markers)
    applied = n_blinded > 0 and n_blinded == n_rows
    digests = sorted(
        {
            str(marker.get("mapping_sha256"))
            for marker in markers
            if marker.get("mapping_sha256")
        }
    )
    report: Dict[str, object] = {
        "applied": applied,
        "n_rows": n_rows,
        "n_blinded_rows": n_blinded,
        "mapping_sha256": digests[0] if len(digests) == 1 else digests,
        "mixed": 0 < n_blinded < n_rows,
        "advisories": [],
    }
    advisory_list = report["advisories"]  # type: ignore[union-attr]
    if report["mixed"]:
        advisory_list.append(
            f"[warn] 部分运行匿名化（{n_blinded}/{n_rows}）：混合"
            "盲分析等于没有盲分析，解盲结论不可信；请把全部参与"
            "对比的运行一起匿名化后重新分析"
        )
    elif applied:
        advisory_list.append(
            f"本轮对比在盲标签上进行（{n_blinded} 个运行，映射 "
            f"{report['mapping_sha256'] if isinstance(report['mapping_sha256'], str) else '多份映射'}"
            "）：结论中的 run/mode 均为盲标签；解盲前报告不得"
            "指名具体方案，解盲时间与操作者见映射文件的 "
            "unblindings 记录"
        )
        if len(digests) > 1:
            advisory_list.append(
                "[warn] 本轮运行来自多份不同的盲分析映射：不能"
                "当作同一次盲分析解读"
            )
    else:
        advisory_list.append(
            "本轮分析未启用盲分析（全部运行使用真实标签）："
            "分析期偏好（事后换指标/放宽等价界/挑基线）无法被"
            "排除；确证性结论建议在冻结分析计划后用 "
            "blind_analysis_plan + apply_blind_labels 复核，或"
            "在预注册中声明豁免理由"
        )
        advisory_list.append(
            "盲分析只匿名化 run/mode：hypothesis 等自由文本若"
            "包含方案名（如「方案 A 更优」）仍会泄露身份；此类"
            "措辞应在预注册阶段固定为不指名方案的写法"
        )
    return report


def _metric_multiplicity_report(
    rows: List[Dict[str, object]],
    metric: str,
) -> Dict[str, object]:
    """
    跨指标多重性披露：显著性校正只在单一判定指标内部进行。

    ``--compare`` 会对全部可聚合指标给出 Mean ± Std 与对比表，
    但 Holm/BH 家族只覆盖 ``--compare-metric`` 选定的那一个
    指标内部的检验。如果研究者在多个指标上分别看结果、只报告
    显著的那个，相当于做了未校正的多重检验（garden of
    forking paths）。该报告把这一结构性事实写进结果：

    - ``preregistered_primary_metrics``：各运行训练前预注册的
      主指标（--primary-metric）；只有它支持确证结论；
    - ``runs_with_metric_mismatch``：预注册主指标与当前分析
      指标不一致的运行——在这些运行上换指标分析属于事后
      指标选择，只能作探索性证据并显式披露；
    - ``correction_scope``：记录校正家族的作用范围，供
      ``comparison_analysis.json`` 的机器可读复核。

    本报告不改变任何统计判定；它的价值是把「除了主指标之外
    的所有指标都是探索性的」从惯例变成报告里的显式字段。
    """
    declared: Dict[str, str] = {}
    for row in rows:
        run = str(row.get("run"))
        value = row.get("primary_metric")
        if isinstance(value, str) and value:
            declared[run] = value
    distinct = sorted(set(declared.values()))
    mismatch_runs = [
        run for run, value in declared.items() if value != metric
    ]
    report: Dict[str, object] = {
        "analysis_metric": metric,
        "preregistered_primary_metrics": distinct,
        "runs_with_preregistered_metric": declared,
        "runs_with_metric_mismatch": mismatch_runs,
        "n_metrics_in_comparison_catalogue": len(
            COMPARISON_METRIC_KEYS
        ),
        "correction_scope": "single_metric_family",
        "ok": None,
        "advisories": [],
    }
    report["advisories"].append(
        "显著性校正（Holm/BH）只作用于判定指标 "
        f"{metric} 内部的检验家族；报告同时聚合的全部指标中，"
        "除预注册主指标外的都只能作探索性证据，不能在看到"
        "结果后挑选其中显著者作为结论"
    )
    if not declared:
        report["advisories"].append(
            "没有任何运行预注册主指标（--primary-metric）："
            "无法排除事后指标选择，当前指标的显著性不构成"
            "确证结论"
        )
        return report
    if mismatch_runs:
        report["ok"] = False
        report["advisories"].append(
            "以下运行预注册的主指标与当前分析指标不同（事后"
            "换指标）：其显著性只能作探索性证据: "
            + ", ".join(
                f"{run}（预注册 {declared[run]}）"
                for run in mismatch_runs
            )
        )
    else:
        report["ok"] = True
    return report

def print_comparison_analysis(rows: List[Dict[str, object]], factors: Optional[List[str]]=None, baseline_mode: Optional[str]=None, metric: str='val_loss', ablation_modes: Optional[List[str]]=None, equivalence_margin: Optional[float]=_DEFAULT_EQUIVALENCE_MARGIN, allow_partial_ablation: bool=False, common_step: Optional[float]=None, bayesian: bool=False, bayesian_prior_scale: float=_JZS_DEFAULT_PRIOR_SCALE, meta_analysis: bool=False) -> Dict[str, object]:
    from exp._runner import run_isolated
    from exp import _manifest
    _root = os.path.dirname(os.path.abspath(__file__))
    _paths = [os.path.join(_root, 'exp', 'analysisflow', _name) for _name in _manifest.PA_PARTS]
    return run_isolated(_paths, globals(), _manifest.PA_OWNED, _manifest.PA_ENTRY, {'rows': rows, 'factors': factors, 'baseline_mode': baseline_mode, 'metric': metric, 'ablation_modes': ablation_modes, 'equivalence_margin': equivalence_margin, 'allow_partial_ablation': allow_partial_ablation, 'common_step': common_step, 'bayesian': bool(bayesian), 'bayesian_prior_scale': float(bayesian_prior_scale), 'meta_analysis': bool(meta_analysis)})



def write_comparison_report_file(
    path: Path,
    analysis: Dict[str, object],
) -> Path:
    """
    把对比分析写到显式指定的 JSON 文件（--compare-report）。

    与 ``write_comparison_report`` 共用同一 payload 结构；
    只读的 ``--compare`` 默认不写文件，显式给出路径才落盘。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.datetime.now().isoformat(
            timespec="seconds"
        ),
        **analysis,
    }
    # 与 config/manifest 一样先写临时文件再原子替换：序列化
    # 中途失败不能留下半截 JSON，也不能跟随已有符号链接去
    # 覆盖链接目标。
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(
                _json_safe(payload),
                handle,
                ensure_ascii=False,
                indent=2,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"[report] 对比分析已写入 {path}")
    # 人类可读摘要：与 JSON 同目录同名的 .md 文件。JSON 是完整
    # 证据结构，Markdown 是同一份证据的可读视图（只转述，不重算）。
    # 摘要写入失败不应影响 JSON 报告。
    try:
        write_comparison_report_markdown(path.with_suffix(".md"), analysis)
    except Exception as _exc:
        import logging as _logging; _logging.warning(
            "Suppressed exception in part_036_checks.py:1404 "
            "(Markdown summary write failed; JSON report is unaffected): %s", _exc)
    # 负结果注册表：把未显著且未等价的对比追加写入
    # null_results_registry.jsonl，防止「文件柜效应」（只报显著结果、
    # 隐藏零结果）。注册表写入失败不应阻断主报告落盘。
    try:
        _write_null_results_registry(path.parent, analysis)
    except Exception as _exc:
        import logging as _logging; _logging.warning(
            "Suppressed exception in part_036_checks.py:1411 "
            "(Null results registry write failed; main report is unaffected): %s", _exc)
    return path


def _null_result_reason(
    contrast: Dict[str, object], alpha: float = 0.05
) -> str:
    """
    判定负结果（未显著且未等价）的原因：

    - underpowered：观测效应的功效低于 80%（种子不足，应加种子）；
    - not_equivalent：TOST 未通过（点估计在等价界内但精度不足）；
    - not_significant：未发现显著差异（既非显著也非等价）。
    """
    significant = bool(contrast.get("significant"))
    equivalent = bool(contrast.get("equivalent"))
    if significant or equivalent:
        return ""
    power_at_effect = contrast.get("power_at_effect")
    if isinstance(power_at_effect, (int, float)) and power_at_effect < 0.8:
        return "underpowered"
    tost_p_value = contrast.get("tost_p_value")
    if isinstance(tost_p_value, (int, float)) and tost_p_value > alpha:
        return "not_equivalent"
    return "not_significant"


def _comparison_null_result_rows(
    analysis: Dict[str, object],
) -> List[Dict[str, object]]:
    """列出未显著且未等价的对比（零结果登记表的摘要视图）。

    与 ``_write_null_results_registry`` 使用同一判定口径：显著或
    等价的对比不算零结果。
    """
    rows: List[Dict[str, object]] = []
    for key in ("contrasts", "reference_contrasts"):
        entries = analysis.get(key)
        if not isinstance(entries, list):
            continue
        for contrast in entries:
            if not isinstance(contrast, dict):
                continue
            if contrast.get("significant") or contrast.get("equivalent"):
                continue
            rows.append(
                {
                    "label": "{}→{}".format(
                        contrast.get("baseline"),
                        contrast.get("variant"),
                    ),
                    "delta": contrast.get("delta"),
                    "p_value_holm": contrast.get("p_value_holm"),
                    "power_at_effect": contrast.get("power_at_effect"),
                    "reason": _null_result_reason(contrast),
                }
            )
    return rows


def _write_null_results_registry(
    out_dir: Path, analysis: Dict[str, object]
) -> None:
    """
    将对比分析中的负结果（未显著且未等价）追加写入
    out_dir/null_results_registry.jsonl，防止「文件柜效应」。

    每行一个 JSON 对象，含对比指标、族、基线/变体臂、效应量、
    显著性/等价性判定、功效/MDE/所需种子、原因等，供元分析与
    零结果显性归档复用。空结果集时不写入。
    """
    import datetime
    import json
    import uuid

    # 与 _comparison_null_result_rows（摘要视图）同一来源：对比
    # 分析的单因子对比与基线直接对比都进登记表；判定口径一致
    # （显著或等价的不算零结果）。
    sources: List[Dict[str, object]] = []
    for key in ("contrasts", "reference_contrasts"):
        entries = analysis.get(key)
        if isinstance(entries, list):
            sources.extend(
                entry for entry in entries if isinstance(entry, dict)
            )
    registry_path = out_dir / "null_results_registry.jsonl"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in sources:
        significant = bool(c.get("significant"))
        equivalent = bool(c.get("equivalent"))
        if significant or equivalent:
            continue
        rows.append(
            {
                "registry_id": str(uuid.uuid4()),
                "generated_at": datetime.datetime.now().isoformat(
                    timespec="seconds"
                ),
                "metric": c.get("metric"),
                "family": c.get("family"),
                "baseline": c.get("baseline"),
                "variant": c.get("variant"),
                "effect": c.get("effect") if c.get("effect") is not None else c.get("delta"),
                "significant": significant,
                "equivalent": equivalent,
                "tost_p_value": c.get("tost_p_value"),
                # 生产方（part_028 多重性校正）写入的键是
                # p_value_holm；旧代码读 holm_p（不存在）导致该
                # 字段在登记表里恒为 null，Holm 校正 p 值从未
                # 真正归档。
                "p_value_holm": c.get("p_value_holm"),
                "power_at_effect": c.get("power_at_effect"),
                "mde_80": c.get("mde_80"),
                "seeds_to_detect": c.get("seeds_to_detect"),
                "reason": _null_result_reason(c),
                "n_pairs": c.get("n_pairs"),
                "failure_rate": c.get("failure_rate"),
            }
        )
    if not rows:
        return
    with open(registry_path, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")



def write_comparison_report(
    out_dir: Path,
    analysis: Dict[str, object],
) -> Path:
    """
    把对比分析写入 out_dir/comparison_analysis.json，并自动生成
    结构化结论卡片（JSON + Markdown + index）至 out_dir/conclusions/。
    结论卡片生成失败不影响主 JSON 报告。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_comparison_report_file(
        out_dir / "comparison_analysis.json",
        analysis,
    )
    try:
        write_conclusion_cards(out_dir / "conclusions", analysis)
    except Exception as _exc:  # 结论卡片是派生产物，不得阻塞主报告
        print(
            f"[report][warn] 结论卡片生成失败（不影响 comparison_analysis.json）: {_exc}"
        )
    return json_path



def write_comparison_report_markdown(
    path: Path,
    analysis: Dict[str, object],
) -> Path:
    """把对比分析写成人类可读的 Markdown 摘要（--compare-report-md）。

    JSON 报告是完整但嵌套的证据结构，适合机器复核；Markdown
    摘要给出同一份证据的可读视图：判定指标、每个对比的效应/
    显著性/等价性/功效/脆弱性/裁决/效率权衡，以及数据、代码、
    环境指纹与所有警告标记。

    摘要只做**转述**，不重算统计量：数字全部来自 analysis 载荷，
    因此与 JSON 报告逐位一致。写文件失败不影响 JSON 报告。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    metric = str(analysis.get("metric", "val_loss"))
    extensions = _as_dict(analysis.get("result_extensions"))
    verdicts = _as_dict(extensions.get("result_verdicts"))
    fingerprints = _as_dict(extensions.get("fingerprints"))
    lines: List[str] = []
    lines.append(f"# SMELT-ISR 对比分析摘要（{metric}）")
    lines.append("")
    lines.append(
        f"- 判定指标：`{metric}`（"
        + ("越高越好" if metric_higher_is_better(metric) else "越低越好")
        + "）"
    )
    lines.append(f"- 分析运行数：{analysis.get('n_runs')}")
    blinding = _as_dict(analysis.get("blinding_status"))
    if blinding:
        lines.append(
            "- 盲分析："
            + (
                "已启用（结论标签为盲标签，解盲记录见映射文件）"
                if blinding.get("applied")
                else "混合（部分运行匿名化）"
                if blinding.get("mixed")
                else "未启用"
            )
        )
    lines.append(
        "- 生成时间："
        + datetime.datetime.now().isoformat(timespec="seconds")
    )
    lines.append("")

    if fingerprints:
        lines.append("## 追溯指纹")
        lines.append("")
        lines.append("| 键 | 取值 |")
        lines.append("| --- | --- |")
        for key in sorted(fingerprints):
            if key in ("note", "consistent"):
                continue
            value = fingerprints.get(key)
            if isinstance(value, (list, tuple)):
                shown = "<br>".join(str(item) for item in value)
            else:
                shown = str(value)
            lines.append(f"| {key} | {shown} |")
        if fingerprints.get("consistent") is False:
            lines.append("")
            lines.append(
                "> [warn] 同一指纹键出现多个取值：该轮对比涉及多份"
                "数据/代码/环境，结论不能整体归因。"
            )
        lines.append("")

    verdict_counts = _as_dict(verdicts.get("verdict_counts"))
    if verdict_counts:
        lines.append("## 裁决分布")
        lines.append("")
        for key in sorted(verdict_counts):
            lines.append(f"- `{key}`：{verdict_counts[key]}")
        lines.append("")

    lines.append("## 对比明细")
    lines.append("")
    header = (
        "| 对比 | Δ | Holm p | 显著 | 等价 | 功效 | 脆弱性 | "
        "裁决 | 建议 |"
    )
    lines.append(header)
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    families = (
        ("单因子", "contrasts"),
        ("基线直接", "reference_contrasts"),
    )
    for label, key in families:
        entries = analysis.get(key)
        if not isinstance(entries, list):
            continue
        for contrast in entries:
            if not isinstance(contrast, dict):
                continue
            if contrast.get("confounded"):
                lines.append(
                    f"| {label} {contrast.get('baseline')}→"
                    f"{contrast.get('variant')} | - | - | 混杂 | - | - "
                    "| - | confounded | fix_protocol |"
                )
                continue
            verdict = _as_dict(contrast.get("result_verdict"))
            fragility = _as_dict(contrast.get("fragility"))
            lines.append(
                "| {label} {baseline}→{variant} | {delta} | {p} | "
                "{sig} | {eq} | {power} | {frag} | {verdict} | "
                "{action} |".format(
                    label=label,
                    baseline=contrast.get("baseline"),
                    variant=contrast.get("variant"),
                    delta=_format_finite(
                        contrast.get("delta"), '+.4f'
                    ),
                    p=_format_finite(
                        contrast.get("p_value_holm"), '.3g'
                    ),
                    sig="是" if contrast.get("significant") else "否",
                    eq="是" if contrast.get("equivalent") else "否",
                    power=_format_finite(
                        contrast.get("power_at_effect"), '.0%'
                    ),
                    frag=str(fragility.get("verdict") or "-"),
                    verdict=str(verdict.get("verdict") or "-"),
                    action=str(verdict.get("action") or "none"),
                )
            )
    lines.append("")

    extensions_result = _as_dict(extensions.get("result_verdicts"))
    entries = extensions_result.get("entries")
    if isinstance(entries, list) and entries:
        lines.append("## 裁决理由与标记")
        lines.append("")
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            markers = []
            if entry.get("cross_metric_divergent"):
                markers.append("[metric-divergence]")
            if entry.get("cost_inefficient"):
                markers.append("[cost-inefficient]")
            elif entry.get("cost_unproven"):
                markers.append("[cost-unproven]")
            marker_text = (" " + " ".join(markers)) if markers else ""
            lines.append(
                f"### {entry.get('label')} → "
                f"`{entry.get('verdict')}`{marker_text}"
            )
            for reason in entry.get("reasons") or []:
                lines.append(f"- {reason}")
            lines.append("")

    cost_entries = extensions.get("cost_efficiency")
    if isinstance(cost_entries, list) and cost_entries:
        lines.append("## 精度/效率权衡")
        lines.append("")
        lines.append(
            "| 对比 | 成本口径 | 成本倍率 | 相对增益 | 增益/额外成本 | 判定 |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for entry in cost_entries:
            if not isinstance(entry, dict) or not entry.get("available"):
                continue
            flag = "ok"
            if entry.get("cost_inefficient"):
                flag = "[cost-inefficient]"
            elif entry.get("cost_unproven"):
                flag = "[cost-unproven]"
            lines.append(
                "| {label} | {basis} | {ratio} | {gain} | {gpc} | "
                "{flag} |".format(
                    label=entry.get("label"),
                    basis=entry.get("basis"),
                    ratio=_format_finite(entry.get("cost_ratio"), '.2f'),
                    gain=_format_finite(
                        entry.get("relative_gain"), '+.2%'
                    ),
                    gpc=_format_finite(
                        entry.get("gain_per_cost"), '+.3f'
                    ),
                    flag=flag,
                )
            )
        lines.append("")

    extrapolation = _as_dict(extensions.get("extrapolation_risk"))
    if extrapolation.get("extrapolation_risk"):
        lines.append("## 外推风险")
        lines.append("")
        lines.append(
            f"- [extrapolation-risk] "
            f"{extrapolation.get('n_affected')} 个运行/split 的未见标签"
            f" token 占比超过阈值 "
            f"{_format_finite(extrapolation.get('threshold'), '.2%')}"
        )
        lines.append(
            "- 未见标签的 NLL 含不可约外推误差：覆盖率不同的两臂不能"
            "直接比较指标。"
        )
        lines.append("")

    pareto = _as_dict(extensions.get("pareto_frontier"))
    if pareto.get("available"):
        lines.append("## 帕累托前沿（判定指标 × 成本）")
        lines.append("")
        lines.append(
            f"- 成本口径：`{pareto.get('cost_basis')}`；"
            f"超体积 HV={_format_finite(pareto.get('hypervolume'), '.4g')}"
            "（仅同指标同成本口径内可比）。"
        )
        lines.append("")
        lines.append("| 单元 | 判定指标 | 成本 | 前沿 | 被支配于 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for point in pareto.get("points") or []:
            if not isinstance(point, dict):
                continue
            lines.append(
                "| {cell} | {perf} | {cost} | {front} | {dom} |".format(
                    cell=point.get("cell"),
                    perf=_format_finite(point.get("performance")),
                    cost=_format_finite(point.get("cost"), '.3e'),
                    front="是" if point.get("on_frontier") else "否",
                    dom=point.get("dominated_by") or "-",
                )
            )
        lines.append("")
        lines.append(
            "> [pareto-dominated] 被支配方案要么给出明确权衡理由，"
            "要么不应作为推荐方案。"
        )
        lines.append("")

    hierarchy = _as_dict(extensions.get("hierarchical_multiplicity"))
    hierarchy_layers = _as_dict(hierarchy.get("layers"))
    if any(
        _as_dict(hierarchy_layers.get(name)).get("family_size")
        for name in ("primary", "secondary", "exploratory")
    ):
        lines.append("## 层级化多重比较")
        lines.append("")
        lines.append(
            "| 层级 | α | 方法 | 家族规模 | 校正后显著 |"
        )
        lines.append("| --- | --- | --- | --- | --- |")
        for name in ("primary", "secondary", "exploratory"):
            layer = _as_dict(hierarchy_layers.get(name))
            lines.append(
                "| {name} | {alpha} | {method} | {size} | {sig} |".format(
                    name=name,
                    alpha=_format_finite(layer.get("alpha"), 'g'),
                    method=layer.get("method"),
                    size=layer.get("family_size"),
                    sig=f"{layer.get('n_significant')}/{layer.get('family_size')}",
                )
            )
        lines.append("")
        lines.append(
            "> 层级由训练前声明（预注册/假设登记）决定，不由 p 值"
            "决定；探索层结论只作假设生成。"
        )
        lines.append("")

    coverage = _as_dict(analysis.get("analysis_plan_coverage"))
    if coverage:
        lines.append("## 分析计划覆盖")
        lines.append("")
        lines.append(
            "- 结论强度：`{strength}`（已生效 {applied} 项，"
            "缺口 {gaps} 项）".format(
                strength=coverage.get("conclusion_strength"),
                applied=coverage.get("n_applied"),
                gaps=coverage.get("n_gaps"),
            )
        )
        lines.append("")
        lines.append("| 保障项 | 状态 | 严重度 | 结论 |")
        lines.append("| --- | --- | --- | --- |")
        for dimension in coverage.get("dimensions") or []:
            if not isinstance(dimension, dict):
                continue
            lines.append(
                "| {title} | {status} | {severity} | {message} |".format(
                    title=dimension.get("title"),
                    status=dimension.get("status"),
                    severity=dimension.get("severity"),
                    message=dimension.get("message"),
                )
            )
        lines.append("")
        action_items = coverage.get("action_items") or []
        if action_items:
            lines.append("### 待办")
            lines.append("")
            for item in action_items:
                if not isinstance(item, dict):
                    continue
                lines.append(
                    f"- [{item.get('severity')}] {item.get('title')}："
                    f"{item.get('action')}"
                )
            lines.append("")
        lines.append(f"> {coverage.get('note')}")
        lines.append("")

    sequential = _as_dict(analysis.get("sequential_analysis"))
    if sequential:
        lines.append("## 序贯检验（α 花费校正）")
        lines.append("")
        lines.append(
            "- 查看次数 K={looks}；边界形状 `{shape}`；α={alpha}；"
            "末期临界 z={z}（临界 p={p}）".format(
                looks=sequential.get("n_looks"),
                shape=sequential.get("boundary"),
                alpha=sequential.get("alpha"),
                z=_format_finite(
                    sequential.get("critical_z_final"), '.4f'
                ),
                p=_format_finite(
                    sequential.get("critical_p_final"), '.4g'
                ),
            )
        )
        changed = sequential.get("n_significance_changed") or 0
        if changed:
            lines.append(
                f"- [warn] {changed} 个对比在未校正时显著、union bound "
                "校正后不再显著：可能存在选择性停止。"
            )
        lines.append("")
        lines.append("| 对比 | p | Bonferroni p | 末期边界显著 | 裁决 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for entry in sequential.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            lines.append(
                "| {label} | {p} | {pb} | {sig} | {verdict} |".format(
                    label=entry.get("label"),
                    p=_format_finite(entry.get("p_value"), '.4g'),
                    pb=_format_finite(
                        entry.get("p_value_bonferroni"), '.4g'
                    ),
                    sig="是" if entry.get("significant_boundary") else "否",
                    verdict=entry.get("verdict"),
                )
            )
        lines.append("")
        lines.append(f"> {sequential.get('note')}")
        lines.append("")

    negative = _as_dict(analysis.get("negative_controls"))
    if negative:
        lines.append("## 负对照")
        lines.append("")
        if negative.get("available"):
            lines.append(
                "- 标签置换零分布下最大单元间差异的 p 值={p}".format(
                    p=_format_finite(
                        negative.get("global_p_value"), '.4g'
                    )
                )
            )
        else:
            lines.append(
                f"- 不可用：{negative.get('reason') or '置换零分布不可用'}"
            )
        lines.append(
            "- 参数检验与置换检验逐对比核对：{checked} 个对比，"
            "{bad} 个显著性判定不一致".format(
                checked=negative.get("n_contrasts_checked"),
                bad=negative.get("n_significance_disagreements"),
            )
        )
        for entry in negative.get("disagreements") or []:
            if not isinstance(entry, dict):
                continue
            lines.append(
                "- [discrepant] {label}：参数检验 p={p1}，置换检验 "
                "p={p2}".format(
                    label=entry.get("label"),
                    p1=_format_finite(
                        entry.get("p_value_parametric"), '.4g'
                    ),
                    p2=_format_finite(
                        entry.get("p_value_randomization"), '.4g'
                    ),
                )
            )
        for advisory in negative.get("advisories") or []:
            lines.append(f"- [warn] {advisory}")
        lines.append("")

    multiverse = _as_dict(analysis.get("multiverse_analysis"))
    if multiverse:
        lines.append("## 多重宇宙分析（specification curve）")
        lines.append("")
        if not multiverse.get("available"):
            lines.append(f"- 不可用：{multiverse.get('reason') or '未知原因'}")
        else:
            counts = _as_dict(multiverse.get("verdict_counts"))
            count_text = ", ".join(
                f"`{key}`={value}" for key, value in sorted(counts.items())
            )
            lines.append(
                "- 规范集合：判定指标轴（复用跨指标剖面）× 估计量轴"
                "（均值 / 截尾均值 / 中位数，截尾比例 "
                f"{multiverse.get('trim')}，bootstrap {multiverse.get('n_bootstrap')} 次）；"
                f"裁决分布：{count_text}"
            )
            lines.append("")
            lines.append("| 对比 | 规范数 | 指向改善 | 规范中位数 | 主口径 | 裁决 |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for entry in multiverse.get("entries") or []:
                if not isinstance(entry, dict):
                    continue
                share_text = _format_finite(
                    entry.get("share_improving"), '.0%'
                )
                lines.append(
                    "| {label} | {n} | {share} | {median} | {primary} | {verdict} |".format(
                        label=entry.get("label"),
                        n=entry.get("n_specs") or 0,
                        share=share_text,
                        median=_format_finite(
                            entry.get("spec_median_improvement"), '+.4g'
                        ),
                        primary=_format_finite(
                            entry.get("primary_improvement"), '+.4g'
                        ),
                        verdict=entry.get("verdict"),
                    )
                )
        for advisory in multiverse.get("advisories") or []:
            lines.append(f"- [warn] {advisory}")
        lines.append("")
        lines.append(f"> {multiverse.get('note')}")
        lines.append("")

    seed_stability = _as_dict(analysis.get("seed_stability"))
    if seed_stability:
        lines.append("## 种子抽样稳定性（平衡对半切分）")
        lines.append("")
        if not seed_stability.get("available"):
            lines.append(
                f"- 不可用：{seed_stability.get('reason') or '未知原因'}"
            )
        else:
            counts = _as_dict(seed_stability.get("verdict_counts"))
            count_text = ", ".join(
                f"`{key}`={value}" for key, value in sorted(counts.items())
            )
            lines.append(
                "- 全部平衡对半切分（穷举、去重互补对）下两个半研究的"
                f"方向/显著性一致性；裁决分布：{count_text}"
            )
            lines.append("")
            lines.append(
                "| 对比 | n | 切分数 | 半研究方向相反 | 半研究显著率 | 恰一侧显著 | 下一种子预测区间 95% | 方向翻转概率 | 裁决 |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for entry in seed_stability.get("entries") or []:
                if not isinstance(entry, dict):
                    continue
                split_half = _as_dict(entry.get("split_half"))
                prediction = _as_dict(entry.get("prediction"))
                interval = prediction.get(
                    "prediction_interval_95_next_seed"
                )
                interval_low = (
                    interval[0] if isinstance(interval, list) and len(interval) > 1 else None
                )
                interval_high = (
                    interval[1] if isinstance(interval, list) and len(interval) > 1 else None
                )
                lines.append(
                    "| {label} | {n} | {splits} | {disagree} | {sig} | {one} | [{pi_low}, {pi_high}] | {flip} | {verdict} |".format(
                        label=entry.get("label"),
                        n=entry.get("n_paired"),
                        splits=(
                            int(split_half["n_partitions"])
                            if isinstance(
                                split_half.get("n_partitions"),
                                (int, float),
                            )
                            else "-"
                        ),
                        disagree=_format_finite(
                            split_half.get("share_half_sign_disagrees_full"),
                            '.1%',
                        ),
                        sig=_format_finite(
                            split_half.get("share_halves_significant"),
                            '.1%',
                        ),
                        one=_format_finite(
                            split_half.get(
                                "share_splits_exactly_one_half_significant"
                            ),
                            '.1%',
                        ),
                        pi_low=_format_finite(interval_low, '+.4g'),
                        pi_high=_format_finite(interval_high, '+.4g'),
                        flip=_format_finite(
                            prediction.get("p_next_seed_opposite_sign"),
                            '.1%',
                        ),
                        verdict=entry.get("verdict"),
                    )
                )
            for advisory in seed_stability.get("advisories") or []:
                lines.append(f"- [warn] {advisory}")
        lines.append("")
        lines.append(f"> {seed_stability.get('note')}")
        lines.append("")

    bootstrap_adequacy = _as_dict(analysis.get("bootstrap_diagnostics"))
    if bootstrap_adequacy:
        lines.append("## 重分充分性（bootstrap 蒙特卡洛误差）")
        lines.append("")
        if not bootstrap_adequacy.get("available"):
            lines.append(
                f"- 不可用：{bootstrap_adequacy.get('reason') or '未知原因'}"
            )
        else:
            counts = _as_dict(bootstrap_adequacy.get("verdict_counts"))
            count_text = ", ".join(
                f"`{key}`={value}" for key, value in sorted(counts.items())
            )
            lines.append(
                "- 每个对比做 {reps} 次独立重分（各 B={b}），统计区间边界的"
                "蒙特卡洛标准误；目标：相对区间宽度 ≤ {target}；裁决分布：{counts}".format(
                    reps=bootstrap_adequacy.get("replications"),
                    b=bootstrap_adequacy.get("n_bootstrap"),
                    target=_format_finite(
                        bootstrap_adequacy.get("target_rel_mc_se"), '.0%'
                    ),
                    counts=count_text,
                )
            )
            lines.append("")
            lines.append("| 对比 | 区间（跨复制均值） | MC SE（低/高） | 相对 MC 误差 | 建议 B | 裁决 |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for entry in bootstrap_adequacy.get("entries") or []:
                if not isinstance(entry, dict):
                    continue
                lines.append(
                    "| {label} | [{low}, {high}] | {se_low} / {se_high} | {rel} | {rec_b} | {verdict} |".format(
                        label=entry.get("label"),
                        low=_format_finite(
                            entry.get("bounds_low_mean"), '+.4g'
                        ),
                        high=_format_finite(
                            entry.get("bounds_high_mean"), '+.4g'
                        ),
                        se_low=_format_finite(entry.get("mc_se_low"), '.2g'),
                        se_high=_format_finite(entry.get("mc_se_high"), '.2g'),
                        rel=_format_finite(entry.get("rel_mc_se"), '.1%'),
                        rec_b=entry.get("recommended_b") or "-",
                        verdict=entry.get("verdict"),
                    )
                )
            for item in bootstrap_adequacy.get("excluded") or []:
                if isinstance(item, dict):
                    lines.append(
                        f"- [excluded] {item.get('label')}（{item.get('reason')}）"
                    )
            for advisory in bootstrap_adequacy.get("advisories") or []:
                lines.append(f"- [warn] {advisory}")
        lines.append("")
        lines.append(f"> {bootstrap_adequacy.get('note')}")
        lines.append("")

    calibration = _as_dict(analysis.get("effect_size_calibration"))
    if calibration:
        lines.append("## 效应量领域校准")
        lines.append("")
        if not calibration.get("available"):
            lines.append(
                f"- 不可用：{calibration.get('reason') or '未知原因'}"
            )
        else:
            domain = _as_dict(calibration.get("domain"))
            quantiles = _as_dict(domain.get("abs_g_quantiles"))
            lines.append(
                "- 领域分布（{source}，n={n}）：P25={p25}，P50={p50}，"
                "P75={p75}，P90={p90}（|g|）".format(
                    source=domain.get("source"),
                    n=domain.get("n_effects"),
                    p25=_format_finite(quantiles.get("p25"), '.4g'),
                    p50=_format_finite(quantiles.get("p50"), '.4g'),
                    p75=_format_finite(quantiles.get("p75"), '.4g'),
                    p90=_format_finite(quantiles.get("p90"), '.4g'),
                )
            )
            lines.append("")
            lines.append("| 对比 | g | 领域内分位 | 领域裁决 | Cohen 标签 |")
            lines.append("| --- | --- | --- | --- | --- |")
            for entry in calibration.get("contrasts") or []:
                if not isinstance(entry, dict):
                    continue
                lines.append(
                    "| {label} | {g} | {pct} | {verdict} | {cohen} |".format(
                        label=entry.get("label"),
                        g=_format_finite(entry.get("hedges_g"), '+.4g'),
                        pct=_format_finite(
                            entry.get("percentile_in_domain"), '.0%'
                        ),
                        verdict=entry.get("domain_verdict"),
                        cohen=entry.get("cohen_label"),
                    )
                )
            for item in calibration.get("unreadable_sources") or []:
                if isinstance(item, dict):
                    lines.append(
                        f"- [unreadable] {item.get('source')}："
                        f"{item.get('reason')}"
                    )
        lines.append("")
        lines.append(f"> {calibration.get('note')}")
        lines.append("")

    phenotype = _as_dict(analysis.get("curve_phenotype"))
    if phenotype:
        lines.append("## 收敛表型聚类（DTW）")
        lines.append("")
        if not phenotype.get("available"):
            lines.append(f"- 不可用：{phenotype.get('reason') or '未知原因'}")
        else:
            clusters = [
                item
                for item in phenotype.get("clusters") or []
                if isinstance(item, dict)
            ]
            lines.append(
                f"- 已聚类 {phenotype.get('n_clustered')} 条曲线 → "
                f"{len(clusters)} 个表型（网格 {phenotype.get('grid_points')}，"
                f"切割 {phenotype.get('cut_fraction')}，DTW 带 "
                f"{phenotype.get('dtw_band')}）"
            )
            lines.append("")
            lines.append("| 表型 | 形状 | n | 成员 | 构成 |")
            lines.append("| --- | --- | --- | --- | --- |")
            for cluster in clusters:
                shape = _as_dict(cluster.get("shape"))
                members = ", ".join(
                    str(member.get("run"))
                    for member in cluster.get("members") or []
                    if isinstance(member, dict)
                )
                counts = _as_dict(cluster.get("mode_counts"))
                composition = ", ".join(
                    f"{key}={value}"
                    for key, value in sorted(counts.items())
                )
                lines.append(
                    "| {label} | {shape} | {n} | {members} | {composition} |".format(
                        label=cluster.get("label"),
                        shape=shape.get("label"),
                        n=cluster.get("n_runs"),
                        members=members,
                        composition=composition,
                    )
                )
            for advisory in phenotype.get("advisories") or []:
                lines.append(f"- [warn] {advisory}")
            for item in phenotype.get("excluded") or []:
                if isinstance(item, dict):
                    lines.append(
                        f"- [excluded] {item.get('run')}：{item.get('reason')}"
                    )
        lines.append("")
        lines.append(f"> {phenotype.get('note')}")
        lines.append("")

    type_sm = _as_dict(analysis.get("type_sm_error"))
    if type_sm:
        lines.append("## Type S/M 错误分析（显著结论的符号/量级可信度）")
        lines.append("")
        if not type_sm.get("available"):
            lines.append(
                f"- 不可用：{type_sm.get('reason') or '未知原因'}"
            )
        else:
            lines.append(
                "- 设计状态：α={alpha}；可评估 {evaluable}/{total} 个对比，"
                "其中显著 {significant} 个".format(
                    alpha=type_sm.get("alpha"),
                    evaluable=type_sm.get("n_evaluable"),
                    total=type_sm.get("n_contrasts"),
                    significant=type_sm.get("n_significant"),
                )
            )
            max_exaggeration = type_sm.get("max_exaggeration_factor")
            max_type_s = type_sm.get("max_type_s_error")
            if max_exaggeration is not None:
                lines.append(
                    "- 全局最大：预期夸大 {exag}×，Type S {type_s}".format(
                        exag=_format_finite(max_exaggeration, '.2f'),
                        type_s=_format_finite(max_type_s, '.1%'),
                    )
                )
            lines.append("")
            lines.append("| 对比 | 设计效应 | 来源 | power | Type S | 预期夸大 | 裁决 |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            source_text = {
                "preregistered_min_effect": "预注册最小效应",
                "cli_relative_effect": "--type-sm-effect",
                "observed_delta_plugin": "观测 delta（下界）",
            }
            for entry in type_sm.get("entries") or []:
                if not isinstance(entry, dict):
                    continue
                nominal = _as_dict(entry.get("nominal"))
                lines.append(
                    "| {label} | {effect} | {source} | {power} | {type_s} | {exag} | {verdict} |".format(
                        label=entry.get("label"),
                        effect=_format_finite(
                            entry.get("design_effect"), '+.4g'
                        ),
                        source=source_text.get(
                            str(entry.get("design_effect_source")),
                            str(entry.get("design_effect_source")),
                        ),
                        power=_format_finite(
                            nominal.get("power"), '.0%'
                        ),
                        type_s=_format_finite(
                            nominal.get("type_s_error"), '.1%'
                        ),
                        exag=_format_finite(
                            nominal.get("exaggeration_factor"), '.2f'
                        ),
                        verdict=entry.get("verdict"),
                    )
                )
            for skipped in type_sm.get("skipped") or []:
                if isinstance(skipped, dict):
                    lines.append(
                        f"- [skipped] {skipped.get('label')}："
                        f"{skipped.get('reason')}"
                    )
            for advisory in type_sm.get("advisories") or []:
                lines.append(f"- [warn] {advisory}")
        lines.append("")
        lines.append(f"> {type_sm.get('note')}")
        lines.append("")

    null_rows = _comparison_null_result_rows(analysis)
    if null_rows:
        lines.append("## 零结果显性登记")
        lines.append("")
        lines.append(
            "未显著且未等价的对比同样登记，防止只报显著结果的文件柜效应。"
        )
        lines.append("")
        lines.append("| 对比 | Δ | Holm p | 功效 | 原因 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in null_rows:
            lines.append(
                "| {label} | {delta} | {p} | {power} | {reason} |".format(
                    label=row.get("label"),
                    delta=_format_finite(row.get("delta"), '+.4f'),
                    p=_format_finite(row.get("p_value_holm"), '.3g'),
                    power=_format_finite(
                        row.get("power_at_effect"), '.0%'
                    ),
                    reason=row.get("reason"),
                )
            )
        lines.append("")

    lines.append("## 解读边界")
    lines.append("")
    lines.append(
        "- 显著性以家族内 Holm 校正后的 p 值为准；不显著 ≠ 等价。"
    )
    lines.append(
        "- 脆弱性、缺失界与功效是描述性敏感性分析，不替代主检验；"
        "「显著」若依赖少数种子，应增加独立种子或调查异常运行。"
    )
    lines.append(
        "- 跨指标综合效应量按同源指标族汇总，正号表示变体整体更优；"
        "它用于防止只挑单个指标下结论。"
    )
    lines.append(
        "- 本摘要由 JSON 报告转述，不重算统计量；数字与 "
        "`comparison_analysis.json` 逐位一致。"
    )
    lines.append("")

    text = "\n".join(lines)
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"[report-md] 对比分析摘要已写入 {path}")
    return path



# CSV 导出的对比表列名（顺序固定）。列名只增不改：后续版本
# 可以在末尾新增列，但不能重命名或删除既有列，否则下游分析
# 脚本会静默失配。
_COMPARISON_CSV_CONTRAST_COLUMNS = (
    "family",
    "cells",
    "factor",
    "baseline",
    "variant",
    "baseline_value",
    "variant_value",
    "confounded",
    "differing_factors",
    "mean_baseline",
    "mean_variant",
    "std_baseline",
    "std_variant",
    "delta",
    "ci95_low",
    "ci95_high",
    "ci_family_adjusted_low",
    "ci_family_adjusted_high",
    "se",
    "t",
    "df",
    "test",
    "n_pairs",
    "n_baseline",
    "n_variant",
    "p_value",
    "p_value_holm",
    "p_value_bh",
    "p_value_correction_basis",
    "p_value_source",
    "significant",
    "significant_raw",
    "randomization_p_value",
    "wilcoxon_p_value",
    "wilcoxon_method",
    "wilcoxon_rank_biserial",
    "delta_over_noise",
    "hedges_g",
    "cohens_dz",
    "cohens_dz_ci95_low",
    "cohens_dz_ci95_high",
    "hedges_gz",
    "hedges_gz_ci95_low",
    "hedges_gz_ci95_high",
    "cliffs_delta",
    "cliffs_delta_ci95_low",
    "cliffs_delta_ci95_high",
    "paired_diagnostics_status",
    "paired_diagnostics_skewness",
    "paired_diagnostics_kurtosis",
    "variance_diagnostics_status",
    "variance_ratio",
    "fragility_verdict",
    "attrition_bounds_verdict",
    "equivalent",
    "tost_p_value",
    "equivalence_margin_abs",
    "verdict",
    "cost_verdict",
    # 结果分析扩展列（只增不改）：跨指标一致性、机器可读裁决
    # 与精度/效率联合判定。
    "result_verdict",
    "result_verdict_action",
    "cross_metric_consistent",
    "cross_metric_divergent",
    "cross_metric_composite_cliffs_delta",
    "cross_metric_composite_cliffs_delta_iqr",
    "cross_metric_divergent_families",
    "cost_inefficient",
    "cost_unproven",
    "gain_per_cost",
    "gain_per_cost_ci95_low",
    "gain_per_cost_ci95_high",
    "cost_ratio",
    # 序贯检验列（只增不改）：重复查看结果后的 α 花费校正。
    "p_value_sequential",
    "p_value_sequential_bonferroni",
    "significant_sequential_boundary",
    "sequential_verdict",
    # 多重宇宙分析列（只增不改）：规范曲线稳健性汇总。
    "multiverse_n_specs",
    "multiverse_share_improving",
    "multiverse_spec_median_improvement",
    "multiverse_primary_outlier",
    "multiverse_verdict",
    # 效应量领域校准列（只增不改）：通用阈值在领域分布中的位置。
    "effect_g_percentile_in_domain",
    "effect_domain_verdict",
    "effect_cohen_label",
    # Type S/M 错误分析列（只增不改）：显著结论的符号/量级可信度。
    "type_sm_design_effect",
    "type_sm_design_effect_source",
    "type_s_error",
    "type_m_exaggeration",
    "type_s_error_bonferroni",
    "type_m_exaggeration_bonferroni",
    "type_sm_verdict",
    # 种子抽样稳定性列（只增不改）：平衡对半切分下的方向/显著性
    # 一致性与下一个种子的预测区间。
    "seed_stability_verdict",
    "seed_stability_share_sign_disagree",
    "seed_stability_share_one_significant",
    "seed_stability_p_next_flip",
    "seed_stability_pi95_low",
    "seed_stability_pi95_high",
    # 重分充分性列（只增不改）：bootstrap 区间边界的蒙特卡洛误差。
    "bootstrap_adequacy_verdict",
    "bootstrap_adequacy_rel_mc_se",
    "bootstrap_adequacy_recommended_b",
)

_COMPARISON_CSV_AGGREGATE_COLUMNS = (
    "cell",
    "n_runs",
    "effective_seed_count",
    "deterministic",
    "duplicate_seeds",
    "metric_mean",
    "metric_std",
    "metric_ci95_low",
    "metric_ci95_high",
    "val_loss_mean",
    "val_loss_std",
    "val_loss_ci95_low",
    "val_loss_ci95_high",
    "n_params_mean",
    "flops_per_forward_mean",
    "latency_ms_per_forward_mean",
)

# 帕累托前沿表（path.pareto.csv）的稳定列名；仅当分析结果
# 携带可用的 pareto_frontier 扩展时随 --compare-csv 写出。
_COMPARISON_CSV_PARETO_COLUMNS = (
    "cell",
    "metric",
    "higher_is_better",
    "performance",
    "performance_ci95_low",
    "performance_ci95_high",
    "cost_basis",
    "cost",
    "on_frontier",
    "dominated_by",
)



def _comparison_csv_cell(
    value: object,
) -> object:
    """CSV 单元格规范化：None→空串，布尔→true/false，嵌套结构→JSON。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_json_safe(value), ensure_ascii=False)
    return value



def _comparison_contrast_row(
    contrast: Dict[str, object],
    family: str,
) -> Dict[str, object]:
    """把一个对比记录摊平成 CSV 行（缺失字段写空单元格）。"""
    paired_diagnostics = _as_dict(
        contrast.get("paired_diagnostics")
    )
    variance_diagnostics = _as_dict(
        contrast.get("variance_diagnostics")
    )
    fragility = _as_dict(contrast.get("fragility"))
    attrition = _as_dict(contrast.get("attrition_bounds"))
    dz_ci = _as_dict(contrast.get("cohens_dz_ci95"))
    gz_ci = _as_dict(contrast.get("hedges_gz_ci95"))
    cliff_ci = _as_dict(contrast.get("cliffs_delta_ci95"))
    result_verdict = _as_dict(contrast.get("result_verdict"))
    cross_metric = _as_dict(contrast.get("cross_metric_summary"))
    cost_efficiency = _as_dict(contrast.get("cost_efficiency"))
    gain_per_cost_ci = cost_efficiency.get("gain_per_cost_ci95")
    gain_per_cost_low = None
    gain_per_cost_high = None
    if (
        isinstance(gain_per_cost_ci, (list, tuple))
        and len(gain_per_cost_ci) == 2
    ):
        gain_per_cost_low = gain_per_cost_ci[0]
        gain_per_cost_high = gain_per_cost_ci[1]
    row: Dict[str, object] = {
        "family": family,
        "cells": contrast.get("cells"),
        "factor": contrast.get("factor"),
        "baseline": contrast.get("baseline"),
        "variant": contrast.get("variant"),
        "baseline_value": contrast.get("baseline_value"),
        "variant_value": contrast.get("variant_value"),
        "confounded": contrast.get("confounded"),
        "differing_factors": contrast.get("differing_factors"),
        "mean_baseline": contrast.get("mean_baseline"),
        "mean_variant": contrast.get("mean_variant"),
        "std_baseline": contrast.get("std_baseline"),
        "std_variant": contrast.get("std_variant"),
        "delta": contrast.get("delta"),
        "ci95_low": contrast.get("ci95_low"),
        "ci95_high": contrast.get("ci95_high"),
        "ci_family_adjusted_low": contrast.get(
            "ci_family_adjusted_low"
        ),
        "ci_family_adjusted_high": contrast.get(
            "ci_family_adjusted_high"
        ),
        "se": contrast.get("se"),
        "t": contrast.get("t"),
        "df": contrast.get("df"),
        "test": contrast.get("test"),
        "n_pairs": contrast.get("n_pairs"),
        "n_baseline": contrast.get("n_baseline"),
        "n_variant": contrast.get("n_variant"),
        "p_value": contrast.get("p_value"),
        "p_value_holm": contrast.get("p_value_holm"),
        "p_value_bh": contrast.get("p_value_bh"),
        "p_value_correction_basis": contrast.get(
            "p_value_correction_basis"
        ),
        "p_value_source": contrast.get("p_value_source"),
        "significant": contrast.get("significant"),
        "significant_raw": contrast.get("significant_raw"),
        "randomization_p_value": contrast.get(
            "randomization_p_value"
        ),
        "wilcoxon_p_value": contrast.get("wilcoxon_p_value"),
        "wilcoxon_method": contrast.get("wilcoxon_method"),
        "wilcoxon_rank_biserial": contrast.get(
            "wilcoxon_rank_biserial"
        ),
        "delta_over_noise": contrast.get("delta_over_noise"),
        "hedges_g": contrast.get("hedges_g"),
        "cohens_dz": contrast.get("cohens_dz"),
        "cohens_dz_ci95_low": dz_ci.get("low"),
        "cohens_dz_ci95_high": dz_ci.get("high"),
        "hedges_gz": contrast.get("hedges_gz"),
        "hedges_gz_ci95_low": gz_ci.get("low"),
        "hedges_gz_ci95_high": gz_ci.get("high"),
        "cliffs_delta": contrast.get("cliffs_delta"),
        "cliffs_delta_ci95_low": cliff_ci.get("low"),
        "cliffs_delta_ci95_high": cliff_ci.get("high"),
        "paired_diagnostics_status": paired_diagnostics.get(
            "status"
        ),
        "paired_diagnostics_skewness": paired_diagnostics.get(
            "skewness"
        ),
        "paired_diagnostics_kurtosis": paired_diagnostics.get(
            "excess_kurtosis"
        ),
        "variance_diagnostics_status": variance_diagnostics.get(
            "status"
        ),
        "variance_ratio": variance_diagnostics.get(
            "variance_ratio"
        ),
        "fragility_verdict": fragility.get("verdict"),
        "attrition_bounds_verdict": attrition.get("verdict"),
        "equivalent": contrast.get("equivalent"),
        "tost_p_value": contrast.get("tost_p_value"),
        "equivalence_margin_abs": contrast.get(
            "equivalence_margin_abs"
        ),
        "verdict": contrast.get("verdict"),
        "cost_verdict": contrast.get("cost_verdict"),
        "result_verdict": result_verdict.get("verdict"),
        "result_verdict_action": result_verdict.get("action"),
        "cross_metric_consistent": contrast.get(
            "cross_metric_consistent"
        ),
        "cross_metric_divergent": contrast.get(
            "cross_metric_divergent"
        ),
        "cross_metric_composite_cliffs_delta": cross_metric.get(
            "composite_cliffs_delta"
        ),
        "cross_metric_composite_cliffs_delta_iqr": cross_metric.get(
            "composite_cliffs_delta_iqr"
        ),
        "cross_metric_divergent_families": cross_metric.get(
            "divergent_families"
        ),
        "cost_inefficient": cost_efficiency.get("cost_inefficient"),
        "cost_unproven": cost_efficiency.get("cost_unproven"),
        "gain_per_cost": cost_efficiency.get("gain_per_cost"),
        "gain_per_cost_ci95_low": gain_per_cost_low,
        "gain_per_cost_ci95_high": gain_per_cost_high,
        "cost_ratio": cost_efficiency.get("cost_ratio"),
    }
    return row



def _comparison_aggregate_row(
    aggregate: Dict[str, object],
    metric: str,
) -> Dict[str, object]:
    """把一个实验单元的聚合摊平成 CSV 行（分析指标 + val_loss）。"""
    ci95 = _as_dict(aggregate.get("ci95"))
    metric_ci = _as_dict(ci95.get(metric))
    loss_ci = _as_dict(ci95.get("val_loss"))
    costs = _as_dict(aggregate.get("costs"))
    params = _as_dict(costs.get("n_params"))
    flops = _as_dict(costs.get("flops_per_forward"))
    latency = _as_dict(costs.get("latency_ms_per_forward"))
    return {
        "cell": aggregate.get("label"),
        "n_runs": aggregate.get("n_runs"),
        "effective_seed_count": aggregate.get(
            "effective_seed_count"
        ),
        "deterministic": aggregate.get("deterministic"),
        "duplicate_seeds": bool(aggregate.get("duplicate_seeds")),
        "metric_mean": aggregate.get(f"{metric}_mean"),
        "metric_std": aggregate.get(f"{metric}_std"),
        "metric_ci95_low": metric_ci.get("low"),
        "metric_ci95_high": metric_ci.get("high"),
        "val_loss_mean": aggregate.get("val_loss_mean"),
        "val_loss_std": aggregate.get("val_loss_std"),
        "val_loss_ci95_low": loss_ci.get("low"),
        "val_loss_ci95_high": loss_ci.get("high"),
        "n_params_mean": params.get("mean"),
        "flops_per_forward_mean": flops.get("mean"),
        "latency_ms_per_forward_mean": latency.get("mean"),
    }



def _comparison_csv_write(
    path: Path,
    columns: Sequence[str],
    rows: List[Dict[str, object]],
) -> None:
    """原子写出单个 CSV 文件（先写临时文件再 os.replace）。"""
    import csv

    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(
                handle,
                fieldnames=list(columns),
                extrasaction="ignore",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        column: _comparison_csv_cell(
                            row.get(column)
                        )
                        for column in columns
                    }
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)



def _comparison_sequential_lookup(
    analysis: Dict[str, object],
) -> Dict[str, Dict[str, object]]:
    """把序贯校正结果按「基线→变体」标签索引，供 CSV 列填充。"""
    sequential = _as_dict(analysis.get("sequential_analysis"))
    lookup: Dict[str, Dict[str, object]] = {}
    entries = sequential.get("entries")
    if not isinstance(entries, list):
        return lookup
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        label = entry.get("label")
        if isinstance(label, str) and label not in lookup:
            lookup[label] = entry
    return lookup



def _comparison_attach_sequential(
    row: Dict[str, object],
    sequential_by_label: Dict[str, Dict[str, object]],
) -> None:
    """把序贯校正字段写进对比行（缺记录时留空）。"""
    label = "{}→{}".format(
        row.get("baseline"), row.get("variant")
    )
    entry = sequential_by_label.get(label)
    if not entry:
        return
    row["p_value_sequential"] = entry.get("p_value")
    row["p_value_sequential_bonferroni"] = entry.get(
        "p_value_bonferroni"
    )
    row["significant_sequential_boundary"] = entry.get(
        "significant_boundary"
    )
    row["sequential_verdict"] = entry.get("verdict")


def _comparison_multiverse_lookup(
    analysis: Dict[str, object],
) -> Dict[str, Dict[str, object]]:
    """把多重宇宙分析按「基线→变体」标签索引，供 CSV 列填充。"""
    multiverse = _as_dict(analysis.get("multiverse_analysis"))
    lookup: Dict[str, Dict[str, object]] = {}
    entries = multiverse.get("entries")
    if not isinstance(entries, list):
        return lookup
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        label = entry.get("label")
        if isinstance(label, str) and label not in lookup:
            lookup[label] = entry
    return lookup


def _comparison_attach_multiverse(
    row: Dict[str, object],
    multiverse_by_label: Dict[str, Dict[str, object]],
) -> None:
    """把多重宇宙分析字段写进对比行（缺记录时留空）。"""
    label = "{}→{}".format(
        row.get("baseline"), row.get("variant")
    )
    entry = multiverse_by_label.get(label)
    if not entry:
        return
    row["multiverse_n_specs"] = entry.get("n_specs")
    row["multiverse_share_improving"] = entry.get("share_improving")
    row["multiverse_spec_median_improvement"] = entry.get(
        "spec_median_improvement"
    )
    row["multiverse_primary_outlier"] = entry.get("primary_spec_outlier")
    row["multiverse_verdict"] = entry.get("verdict")


def _comparison_seed_stability_lookup(
    analysis: Dict[str, object],
) -> Dict[str, Dict[str, object]]:
    """把种子稳定性诊断按「基线→变体」标签索引，供 CSV 列填充。"""
    lookup: Dict[str, Dict[str, object]] = {}
    report = _as_dict(analysis.get("seed_stability"))
    for entry in report.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        label = entry.get("label")
        if isinstance(label, str) and label not in lookup:
            lookup[label] = entry
    return lookup


def _comparison_attach_seed_stability(
    row: Dict[str, object],
    stability_by_label: Dict[str, Dict[str, object]],
) -> None:
    """把种子稳定性诊断字段写进对比行（缺记录时留空）。"""
    label = "{}→{}".format(
        row.get("baseline"), row.get("variant")
    )
    entry = stability_by_label.get(label)
    if not entry:
        return
    split_half = _as_dict(entry.get("split_half"))
    prediction = _as_dict(entry.get("prediction"))
    interval = prediction.get("prediction_interval_95_next_seed")
    row["seed_stability_verdict"] = entry.get("verdict")
    row["seed_stability_share_sign_disagree"] = split_half.get(
        "share_half_sign_disagrees_full"
    )
    row["seed_stability_share_one_significant"] = split_half.get(
        "share_splits_exactly_one_half_significant"
    )
    row["seed_stability_p_next_flip"] = prediction.get(
        "p_next_seed_opposite_sign"
    )
    if isinstance(interval, list) and len(interval) > 1:
        row["seed_stability_pi95_low"] = interval[0]
        row["seed_stability_pi95_high"] = interval[1]


def _comparison_bootstrap_adequacy_lookup(
    analysis: Dict[str, object],
) -> Dict[str, Dict[str, object]]:
    """把重分充分性诊断按「基线→变体」标签索引，供 CSV 列填充。"""
    lookup: Dict[str, Dict[str, object]] = {}
    report = _as_dict(analysis.get("bootstrap_diagnostics"))
    for entry in report.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        label = entry.get("label")
        if isinstance(label, str) and label not in lookup:
            lookup[label] = entry
    return lookup


def _comparison_attach_bootstrap_adequacy(
    row: Dict[str, object],
    adequacy_by_label: Dict[str, Dict[str, object]],
) -> None:
    """把重分充分性诊断字段写进对比行（缺记录时留空）。"""
    label = "{}→{}".format(
        row.get("baseline"), row.get("variant")
    )
    entry = adequacy_by_label.get(label)
    if not entry:
        return
    row["bootstrap_adequacy_verdict"] = entry.get("verdict")
    row["bootstrap_adequacy_rel_mc_se"] = entry.get("rel_mc_se")
    row["bootstrap_adequacy_recommended_b"] = entry.get("recommended_b")


def _comparison_effect_calibration_lookup(
    analysis: Dict[str, object],
) -> Dict[str, Dict[str, object]]:
    """把效应量领域校准按「基线→变体」标签索引，供 CSV 列填充。"""
    calibration = _as_dict(analysis.get("effect_size_calibration"))
    lookup: Dict[str, Dict[str, object]] = {}
    for entry in calibration.get("contrasts") or []:
        if not isinstance(entry, dict):
            continue
        label = entry.get("label")
        if isinstance(label, str) and label not in lookup:
            lookup[label] = entry
    return lookup


def _comparison_attach_effect_calibration(
    row: Dict[str, object],
    calibration_by_label: Dict[str, Dict[str, object]],
) -> None:
    """把效应量领域校准字段写进对比行（缺记录时留空）。"""
    label = "{}→{}".format(
        row.get("baseline"), row.get("variant")
    )
    entry = calibration_by_label.get(label)
    if not entry:
        return
    row["effect_g_percentile_in_domain"] = entry.get(
        "percentile_in_domain"
    )
    row["effect_domain_verdict"] = entry.get("domain_verdict")
    row["effect_cohen_label"] = entry.get("cohen_label")


def _comparison_type_sm_lookup(
    analysis: Dict[str, object],
) -> Dict[str, Dict[str, object]]:
    """把 Type S/M 分析按「基线→变体」标签索引，供 CSV 列填充。"""
    type_sm = _as_dict(analysis.get("type_sm_error"))
    lookup: Dict[str, Dict[str, object]] = {}
    for entry in type_sm.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        label = entry.get("label")
        if isinstance(label, str) and label not in lookup:
            lookup[label] = entry
    return lookup


def _comparison_attach_type_sm(
    row: Dict[str, object],
    type_sm_by_label: Dict[str, Dict[str, object]],
) -> None:
    """把 Type S/M 字段写进对比行（缺记录时留空）。"""
    label = "{}→{}".format(
        row.get("baseline"), row.get("variant")
    )
    entry = type_sm_by_label.get(label)
    if not entry:
        return
    row["type_sm_design_effect"] = entry.get("design_effect")
    row["type_sm_design_effect_source"] = entry.get(
        "design_effect_source"
    )
    nominal = _as_dict(entry.get("nominal"))
    row["type_s_error"] = nominal.get("type_s_error")
    row["type_m_exaggeration"] = nominal.get(
        "exaggeration_factor"
    )
    bonferroni = _as_dict(entry.get("bonferroni"))
    row["type_s_error_bonferroni"] = bonferroni.get(
        "type_s_error"
    )
    row["type_m_exaggeration_bonferroni"] = bonferroni.get(
        "exaggeration_factor"
    )
    row["type_sm_verdict"] = entry.get("verdict")



def write_comparison_csv_files(
    path: Path,
    analysis: Dict[str, object],
) -> List[Path]:
    """
    把对比分析导出为机器可读的 CSV 表格（--compare-csv）。

    JSON 报告（--compare-report）是完整但嵌套的证据结构；
    CSV 导出面向二次分析与绘图工具（pandas/电子表格），把
    结果摊平成稳定列名：

    - ``path``：对比表（单因子对比、--compare-baseline 直接
      对比与全因子主效应/交互，family 列区分来源）；
    - ``path.aggregates.csv``（自动派生）：各实验单元的
      Mean ± Std 与 95% CI；
    - ``path.pareto.csv``（自动派生，仅有完整「判定指标 ×
      成本」测量时写出）：各实验单元在精度/效率平面上的
      帕累托前沿归属与被支配关系，供权衡可视化。

    导出只读分析结果，不重算统计量；混杂对比只写身份列，
    统计列留空，避免下游把不可归因的对比当成有效检验。
    """
    metric = str(analysis.get("metric", "val_loss"))
    sequential_by_label = _comparison_sequential_lookup(analysis)
    multiverse_by_label = _comparison_multiverse_lookup(analysis)
    calibration_by_label = _comparison_effect_calibration_lookup(analysis)
    type_sm_by_label = _comparison_type_sm_lookup(analysis)
    stability_by_label = _comparison_seed_stability_lookup(analysis)
    adequacy_by_label = _comparison_bootstrap_adequacy_lookup(analysis)
    contrast_rows: List[Dict[str, object]] = []
    for family, key in (
        ("single_factor", "contrasts"),
        ("baseline", "reference_contrasts"),
    ):
        entries = analysis.get(key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict):
                row = _comparison_contrast_row(entry, family)
                _comparison_attach_sequential(row, sequential_by_label)
                _comparison_attach_multiverse(row, multiverse_by_label)
                _comparison_attach_effect_calibration(
                    row, calibration_by_label
                )
                _comparison_attach_type_sm(row, type_sm_by_label)
                _comparison_attach_seed_stability(row, stability_by_label)
                _comparison_attach_bootstrap_adequacy(
                    row, adequacy_by_label
                )
                contrast_rows.append(row)
    factorial = _as_dict(analysis.get("factorial_effects"))
    effects = factorial.get("effects")
    if isinstance(effects, list):
        for entry in effects:
            if isinstance(entry, dict):
                row = _comparison_contrast_row(entry, "factorial")
                _comparison_attach_sequential(row, sequential_by_label)
                _comparison_attach_multiverse(row, multiverse_by_label)
                _comparison_attach_effect_calibration(
                    row, calibration_by_label
                )
                _comparison_attach_type_sm(row, type_sm_by_label)
                _comparison_attach_seed_stability(row, stability_by_label)
                _comparison_attach_bootstrap_adequacy(
                    row, adequacy_by_label
                )
                contrast_rows.append(row)
    aggregate_rows: List[Dict[str, object]] = []
    aggregates = analysis.get("aggregates")
    if isinstance(aggregates, list):
        for aggregate in aggregates:
            if isinstance(aggregate, dict):
                aggregate_rows.append(
                    _comparison_aggregate_row(aggregate, metric)
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    _comparison_csv_write(
        path,
        _COMPARISON_CSV_CONTRAST_COLUMNS,
        contrast_rows,
    )
    aggregates_path = path.with_name(
        path.stem + ".aggregates" + path.suffix
    )
    _comparison_csv_write(
        aggregates_path,
        _COMPARISON_CSV_AGGREGATE_COLUMNS,
        aggregate_rows,
    )
    print(f"[compare-csv] 对比表已写入 {path}")
    print(f"[compare-csv] 聚合表已写入 {aggregates_path}")
    written: List[Path] = [path, aggregates_path]
    extensions = _as_dict(analysis.get("result_extensions"))
    pareto = _as_dict(extensions.get("pareto_frontier"))
    if pareto.get("available"):
        pareto_rows: List[Dict[str, object]] = []
        performance_ci: Dict[str, object] = {}
        for point in pareto.get("points") or []:
            if not isinstance(point, dict):
                continue
            ci = point.get("performance_ci95")
            performance_ci = ci if isinstance(ci, dict) else {}
            pareto_rows.append(
                {
                    "cell": point.get("cell"),
                    "metric": pareto.get("metric"),
                    "higher_is_better": pareto.get(
                        "higher_is_better"
                    ),
                    "performance": point.get("performance"),
                    "performance_ci95_low": performance_ci.get(
                        "low"
                    ),
                    "performance_ci95_high": performance_ci.get(
                        "high"
                    ),
                    "cost_basis": pareto.get("cost_basis"),
                    "cost": point.get("cost"),
                    "on_frontier": bool(point.get("on_frontier")),
                    "dominated_by": point.get("dominated_by"),
                }
            )
        pareto_path = path.with_name(
            path.stem + ".pareto" + path.suffix
        )
        _comparison_csv_write(
            pareto_path,
            _COMPARISON_CSV_PARETO_COLUMNS,
            pareto_rows,
        )
        print(f"[compare-csv] 帕累托表已写入 {pareto_path}")
        written.append(pareto_path)
    return written



# ============================================================
# Sanity overfit check
# ============================================================

def _expert_parameter_ids(model: nn.Module) -> set:
    """
    收集 MoE 专家参数的 id 集合。

    专家参数是本模型里唯一可能因「本批次没有 token 路由到该
    专家」而合法缺失/零梯度的参数；其余参数（embedding /
    attention / router / norm / lm_head）在任何输入下都必须
    收到梯度，缺失即说明计算图断链。
    """
    expert_ids = set()

    for module in model.modules():
        if isinstance(module, SparseMoE):
            for expert in module.experts:
                for parameter in expert.parameters():
                    expert_ids.add(id(parameter))

    return expert_ids
