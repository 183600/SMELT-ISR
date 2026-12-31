from __future__ import annotations

import argparse
import math
import json
from pathlib import Path

from exp.analysis import (
    analysis_plan_coverage,
    apply_blind_analysis,
    format_bootstrap_adequacy_summary,
    format_bayesian_summary,
    format_coverage_summary,
    format_curve_phenotype_summary,
    format_effect_calibration_summary,
    format_multiverse_summary,
    format_negative_controls_summary,
    format_pcurve_summary,
    format_seed_stability_summary,
    format_sequential_summary,
    format_time_to_quality_summary,
    format_trajectory_summary,
    format_type_sm_summary,
    run_bootstrap_adequacy_analysis,
    run_bayesian_analysis,
    run_curve_phenotype_analysis,
    run_effect_size_calibration,
    run_multiverse_analysis,
    run_negative_controls,
    run_pcurve_analysis,
    run_seed_stability_analysis,
    run_sequential_analysis,
    run_time_to_quality_analysis,
    run_trajectory_analysis,
    run_type_sm_analysis,
    unblind_and_record,
    validate_bootstrap_adequacy_options,
    validate_bayesian_options,
    validate_curve_phenotype_options,
    validate_multiverse_options,
    validate_pcurve_options,
    validate_seed_stability_options,
    validate_trajectory_options,
)
from exp._helpers import read_only_entry_conflict_error


# ============================================================
# mainflow 内的辅助函数：等价界显式性恢复、扩展分析对比去重
#
# 定义在 mainflow 入口函数之外：它们使用函数局部变量，不需要登记
# 进 exp._manifest.MAIN_OWNED，也不会向隔离命名空间新增全局状态。
# ============================================================


def _saved_equivalence_margin_was_declared(saved_args, out_dir) -> bool:
    """检查点/先前运行是否把等价界作为训练前声明记录过。

    ``--equivalence-margin`` 的 argparse 默认值 0.01 只是 TOST 的默认
    等价界，不等于训练前声明。返回 True 的情形：
    - 检查点 ``args.equivalence_margin_explicit`` 明确为 True；
    - 旧版检查点没有显式性字段，但保存的等价界不是默认值（只可能来自
      显式命令行或预注册）；
    - 运行目录已有 config.json 的 ``args`` / ``hypothesis_preregistration``
      显式标记为 True、旧记录里非默认等价界、或预注册 record 的
      ``applied_fields`` 含等价界。

    检查点明确记录 ``equivalence_margin_explicit=False`` 时以检查点为
    准（新版运行在保存时已如实写入该标记），不再回退查旧 config。
    """
    default_margin = float(_DEFAULT_EQUIVALENCE_MARGIN)

    def _is_non_default_margin(value: object) -> bool:
        try:
            margin = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            return False
        return math.isfinite(margin) and margin > 0.0 and margin != default_margin

    if isinstance(saved_args, dict):
        saved_flag = saved_args.get("equivalence_margin_explicit")
        if isinstance(saved_flag, bool):
            return saved_flag
        if _is_non_default_margin(saved_args.get("equivalence_margin")):
            return True
    # 旧版检查点没有显式性字段：再查运行目录已有的 config.json
    # （可能是新版代码写出的），或旧运行里非默认的预注册等价界。
    config_payload = None
    try:
        config_path = Path(out_dir) / "config.json"
        if config_path.is_file():
            config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        config_payload = None
    if not isinstance(config_payload, dict):
        return False
    config_args = config_payload.get("args")
    if isinstance(config_args, dict) and isinstance(
        config_args.get("equivalence_margin_explicit"), bool
    ):
        return bool(config_args["equivalence_margin_explicit"])
    hypothesis_prereg = config_payload.get("hypothesis_preregistration")
    if isinstance(hypothesis_prereg, dict):
        declared_flag = hypothesis_prereg.get("equivalence_margin_explicit")
        if isinstance(declared_flag, bool):
            return declared_flag
        if _is_non_default_margin(hypothesis_prereg.get("equivalence_margin")):
            return True
    prereg_record = config_payload.get("preregistration")
    if isinstance(prereg_record, dict):
        applied = prereg_record.get("applied_fields")
        if isinstance(applied, list) and any(
            field in applied for field in ("equivalence_margin", "power.equivalence_margin")
        ):
            return True
    return False


def _restore_equivalence_margin_explicit(args, saved_args, out_dir) -> None:
    """resume 时恢复 ``args.equivalence_margin_explicit``。

    ``--equivalence-margin`` 的 argparse 默认值 0.01 只是 TOST 的
    默认等价界，不能冒充训练前声明的预注册值。mainflow 在参数解析
    后把 ``args.equivalence_margin_explicit`` 置为「命令行显式给出」
    或「预注册文件补齐」；续跑时必须从检查点/运行目录恢复该标记，
    否则原本显式声明的等价界会被降级成默认值（或反之）。
    """
    if getattr(args, "equivalence_margin_explicit", False):
        return
    if _saved_equivalence_margin_was_declared(saved_args, out_dir):
        args.equivalence_margin_explicit = True


def _equivalence_margin_explicit_from_applied(
    applied_fields: object,
    current: bool = False,
) -> bool:
    """预注册补齐字段里是否声明了等价界（顶层或 power 块）。

    ``preregistration_apply`` 把由文件补齐的字段记在 ``applied_fields``：
    顶层声明记为 ``equivalence_margin``，power 块声明记为
    ``power.equivalence_margin``。任一出现都表示等价界在训练前被
    显式声明，应与命令行显式给出同样视作 ``equivalence_margin_explicit``。
    """
    if current:
        return True
    fields = (
        applied_fields
        if isinstance(applied_fields, (list, tuple, set, frozenset))
        else ()
    )
    return "equivalence_margin" in fields or "power.equivalence_margin" in fields


def _dedupe_compare_contrasts(compare_analysis):
    """合并单因子对比与基线直接对比，按统一身份去重后供扩展分析使用。

    ``compare_analysis`` 里的 ``contrasts`` 与 ``reference_contrasts``
    来自两个独立家族：``--compare-baseline`` 会让同一对实验单元同时
    出现在两边。直接拼接会把同一对比交给扩展分析（meta/sequential/
    negative-controls/multiverse/pcurve/type-sm 等）当成两个独立研究
    重复计数。这里复用分析流程同一去重口径
    （``deduplicate_family_members``：无序 (baseline, variant)/cells +
    因子 + design/effect_name + metric，先单因子家族、保留先出现者），
    并把跳过数量与明细写入 ``compare_analysis["contrast_deduplication"]``。
    """
    contrast_entries = compare_analysis.get("contrasts")
    reference_entries = compare_analysis.get("reference_contrasts")
    contrast_list = list(contrast_entries) if isinstance(contrast_entries, list) else []
    reference_list = list(reference_entries) if isinstance(reference_entries, list) else []
    deduplicated = deduplicate_family_members(
        contrast_list,
        reference_list,
        metric=compare_analysis.get("metric"),
    )
    unique = deduplicated.get("unique") if isinstance(deduplicated, dict) else None
    unique_contrasts = (
        list(unique) if isinstance(unique, list) else contrast_list + reference_list
    )
    duplicates = deduplicated.get("duplicates") if isinstance(deduplicated, dict) else None
    duplicates_list = list(duplicates) if isinstance(duplicates, list) else []
    n_input = len(contrast_list) + len(reference_list)
    n_skipped = len(duplicates_list)
    compare_analysis["contrast_deduplication"] = {
        "dedupe_key": (
            "family_membership_key: unordered (baseline, variant)/cells + "
            "factor/design/effect_name + metric"
        ),
        "n_contrasts_input": n_input,
        "n_contrasts_unique": len(unique_contrasts),
        "n_duplicates_skipped": n_skipped,
        "duplicates_skipped": duplicates_list,
        "note": (
            "单因子对比与 --compare-baseline 基线直接对比可能包含同一对实验单元："
            "扩展分析只使用去重后的唯一对比（保留先出现的单因子条目），"
            "避免同一对比被当成独立研究重复计数；重复的基线直接对比仍保留在 "
            "reference_contrasts 中并共享单因子家族的校正判定。"
        ),
    }
    if n_skipped:
        print(
            f"[contrast-dedup] 跳过 {n_skipped} 个重复对比（同一 baseline/variant 同时出现在单因子与基线直接对比家族；扩展分析只计入一次）"
        )
    return unique_contrasts


def _MAIN_part_000():
    global parser, shift_flag, shift_label
    parser = argparse.ArgumentParser(description="SMELT-ISR 训练入口")
    parser.add_argument(
        "--data", type=str, default=None, help="训练语料文件（--compare 模式可省略）"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="B",
        choices=sorted(Config.MODEL_MODES),
        help="模型模式；base 为论文的未循环 MoE 基线、smelt 为循环两次的 SMELT、local_base_k2 为只改变合并时机的机制对照、B_early 为 B 的等计算量合并位置对照；dense 为无 MoE、无循环的纯稠密 Transformer 基线（先跑简单基线，再谈复杂模型）",
    )
    parser.add_argument(
        "--dense-fnn-hidden",
        type=int,
        default=None,
        help="dense 基线的 FFN 隐藏宽度；默认 top_k * expert_hidden（与 MoE 单次前向激活参数量对齐的等计算口径），等参数口径可设为 n_experts * expert_hidden",
    )
    parser.add_argument(
        "--init-scheme",
        type=str,
        default="name_hash",
        choices=sorted(Config.INIT_SCHEMES),
        help="参数初始化方案。name_hash（默认）按运行种子与参数名派生独立随机流，使同种子下不同 mode 的共享层拿到相同初始权重，配对对比不会混入初始化差异；module_order 是历史行为（按模块构造顺序消耗全局 RNG），跨 mode 对比时共享层初始化不同，不建议用于方法比较",
    )
    parser.add_argument(
        "--statistical-baseline",
        action="store_true",
        help="不训练神经模型：在 train 上计数、在 val 上网格调优（阶数 × 平滑系数）字节级插值 n-gram 统计基线，并用与神经模型完全相同的固定窗口协议评估；输出与训练运行同构的 config.json / metrics.jsonl",
    )
    parser.add_argument(
        "--ngram-max-order",
        type=int,
        default=5,
        help=f"n-gram 统计基线的最大阶数（字节精确打包上限 为 {_NGRAM_MAX_ORDER}）",
    )
    parser.add_argument(
        "--ngram-alpha-grid",
        nargs="+",
        type=float,
        default=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        help="n-gram 插值平滑系数的候选网格，全部在 val 上调优后取最优（简单基线也必须充分调优）",
    )
    parser.add_argument(
        "--ngram-tuning-metric",
        type=str,
        default=None,
        choices=_NGRAM_TUNING_METRIC_KEYS,
        metavar="METRIC",
        help="n-gram 基线选择 (order, alpha) 的 val 指标；缺省时优先跟随 --primary-metric，否则用 val_loss。在 val_loss 上调好的统计基线不能证明它在 macro F1 / PR-AUC 上也已调强",
    )
    parser.add_argument(
        "--hypothesis",
        type=str,
        default="",
        help="本轮实验要验证的科学假设（必填）：写清楚「预期什么改动带来什么效果、依据什么指标判定成败」，带着假设做实验而不是排列组合超参数",
    )
    parser.add_argument(
        "--rq",
        type=str,
        default="",
        help="本 run 对应的研究问题标签（如 RQ1），与 --hypothesis 一起写入 config.json",
    )
    parser.add_argument(
        "--primary-metric",
        type=str,
        default=None,
        metavar="METRIC",
        help="预注册的主判定指标（--compare-metric 的候选之一）：训练开始前声明本轮以哪个指标判定成败，对比阶段若分析指标与预注册主指标不一致会提示「事后换指标」；未预注册则无法排除指标选择偏差。--statistical-baseline 时仅用于指定 n-gram 的 val 调参口径",
    )
    parser.add_argument(
        "--hypothesis-direction",
        type=str,
        default=None,
        choices=("decrease", "increase"),
        help="预注册的预期方向：实验臂相对对照臂，主指标的数值应当 decrease（下降）还是 increase（上升）。必须与 --primary-metric 一起使用；对比阶段会核对观测方向是否与预注册一致（相反且显著时判为假设被推翻）",
    )
    parser.add_argument(
        "--hypothesis-min-effect",
        type=float,
        default=None,
        metavar="REL",
        help="预注册的最小有意义相对效应（如 0.02 = 2%%，相对对照臂均值）：观测效应达到该幅度才支持假设；必须与 --primary-metric 和 --hypothesis-direction 一起使用。事先声明的最小效应可以区分「方向对但小到没有实际意义」与真正支持假设",
    )
    parser.add_argument(
        "--hypothesis-baseline",
        type=str,
        default=None,
        choices=sorted(Config.ALL_MODES),
        metavar="MODE",
        help="预注册的对照基线（训练前声明本轮与哪个臂比较）：对比阶段若 --compare-baseline 指定了别的模式会提示 baseline shopping；未显式指定分析基线时采用该预注册值。缺少它时事后换一个更弱的臂当基线，任何显著性与等价性结论都可以被操纵",
    )
    parser.add_argument(
        "--selection-metric",
        type=str,
        default=None,
        choices=_SELECTION_METRIC_KEYS,
        metavar="METRIC",
        help="验证集 checkpoint 选型与早停依据的指标（默认 val_loss；预注册了 --primary-metric 且该指标在周期验证中可计算时默认跟随主指标）：按宏观 F1 判定成败时若仍按 val_loss 选型，最终模型并不是按假设口径选出来的。可选范围限于周期验证实际计算的指标（AUC 默认只在最终评估计算；选为选型指标或加 --periodic-auc 后可在周期验证计算）",
    )
    parser.add_argument(
        "--periodic-auc",
        action="store_true",
        help="在每个周期验证点计算与 final/test 同口径的 PR-AUC / lift / ROC-AUC（额外前向开销）。用于生成避开 checkpoint 选型偏差的 <metric>_at_common_step 排序指标；AUC 已被选为--selection-metric 时自动启用，无需重复传",
    )
    parser.add_argument(
        "--skip-hypothesis-check",
        action="store_true",
        help="显式跳过假设检查（只建议纯工程目的的临时运行使用；跳过会被记录进 config.json）",
    )
    parser.add_argument(
        "--preregistration",
        type=str,
        default=None,
        metavar="FILE",
        help="训练前冻结的预注册 JSON（study_id / frozen_commit / 主指标 / 方向 / 最小效应 / 共同步数 / 对照臂 / 种子集合 / 数据指纹）。文件补齐未显式给出的命令行参数；显式冲突、代码提交不一致、工作区脏或数据指纹不一致时拒绝启动。--compare / --sanity-only / --suite-baseline-tuning 不适用",
    )
    parser.add_argument("--out", type=str, default=None, help="输出目录（--compare 模式可省略）")
    parser.add_argument(
        "--allow-overwrite-out",
        action="store_true",
        help="显式允许全新训练复用非空 --out 目录：默认拒绝，因为训练会截断 metrics.jsonl 并覆盖 config.json，使上一轮实验的训练曲线与最终结果不可追溯",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.05,
        help="按时间顺序划给验证集的尾部比例（默认 0.05）；划分不随机打乱",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.05,
        help="按时间顺序划给测试集的尾部比例（默认 0.05）；测试集训练期间尘封，仅在 --evaluate-test 时评估一次",
    )
    parser.add_argument(
        "--entity-manifest",
        type=str,
        default=None,
        metavar="FILE",
        help="显式实体清单（JSON 数组，按群组序号给 entity_id）：审计同一用户/作者/文档是否跨 split。--group-separator 只保证连续片段完整，不能识别非相邻片段的同一实体",
    )
    parser.add_argument(
        "--domain-manifest",
        type=str,
        default=None,
        metavar="FILE",
        help='领域清单（JSONL，每行 {"group_id": i, "domain": "..."}，按语料群组序号给每个群组标注领域）：--subpopulation-shift-audit 用它做按领域分层的子群体偏移审计；清单 SHA-256 写入数据卡 provenance，群组数与语料群组数不一致时分层审计降级为不可用',
    )
    parser.add_argument(
        "--allow-entity-overlap",
        action="store_true",
        help="显式允许实体跨 split（默认拒绝训练/拒绝解封）：跨 split 实体是群组级泄露，豁免会写入配置",
    )
    parser.add_argument(
        "--split-policy",
        type=str,
        default="contiguous",
        choices=("contiguous", "chronological"),
        help="切分口径：contiguous（默认）只是按文件顺序做连续前缀切分，除非语料确实按时间排序，否则不构成时间切分；chronological 需要 --time-order-manifest 证明文件顺序与时间戳单调一致。文档/来源分层或来源外推切分仍需显式群组/来源清单",
    )
    parser.add_argument(
        "--time-order-manifest",
        type=str,
        default=None,
        metavar="FILE",
        help="时间顺序清单（JSONL 或每行一个 ISO-8601 时间戳，按语料文件顺序）。仅 --split-policy chronological 时必填；时间戳非单调时拒绝启动",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="训练结束后在测试集上做唯一一次最终评估；不设置时测试集完全不被访问",
    )
    parser.add_argument(
        "--test-ledger",
        type=str,
        default=None,
        metavar="FILE",
        help="研究级测试集访问账本（JSONL，只追加）。建议放在所有候选共享的目录：每次 --evaluate-test 记录数据/测试 split 指纹、候选目录、代码指纹与时间；同一测试集被多个候选访问时显式披露。未显式给出时回退到环境变量 SMELT_ISR_TEST_LEDGER（批量实验设置一次即可跨目录强制只解封一次）；两者都缺失时账本只写入输出目录内，只防同目录重复",
    )
    parser.add_argument(
        "--allow-repeat-test-access",
        action="store_true",
        help="允许同一测试集被其它候选/目录再次解封（默认拒绝）。启用后最终报告必须列出全部访问；该豁免写入账本",
    )
    parser.add_argument(
        "--study-id",
        type=str,
        default=None,
        help="研究/确认阶段标识，写入 test 记录与访问账本，用于把多次运行归到同一个预注册比较",
    )
    parser.add_argument(
        "--final-test-comparison",
        nargs="+",
        default=None,
        metavar="RUN_DIR",
        help="只读汇总冻结候选的 test 记录（不重新评估、不选择）：列出全部候选、缺失 test 的候选与访问账本重复次数。最终确认应先冻结候选再一次性解封测试集",
    )
    parser.add_argument(
        "--group-separator",
        type=str,
        default=None,
        help="群组数据协议：把语料按该分隔符切成「群组」（如文档/用户记录分隔符，支持 \\n、\\xHH 等转义），train/val/test 的切分位置吸附到群组边界，任何群组都不会跨 split（防止同一群组的信息同时出现在训练与验证/测试两侧）；不设置时按单一字节流在名义位置连续切分",
    )
    parser.add_argument(
        "--doc-weights",
        type=str,
        default=None,
        metavar="FILE",
        help='文档级加权采样（需要 --group-separator）：JSONL 清单每行 {"group_id": i, "weight": w}，group_id 连续覆盖 0..群组数-1，weight 为有限非负数且至少一个大于 0；训练窗口起点的采样概率与其所属文档的权重成正比（同一文档内部仍均匀；权重 0 的文档不进入训练批；被清洗区间的起点不可采样）。生效逐起点权重与清单文件的 SHA-256 写入 data.processing.doc_weighting，resume 与 --compare 会核对加权协议未被替换；未提供时保持均匀采样路径逐位一致',
    )
    parser.add_argument(
        "--deduplicate-train-groups",
        action="store_true",
        help="训练集群组级去重（需要 --group-separator）：只从 train 中剔除与 val/test 或更早训练群组内容完全相同的群组，被剔除的字节不进入任何训练窗口；val/test 的字节与切分位置完全不变。用于清洗跨 split 重复文档造成的泄露与训练集重复样本",
    )
    parser.add_argument(
        "--drop-train-shared-chunks",
        action="store_true",
        help="训练集跨 split 近似重复清洗（需要 --group-separator）：用内容定义分块找出与 val （默认；显式 --clean-train-against-test 时含 test）共享至少一个完整窗口长度连续块的训练群组，并整组剔除；精确群组去重抓不到的「长群组里嵌入评估片段/错位复制」泄露也会被清除。val/test 的字节与切分位置完全不变",
    )
    parser.add_argument(
        "--drop-train-near-duplicate-groups",
        action="store_true",
        help="训练集近重复清洗（需要 --group-separator）：按字节 k-shingle 集合的 Jaccard 相似度，把与 val （默认；显式 --clean-train-against-test 时含 test）或更早 train 群组相似度达到阈值的训练群组整组剔除；精确群组指纹与内容定义分块抓不到的改写/转载/轻微编辑重复会被这条内容级规则发现。val/test 的字节、切分位置与指纹完全不变",
    )
    parser.add_argument(
        "--near-duplicate-audit",
        action="store_true",
        help="只读近重复审计（需要 --group-separator）：不删除任何数据。data_audit.near_duplicates 报告与 val（解封时含 test）或更早 train 近似的训练群组；data_audit.evaluation_near_duplicates 另报告 val/test 内部与 val↔test 的近重复评估群组、独立簇数与有效群组数，用于判断 bootstrap/选型的有效样本是否被近重复内容虚增。两处都给出最佳匹配位置、Jaccard 值与哈希/草图口径。用于先看清重复程度再决定是否启用 --drop-train-near-duplicate-groups",
    )
    parser.add_argument(
        "--near-duplicate-threshold",
        type=float,
        default=_NEAR_DUP_DEFAULT_THRESHOLD,
        metavar="JACCARD",
        help=f"近重复判定的 Jaccard 阈值（0, 1]，默认 {_NEAR_DUP_DEFAULT_THRESHOLD}；相似度按完整 shingle 集合精确复核，草图只用于候选生成。阈值决定删除比例，必须与清洗开关一起写入预注册",
    )
    parser.add_argument(
        "--near-duplicate-shingle-bytes",
        type=int,
        default=_NEAR_DUP_DEFAULT_SHINGLE_BYTES,
        metavar="BYTES",
        help=f"近重复相似度的字节 shingle 长度，默认 {_NEAR_DUP_DEFAULT_SHINGLE_BYTES}；越短越敏感于局部改写、候选越多，越长越接近整段复制检测。允许 1..{_NEAR_DUP_MAX_SHINGLE_BYTES}",
    )
    parser.add_argument(
        "--data-methodology-audit",
        action="store_true",
        help="数据处理方法论审计（只读，默认关闭）：启用廉价的只读诊断段——train 内部 K 块漂移扫描（默认 8 块）、群组长度分布诊断、近重复阈值敏感性披露与包含度审计（需 --group-separator；默认只对照 val，--evaluate-test 解封时含 test），并把已解析的时间清单与语料群组数交叉核对。全部证据只进 data_audit 对应段与 warnings，不改变任何硬门/清洗行为。零假设标定计算较重，需另显式 --shift-null-permutations",
    )
    parser.add_argument(
        "--shift-null-permutations",
        type=int,
        default=None,
        metavar="B",
        help="分布偏移零假设标定的重分次数（0 或不传 = 关闭）：把 train/val(/test) 观测混合后随机重分 B 次，给出语料特异的 JS 零分布与 p 值，与固定阈值互为补充。上限 512（p 值分辨率 1/(B+1)）；大语料混合池超上限时按固定种子下采样并披露",
    )
    parser.add_argument(
        "--shift-null-seed",
        type=int,
        default=20261129,
        metavar="SEED",
        help="零假设标定的置换种子（默认 20261129）：每个配对×统计量用 sha256 派生的确定性子种子，同输入永远得到同一零分布",
    )
    parser.add_argument(
        "--train-drift-blocks",
        type=int,
        default=None,
        metavar="K",
        help="train 内部漂移扫描的等分块数（0 = 显式关闭）：默认关闭；--data-methodology-audit 时默认 8。有效训练内容按字节等分为 K 块做两两字节 JS，检测不跨 split 边界的内部非平稳；允许 0 或 2..64",
    )
    parser.add_argument(
        "--group-length-diagnostics",
        action="store_true",
        help="群组长度分布诊断（只读）：每 split 的长度分位数、max/median 不均衡比与前 10%% 字节占比；等字节切分/分块清洗/群组 bootstrap 都隐含「群组长度不极端失衡」，该段把假设变成可见证据",
    )
    parser.add_argument(
        "--near-dup-threshold-sensitivity",
        action="store_true",
        help="近重复阈值敏感性披露（只读，需 --group-separator）：基于候选对的精确 Jaccard 报告阈值附近近失带与翻转表；预注册冻结的阈值若近失带非空，结论应披露「换一个同样合理的阈值会翻转多少配对」",
    )
    parser.add_argument(
        "--near-dup-containment-audit",
        action="store_true",
        help="包含度审计（只读，需 --group-separator）：containment=|A∩B|/min(|A|,|B|)，找出「短内容整体嵌入长文档、Jaccard 被并集稀释」的转载/摘录型泄露候选（Jaccard 口径对其盲视）；只报告证据，不删除",
    )
    parser.add_argument(
        "--near-dup-sensitivity-margin",
        type=float,
        default=0.1,
        metavar="MARGIN",
        help="近重复敏感性近失带宽度（默认 0.1）：Jaccard 落在 [threshold-margin, threshold) 的配对视为「换一个同样合理的阈值就可能翻转」；允许 (0, 1)",
    )
    parser.add_argument(
        "--data-card",
        action="store_true",
        help="生成数据卡（smelt-isr/data-card/v1，Datasheets for Datasets 口径）：从 CLI 口径、切分状态与 data_audit 证据自动生成 provenance/composition/preprocessing 与 limitations.auto_hints（train 内部非平稳、群组长度失衡、偏移超零假设、近重复阈值敏感、包含度盲区、子群体欠代表等），写入 <out>/data_card.json 并打印摘要。只读，不改变任何硬门行为；人为叙述字段（来源 URL/许可）应在预注册 data.metadata 声明",
    )
    parser.add_argument(
        "--subpopulation-shift-audit",
        action="store_true",
        help="子群体偏移审计（只读，默认关闭，需 --group-separator 与 --domain-manifest）：按领域分层报告逐 split 字节占比、域内 train↔val 字节 JS、长度分桶构成差与域内未见字节值；欠代表（val ≥5%% 而 train <1%%）、缺席、单域主导与长度构成漂移只进 warnings。全局分布偏移指标对「子群体间偏移」盲视，该段补上子群视角。--data-methodology-audit 主开关会一并启用",
    )
    parser.add_argument(
        "--resplit-sensitivity-audit",
        action="store_true",
        help="种子化重切分敏感性审计（只读，默认关闭；与零假设标定同为昂贵段，不随 --data-methodology-audit 自动启用）：用确定性子种子在标称 val/test 比例 ±50%% 相对误差内抖动切分点重切语料（群组不跨界），报告 train↔val 单字节/二元组 JS 的跨重切分 mean/sd/min/max 与观测切分点的 z 分数，回应「单一切分点的方差不可估计」。全部证据只进 data_audit.resplit_sensitivity 段与 warnings，不改变任何硬门行为；test 不参与重切分",
    )
    parser.add_argument(
        "--resplit-count",
        type=int,
        default=None,
        metavar="K",
        help="重切分次数（0 = 显式关闭）：--resplit-sensitivity-audit 时默认 12；每次重切分需对全量语料扫单字节/二元组直方图，按语料大小取 2..64",
    )
    parser.add_argument(
        "--resplit-seed",
        type=int,
        default=20261203,
        metavar="SEED",
        help="重切分的基础种子（默认 20261203）：每个重切分用 sha256 派生确定性子种子，同输入永远得到同一重切分集合",
    )
    parser.add_argument(
        "--export-data-lineage",
        type=str,
        default=None,
        metavar="FILE",
        help="导出数据处理血缘 JSON（smelt-isr/data-lineage/v1：raw→split→清洗→有效训练集→统计基线/模型训练的节点与边）",
    )
    parser.add_argument(
        "--export-data-lineage-dot",
        type=str,
        default=None,
        metavar="FILE",
        help="血缘 GraphViz DOT 导出（配合 dot -Tpng 渲染）",
    )
    parser.add_argument(
        "--export-data-lineage-mermaid",
        type=str,
        default=None,
        metavar="FILE",
        help="血缘 Mermaid 导出（Markdown/GitHub 可直接渲染）",
    )
    parser.add_argument(
        "--clean-train-against-test",
        action="store_true",
        help="允许训练集去重/共享块清洗读取 test 内容（默认禁止）：默认只对照 val 与更早 train 群组，test 保持尘封，train/test 重复留到解封时由泄露门拦截；显式开启会让训练样本集合依赖 test，该事实写入 config.json 并参与受控协议核对",
    )
    parser.add_argument(
        "--drop-train-corrupt-groups",
        action="store_true",
        help="训练集标签噪声清洗（需要 --group-separator）：只从 train 中整组剔除包含非法 UTF-8 或 NUL 字节的群组，被剔除的字节不进入训练窗口、n-gram/参考基线或分布审计；val/test 的字节与切分位置完全不变。用于实际清洗标签噪声，而不只是拒绝或告警",
    )
    parser.add_argument(
        "--drop-train-corrupt-bytes",
        action="store_true",
        help="训练集标签噪声清洗（无 --group-separator 的连续字节流）：只从 train 中剔除非法 UTF-8 与 NUL 字节本身，被剔除的字节不进入训练窗口、n-gram/参考基线或分布审计；val/test 的字节与切分位置完全不变。有群组边界时请改用 --drop-train-corrupt-groups 以保持群组完整",
    )
    parser.add_argument(
        "--drop-train-degenerate-groups",
        action="store_true",
        help=f"训练集异常值清洗（需要 --group-separator）：只从 train 中整组剔除低信息/退化群组（长度 >= {_AUDIT_DEGENERATE_GROUP_MIN_BYTES}B 且单一字节占比 >= {_AUDIT_DEGENERATE_GROUP_TOP_SHARE}），如填充/重复字符污染；val/test 的字节与切分位置完全不变",
    )
    parser.add_argument(
        "--drop-train-degenerate-runs",
        action="store_true",
        help=f"训练集异常值清洗（无 --group-separator 的连续字节流）：只从 train 中剔除长度 >= {_AUDIT_DEGENERATE_RUN_MIN_BYTES}B 的单一字节连续段（填充/重复字符污染），val/test 的字节与切分位置完全不变；有群组边界时请改用 --drop-train-degenerate-groups",
    )
    parser.add_argument(
        "--domain-justification",
        type=str,
        default=None,
        metavar="TEXT",
        help="启用任一训练集清洗开关时必填：说明这些字节在本任务中确实是损坏/噪声（而不是合法字节、结构分隔或低频但有效的标签），并记录清洗规则的选择依据。非法 UTF-8/NUL/重复字节本身不等于标签错误",
    )
    parser.add_argument(
        "--allow-eval-content-for-cleaning",
        action="store_true",
        help="允许用 val 与 test 内容共同决定训练集删除哪些群组/共享块（默认只用 val）。启用测试内容参与数据集构建后，不能再声称「测试集全程未被读取」；该事实与 test 内容访问范围写入 data_audit 与config.json，且清洗规则必须在训练前冻结",
    )
    parser.add_argument(
        "--strict-data-audit",
        action="store_true",
        help="严格数据审计：训练前的 train/val 审计或解封测试集时的审计只要发现越界 token 或任何 UTF-8/NUL 损坏等标签噪声，就拒绝开始训练/拒绝解封测试集（跨 split 重复内容已由默认泄露门拦截）",
    )
    for shift_flag, shift_label in (
        ("--max-byte-shift", "单字节分布 JS"),
        ("--max-bigram-shift", "字节二元组分布 JS"),
        ("--max-conditional-shift", "条件标签分布 JS"),
    ):
        parser.add_argument(
            shift_flag,
            type=float,
            default=None,
            metavar="JS",
            help=f"分布偏移硬门（0~1）：{shift_label} 超过该值时拒绝开始训练/拒绝解封测试集"
            + (
                "；该阈值同时约束 train/val 边界的尾/头块"
                if shift_flag == "--max-byte-shift"
                else ""
            )
            + "；不设置时只警告",
        )
    parser.add_argument(
        "--allow-data-leakage",
        action="store_true",
        help="显式允许跨 split 重复内容继续运行：默认情况下只要审计发现 train/val/test 之间的重复窗口或重复群组（泄露级问题），训练入口和测试集解封都会直接拒绝。仅在你确认这些重复在业务上不是泄露时使用；豁免会记录进 config.json",
    )
    parser.add_argument(
        "--allow-corrupt-test-labels",
        action="store_true",
        help="显式允许在含非法 UTF-8/NUL/越界 token 的测试集上解封评估：测试集不参与清洗，默认拒绝在这种标签噪声上产出最终结论；仅当这些字节确实是目标分布的一部分时使用，豁免会记录进 config.json",
    )
    parser.add_argument(
        "--allow-eval-duplicates",
        action="store_true",
        help="显式允许在 val/test 内部含完全重复群组时继续运行：重复评估样本会虚增有效样本量、让固定窗口 bootstrap 区间偏窄，验证集重复还会放大选型过拟合。默认拒绝训练/拒绝解封测试集；仅当重复确实属于目标分布时使用，豁免会记录进 config.json",
    )
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument(
        "--n-kv-heads",
        type=int,
        default=None,
        help="GQA 的 KV 头数（必须整除 n_heads）；默认等于 n_heads（标准 MHA）。SMELT 论文用 GQA 匹配 KV cache，复现论文口径时可设 n_heads/4",
    )
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--n-experts", type=int, default=8)
    parser.add_argument("--expert-hidden", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--k1", type=int, default=2)
    parser.add_argument("--k2", type=int, default=2)
    parser.add_argument(
        "--loop-depth",
        type=int,
        default=2,
        help="smelt 模式 middle 区域的循环次数 r（论文 3.1 节 r=2；r=1 与 base 未循环基线数值等价，r>2 用于循环深度的剂量-响应消融，须配合 --budget-match 核对等计算量）。仅 smelt 模式可改，其它模式必须保持默认 2",
    )
    parser.add_argument("--balance-coef", type=float, default=0.01)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument(
        "--residual-scaling",
        type=str,
        default="paper",
        choices=sorted(Config.RESIDUAL_SCALINGS),
        help="残差缩放口径：paper（默认）在循环区域内把子层残差更新除以循环次数 r（SMELT 论文 3.1 节，r=2 即 1/2）；global 为历史行为（residual_scale 全局统一作用于循环区域内外）。跨模式对比必须一致，且该口径进入 comparison_protocol",
    )
    parser.add_argument(
        "--budget-match",
        type=str,
        default=None,
        metavar="MODE",
        help="按完整计算图（Attention 执行次数 + MoE 专家assignment + 路由）核对与参考模式的每 token FLOPs 是否匹配，不匹配时拒绝启动并给出建议 k2。例如 --mode A --budget-match smelt。注意仅令 k1*k2≈2*top_k 会漏掉第一阶段成本，不是充分的预算匹配",
    )
    parser.add_argument(
        "--budget-tolerance",
        type=float,
        default=0.1,
        help="--budget-match 的允许相对误差（默认 0.10 = 10%%；论文的预算匹配残差在 FLOPs 上 <4%%，本原型按整数k2 只能取离散值，默认放宽到 10%% 但仍会报告实测比例）",
    )
    parser.add_argument(
        "--paper-cell",
        type=str,
        default=None,
        metavar="SCALE:SPARSITY",
        help="直接用论文 arXiv:2609.01343v1 附录 A 的网格单元初始化模型结构，例如 200M:95（也接受 200M@95）。H、L、专家数、top-8、循环布局、4096 上下文与KV cache 匹配都由预设给出；显式冲突的 --d-model 等参数会被拒绝，避免「看起来按论文配置、实际被改动」。与 --paper-arch 配合选择 base / smelt",
    )
    parser.add_argument(
        "--paper-arch",
        type=str,
        default=None,
        choices=sorted(PAPER_ARCHS),
        help="论文网格的架构臂：base（未循环 MoE 基线）或 smelt（middle 循环两次）。未指定时沿用 --mode（若 --mode 为 base/smelt），否则默认 smelt",
    )
    parser.add_argument(
        "--paper-protocol",
        action="store_true",
        help="套用论文 3.1 节训练协议：WSD 调度、全局 batch 256、稳定期 196075 步、4096 packed context 的文档级 segment attention mask，并在六个分支点（10k/20k/50k/100k/150k/196075）存档。需要 --group-separator 标注文档边界。论文未披露的学习率/warmup/weight decay 沿用命令行或仓库默认值，并被 paper_fidelity 标为 undisclosed",
    )
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default="cosine",
        choices=("cosine", "wsd"),
        help="学习率调度：cosine（历史默认：linear warmup 后余弦退火到 10%%）；wsd（论文 3.1 节的 warmup-stable-decay：warmup 后恒定，--wsd-stable-steps 之后余弦衰减到 --wsd-final-lr-ratio）。WSD 分支实验用 --resume 从分支点检查点续跑，并把 --wsd-stable-steps 设为分支点",
    )
    parser.add_argument(
        "--wsd-stable-steps",
        type=int,
        default=None,
        help="WSD 稳定期结束的绝对步数（从 0 开始计）；默认等于 --steps（即整段训练都处于稳定期，不衰减）。分支实验把它设为分支点",
    )
    parser.add_argument(
        "--wsd-final-lr-ratio",
        type=float,
        default=0.1,
        help="WSD 衰减终点相对峰值学习率的比例（默认 0.1，与历史 cosine 调度的 10%% 终点一致；论文未披露衰减终点，属于 undisclosed 量）",
    )
    parser.add_argument(
        "--save-at-steps",
        type=int,
        nargs="+",
        default=None,
        metavar="STEP",
        help="在这些绝对步数额外保存 step_<STEP>.pt 检查点，供 WSD 的六个余弦衰减分支从同一条稳定期轨迹分叉；--paper-protocol 默认使用论文的 10k/20k/50k/100k/150k/196075",
    )
    parser.add_argument(
        "--document-masks",
        action="store_true",
        help="在 4096 packed context 内使用文档级 segment attention mask（论文 3.1 节）：需要 --group-separator 给出文档边界；注意力只允许同一文档内的 token 互相可见，跨文档的键被屏蔽",
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--grad-checkpoint", action="store_true", help="对 Block 前向启用 activation checkpointing"
    )
    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 编译模型前向")
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument(
        "--eval-bootstrap",
        type=int,
        default=500,
        metavar="N",
        help="最终验证与（唯一一次）测试评估的评估窗口 bootstrap 重采样次数（默认 500，0=关闭）：报告 loss/ppl/token accuracy/macro F1 的 95%% 置信区间，区分方法差异与评估窗口抽样噪声。重采样单位是固定评估窗口（不是 token），使用由数据指纹派生的确定性种子，不扰动训练 RNG",
    )
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="按验证损失早停：连续 N 次周期验证无改善后提前结束训练（0=关闭）；早停状态跨 --resume 从 metrics.jsonl恢复",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.0,
        help="早停判定的最小改善幅度：验证损失需下降超过该值才算改善（默认 0，即任何下降都算）",
    )
    parser.add_argument(
        "--bad-cases",
        type=int,
        default=10,
        help="训练结束后在验证集上输出损失最高的 N 个坏案例（0=关闭）；--evaluate-test 时同一次解封中也输出测试集坏案例",
    )
    parser.add_argument("--skip-efficiency", action="store_true", help="跳过训练结束后的效率测量")
    parser.add_argument(
        "--skip-routing-analysis",
        action="store_true",
        help="跳过训练结束后的 RQ3/RQ4 路由诊断（第二轮与第一轮的专家重合度 / Jaccard、专家负载分布与路由熵、A/B 分支表示相似度）；默认定性诊断在验证集固定窗口、验证集选定模型上执行一次，测试集不参与",
    )
    parser.add_argument(
        "--routing-interventions",
        action="store_true",
        help="在验证集固定窗口上追加 RQ4 的功能干预实验：路由打乱（随机专家）与逐专家屏蔽（输出置零），比较损失上升。负载均匀/熵高本身不能证明专家专门化；该选项额外做 E+2 次验证前向，默认关闭",
    )
    parser.add_argument(
        "--routing-intervention-batches",
        type=int,
        default=None,
        metavar="N",
        help="干预实验使用的验证窗口批数；默认 min(eval_batches, 5)，设为 0 表示与 --eval-batches 相同",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        default=None,
        metavar="RUN_DIR",
        help="不训练，直接对比多个运行目录的指标后退出（含受控变量检查、按种子聚合的 Mean ± Std 与单因子显著性检验）",
    )
    parser.add_argument(
        "--compare-report",
        type=str,
        default=None,
        metavar="FILE",
        help="配合 --compare：把完整对比分析（含 fragility_summary、聚合、检验、功效/等价性与消融检查）写入指定 JSON 文件，而不是只打印到终端。只读入口默认不写文件；显式给出该路径才落盘，便于把结果分析随运行一起归档",
    )
    parser.add_argument(
        "--compare-csv",
        type=str,
        default=None,
        metavar="FILE",
        help="配合 --compare：把对比分析导出为机器可读的 CSV 表格（FILE=对比表：单因子对比/--compare-baseline 直接对比/全因子效应，含 p 值、Holm/BH 校正、效应量及其 CI、Wilcoxon/Cliff's δ 与诊断标记；自动同时写出 FILE.aggregates.csv=各实验单元 Mean±Std 与 95%% CI）。列名只增不改，供绘图与二次分析；只导出已算好的结果，不重算统计量",
    )
    parser.add_argument(
        "--compare-preregistration",
        type=str,
        default=None,
        metavar="FILE",
        help="配合 --compare：把分析集合与训练前冻结的预注册文件逐项核对，包括声明的模式/种子单元是否齐全、每个运行落盘的预注册文件指纹与 study_id 是否一致、数据协议与代码树指纹是否仍是被冻结的版本，以及分析指标/基线/共同步数/等价界是否就是预注册值。发现偏离时以非零状态码退出，避免少传失败臂或事后换指标仍得到「显著」报告",
    )
    parser.add_argument(
        "--bayesian",
        action="store_true",
        help="配合 --compare：在频率派判定（Holm 校正 + TOST）之外并行计算 JZS 贝叶斯补充分析（Cauchy 先验的 BF10、P(H1|D)、P(δ>0|D)、后验均值与 95%% HDI）。默认关闭：贝叶斯因子是证据强度的补充度量，不改变任何显著性/等价性判定；先验尺度是分析者选择，必须随结果一起声明",
    )
    parser.add_argument(
        "--bayesian-prior-scale",
        type=float,
        default=_JZS_DEFAULT_PRIOR_SCALE,
        metavar="R",
        help=f"--bayesian 的 Cauchy 先验尺度 r（默认 {_JZS_DEFAULT_PRIOR_SCALE:.4g}，即「中等」先验 Cauchy(0, 1/√2)）；r≈0.5 偏窄（更倾向零假设）、r≈1 偏宽。改变尺度会改变 BF 数值：正式分析应在训练前把先验尺度写进预注册，而不是看到数据后再挑",
    )
    parser.add_argument(
        "--pcurve",
        action="store_true",
        help="配合 --compare：对可见的统计显著结果（p < 0.05）做 p-curve 分析（右偏/平坦/30%%/90%% 检验），评估证据价值并检测选择性汇报。只对显著 p 值建立分布，不进入 Holm 家族、不改变任何显著性/等价性判定；显著结果不足 4 个时不可判读",
    )
    parser.add_argument(
        "--pcurve-holm",
        action="store_true",
        help="--pcurve 时优先使用 Holm 校正后的 p 值（而非名义 p 值）构建曲线，评估多重比较校正后的证据价值。默认关闭：用名义 p 值，与大多数 p-curve 实践一致",
    )
    parser.add_argument(
        "--trajectory",
        action="store_true",
        help="配合 --compare：轨迹效应量分析——按验证点逐步重估各对比的效应量与显著性区间，检查效应方向是否随训练进程漂移。默认关闭：描述性证据，不改变 Holm/TOST/多重校正的任何判定",
    )
    parser.add_argument(
        "--trajectory-alpha",
        type=float,
        default=None,
        metavar="REL",
        help="配合 --trajectory：轨迹效应量分析的显著性阈值（默认 0.05；区间端点 p < 0.05 表示该步效应显著）。与 --trajectory 二选一即可启用分析；两者同时显式给出时拒绝",
    )
    parser.add_argument(
        "--meta-analysis",
        action="store_true",
        help="配合 --compare：把本轮各对比的效应量与标准误做随机效应元分析（DerSimonian-Laird），给出汇总效应、异质性（τ²/I²/Cochran Q）与预测区间，量化不同套件之间的效应异质性。默认关闭：汇总只回答「跨套件是否一致」，不修复系统性偏差，且套件数少时 τ²/I² 只作描述性证据",
    )
    parser.add_argument(
        "--time-to-quality",
        type=float,
        default=None,
        metavar="VALUE",
        help="配合 --compare：收敛里程碑（首达步）分析的质量目标（--compare-metric 的绝对目标值，如 loss 目标）。逐运行记录首次达到目标的训练步数（验证点之间线性插值），写入行级派生指标 steps_to_quality_target（越低越好），可直接作为 --compare-metric 走聚合/显著性/TOST 管线；预算内未达标是删失（不赋值最后一步），报告同时给出达标比例与差分删失警告。目标必须事先声明（预注册 time_to_quality 块），看到曲线后再挑目标属于 post-hoc target shopping",
    )
    parser.add_argument(
        "--time-to-quality-rel-unigram",
        type=float,
        default=None,
        metavar="REL",
        help="配合 --compare：以各运行存档的 unigram 参考为锚的相对目标（REL 落在 (0,1)，如 0.2 = 改进掉参考的 20%%；loss 类指标目标 = unigram×(1−REL)）。与 --time-to-quality 互斥；各运行参考不一致时折算出的目标不同，步数只在目标一致的运行之间比较并在报告显式声明",
    )
    parser.add_argument(
        "--time-to-quality-metric",
        type=str,
        default=None,
        metavar="METRIC",
        help="时间-质量目标声明在哪个指标上（默认跟随 --compare-metric；--compare-metric 已是 steps_to_quality_target 时必须显式给出底层指标）。目标指标与判定指标可以不同：如判定走 steps_to_quality_target 的统计管线，目标声明在 val_loss 上",
    )
    parser.add_argument(
        "--blind-analysis",
        type=str,
        default=None,
        metavar="MAPPING.json",
        help="配合 --compare：用盲分析映射把参与对比的运行匿名化（run_001… 与哈希化模式名）后再做统计，阻断分析期偏好（事后换指标/放宽等价界/挑基线）。映射文件由 blind_analysis_plan 生成，完整性摘要被改动即拒绝；不允许部分盲（映射外的运行直接报错）",
    )
    parser.add_argument(
        "--unblind-with",
        type=str,
        default=None,
        metavar="MAPPING.json",
        help="不训练：向盲分析映射追加一条解盲记录（时间戳、操作者、结论说明），用于结论定稿后的留痕。解盲记录只追加不覆盖，分配关系的完整性校验仍然有效；重复解盲允许但每次都留痕",
    )
    parser.add_argument(
        "--unblind-analyst",
        type=str,
        default=None,
        metavar="NAME",
        help="配合 --unblind-with：记录本次解盲的操作者",
    )
    parser.add_argument(
        "--unblind-conclusion",
        type=str,
        default=None,
        metavar="TEXT",
        help="配合 --unblind-with：记录本次解盲所对应的结论说明（引用盲分析阶段的统计量，不重新挑选口径）",
    )
    parser.add_argument(
        "--sequential-testing",
        action="store_true",
        help="配合 --compare：若分析期间曾反复查看中间结果（每加一个种子就看一次），按查看次数做 α 花费校正（union bound，K 次查看下 FWER ≤ α），给出「未校正时显著、校正后不显著」的对比清单。默认关闭：只做过一次最终查看时不需要此校正",
    )
    parser.add_argument(
        "--sequential-looks",
        type=int,
        default=None,
        metavar="K",
        help="配合 --sequential-testing：最终分析前查看过中间结果的次数 K（缺省取对比中出现过的不同种子数，即「每加一个种子查看一次」的保守假设）。K 越大校正越严",
    )
    parser.add_argument(
        "--sequential-boundary",
        type=str,
        default="obrien_fleming",
        choices=("obrien_fleming", "pocock"),
        help="配合 --sequential-testing：群体序贯边界的形状（默认 obrien_fleming：早期查看保守、末期宽松；pocock：各次查看同宽）。两种形状都经 union bound 标定，保证 K 次查看下 FWER ≤ α",
    )
    parser.add_argument(
        "--negative-controls",
        action="store_true",
        help="配合 --compare：负对照校验——把判定指标在实验单元之间随机重排得到「无真实差异」时的零分布，并逐对比核对参数检验与配对置换检验的显著性是否一致。默认关闭；不一致说明结论依赖小样本正态近似",
    )
    parser.add_argument(
        "--negative-control-permutations",
        type=int,
        default=1000,
        metavar="B",
        help="配合 --negative-controls：标签置换的重分次数 B（默认 1000；p 值分辨率 1/(B+1)）",
    )
    parser.add_argument(
        "--multiverse-analysis",
        action="store_true",
        help="配合 --compare：多重宇宙分析（specification curve）——枚举「同样可辩护、但未被预注册锁定」的分析口径（判定指标轴 + 稳健估计量轴：均值/20%% 截尾均值/中位数），报告效应与显著性在规范之间的分布，并核对预注册主口径是典型值还是规范分布里的有利离群值。默认关闭：这是描述性稳健性展示，不进入 Holm 家族、不改变显著性/等价性判定；规范之间共享同一批种子，份额不是独立证据个数",
    )
    parser.add_argument(
        "--multiverse-trim",
        type=float,
        default=0.2,
        metavar="TRIM",
        help="配合 --multiverse-analysis：估计量轴对称截尾均值的截尾比例（默认 0.2；(0, 0.475]）。截尾估计量对 1~2 个极端种子稳健，是主均值口径的稳健性对照；小种子数（n=3~4）下截尾数为 0，会退化为主均值",
    )
    parser.add_argument(
        "--multiverse-bootstrap",
        type=int,
        default=2000,
        metavar="B",
        help="配合 --multiverse-analysis：估计量轴配对 bootstrap 区间的重分次数 B（默认 2000；0 = 关闭区间，只报点估计）。重采样单位是种子对，随机种子由对比标签确定性派生，同输入永远得到同一区间",
    )
    parser.add_argument(
        "--seed-stability",
        action="store_true",
        help="配合 --compare：种子抽样稳定性诊断——把每个对比的逐种子配对差值做全部平衡对半切分（穷举、去重互补对），统计两个半研究在方向与显著性上互相矛盾的比例，并给出下一个种子的 t 预测区间与方向翻转概率。回答「换一批同样大小的种子，结论还会一样吗」；leave-one-out 只覆盖「删种子」，不覆盖「换种子」。默认关闭：描述性证据，不改变 Holm/TOST/多重校正的任何判定",
    )
    parser.add_argument(
        "--seed-stability-min-seeds",
        type=int,
        default=4,
        metavar="N",
        help="配合 --seed-stability：参与对半切分的最少配对差值数（默认 4；平衡切分要求每个半研究至少 2 个观测）",
    )
    parser.add_argument(
        "--seed-stability-max-splits",
        type=int,
        default=100000,
        metavar="K",
        help="配合 --seed-stability：切分份数上限（默认 100000）；种子数 ≤16 时穷举全部切分，超出该上限的对比退化为确定性随机抽样并披露 method=sampled",
    )
    parser.add_argument(
        "--bootstrap-diagnostics",
        action="store_true",
        help="配合 --compare：重分充分性诊断——对每个对比的配对差值均值做 R 次独立重分的百分位 bootstrap，量化区间边界的蒙特卡洛误差（相对区间宽度），超过目标（5%%）时按 1/√B 标度给出建议的 B。报告里的 bootstrap/置换区间从此有了「边界已稳定」的证据。默认关闭：只量化重分噪声，不代表统计误差，不改变任何判定",
    )
    parser.add_argument(
        "--bootstrap-diagnostics-b",
        type=int,
        default=2000,
        metavar="B",
        help="配合 --bootstrap-diagnostics：诊断所用重分次数 B（默认 2000；与被诊断的区间实际使用的 B 保持一致，0 = 显式关闭诊断）",
    )
    parser.add_argument(
        "--bootstrap-diagnostics-replicates",
        type=int,
        default=4,
        metavar="R",
        help="配合 --bootstrap-diagnostics：独立重分复制次数 R（默认 4；至少 2 才能估计 MC 标准误，最多 64）",
    )
    parser.add_argument(
        "--effect-size-calibration",
        action="store_true",
        help="配合 --compare：效应量解释阈值的领域校准——把 Cohen 的 small/medium/large 通用阈值（行为科学经验值）与本领域（当前 + 可选历史对比报告的 Hedges g 分布）并排对照，报告通用阈值落在领域分布的分位位置与逐对比的领域内分位数。默认关闭：描述性校准，不改变 Holm/TOST 判定；没有历史报告时退回样本内校准并显式声明",
    )
    parser.add_argument(
        "--effect-size-calibration-from",
        type=str,
        default=None,
        nargs="+",
        metavar="FILE",
        help="配合 --effect-size-calibration：历史 comparison_analysis.json 路径列表，其 hedges_g 条目（单因子/基线/全因子）构成领域基准；推荐提供，样本内校准只能描述本批对比的相对大小。文件损坏会记录并跳过，不中断分析",
    )
    parser.add_argument(
        "--curve-phenotype",
        action="store_true",
        help="配合 --compare：收敛表型聚类——把各运行逐周期验证的损失曲线重采样到公共进度网格，按形状（逐曲线 z 归一化，剔除绝对水平差异）计算 DTW 距离并做平均连接层次聚类，报告典型收敛模式（早降/晚降/渐进/振荡）、每表型的代表中位数轨迹与逐臂构成。默认关闭：描述性稳健性展示，不进入 Holm 家族、不改变任何显著性/等价性判定；同臂种子散落在不同表型时提示 final/共同步数差异可能混入收敛时机差异",
    )
    parser.add_argument(
        "--curve-phenotype-threshold",
        type=float,
        default=0.5,
        metavar="FRACTION",
        help="配合 --curve-phenotype：层次聚类的切割高度占最大合并高度的比例（默认 0.5；(0, 1]）。调大得到更少更大的表型簇，调小得到更细的划分",
    )
    parser.add_argument(
        "--curve-phenotype-grid",
        type=int,
        default=64,
        metavar="N",
        help="配合 --curve-phenotype：公共进度网格的点数（默认 64；[8, 512]）。网格越细 DTW 越敏感于局部形态，计算量也越大",
    )
    parser.add_argument(
        "--curve-phenotype-band",
        type=float,
        default=0.1,
        metavar="FRACTION",
        help="配合 --curve-phenotype：DTW 的 Sakoe-Chiba 带宽占网格比例（默认 0.1；(0, 0.5]）。带宽限制对齐步的最大偏移，防止过早在噪声上强行对齐",
    )
    parser.add_argument(
        "--type-sm-error",
        action="store_true",
        help="配合 --compare：Type S/M 错误分析（Gelman & Carlin 2014）——量化「显著结论」在显著性过滤下的可信度：Type S = 显著结果方向出错的概率，Type M（夸大因子）= 显著结果幅度平均被推高的倍数。与功效/MDE（检出视角）互补，回答「报告显著时方向与幅度有多可信」。默认关闭：描述性设计诊断，不改变显著性/等价性判定；设计效应优先取预注册最小效应，其次 --type-sm-effect，最后回退观测 delta（plug-in，下界口径）",
    )
    parser.add_argument(
        "--type-sm-effect",
        type=float,
        default=None,
        metavar="REL",
        help="配合 --type-sm-error：设计状态的「真实效应」按基线均值的该相对比例给定（如 0.02 = 2%%），优先级低于预注册最小效应、高于观测 delta 回退；用于在缺预注册声明时显式声明一个可辩护的效应尺度，而不是默认用已被显著性选择污染的观测 delta",
    )
    parser.add_argument(
        "--conclusion-cards",
        nargs="?",
        const="conclusions",
        default=None,
        metavar="DIR",
        help="配合 --compare：把每个单因子/基线对比的既有判定（Holm 显著性、TOST 等价性、脆弱性、功效、效率权衡、可选贝叶斯因子）合成机器可读的结论卡片，写 <DIR>/<rq>_<baseline>__to__<variant>.json 与同名 .md，外加 index.json 汇总裁决分布（默认 DIR=conclusions）。卡片只重组已算好的字段，verdict 供排序归档，不替代人工审阅",
    )
    parser.add_argument(
        "--export-repro-package",
        nargs="+",
        default=None,
        metavar="RUN_DIR",
        help="不训练：把一个或多个运行目录的证据链（config/metrics/environment/comparison_analysis/routing、源码树内容指纹、git archive、依赖清单与复现命令样本）打包成自包含归档，供长期保存与跨机器复核；只读，不修改运行目录。配合 --repro-package-format 与 --repro-package-out",
    )
    parser.add_argument(
        "--repro-package-format",
        type=str,
        default="zip",
        choices=("zip", "tar.gz"),
        help="--export-repro-package 的归档格式（默认 zip）",
    )
    parser.add_argument(
        "--repro-package-out",
        type=str,
        default="reproducibility_package",
        metavar="DIR",
        help="--export-repro-package 的输出目录（默认 ./reproducibility_package，归档文件 reproducibility_package.zip / .tar.gz 写在其中）",
    )
    parser.add_argument(
        "--allow-preregistration-coverage-deviation",
        action="store_true",
        help="配合 --compare-preregistration：显式承认分析集合与预注册存在偏离，仍写出报告并在报告中标记 override。默认偏离即失败；该开关只用于记录探索性分析，不能把偏离后的结果称为确证结论",
    )
    parser.add_argument(
        "--write-manifest",
        type=str,
        default=None,
        metavar="RUN_DIR",
        help="不训练：为运行/归档目录生成 artifact_manifest.json（逐文件 SHA-256、大小、符号链接目标，外加生成时的代码与解释器版本）。必须在所有训练/评估进程结束后执行，清单才代表最终归档内容；--verify-manifest 可逐项复核",
    )
    parser.add_argument(
        "--verify-manifest",
        type=str,
        default=None,
        metavar="RUN_DIR",
        help="不训练：复核目录内的 artifact_manifest.json，报告缺失、大小/SHA-256 不符、类型变化与清单外新增文件；完整性失败时以非零状态码退出",
    )
    parser.add_argument(
        "--verify-manifest-strict",
        action="store_true",
        help="与 --verify-manifest 配合：清单之外的任何新增文件也算失败（严格归档逐字一致）；默认只报告untracked，不把后续追加的日志误判为损坏",
    )
    parser.add_argument(
        "--check-environment",
        type=str,
        default=None,
        metavar="RUN_DIR_OR_JSON",
        help="不训练：把当前环境与运行目录的 environment.json（或 config.json 中的环境快照）逐项比较，environment_id 不一致时以非零状态码退出。用于重跑/续跑/换机器前确认关键依赖、编译选项、设备与确定性开关相同；默认只要求关键环境一致，--check-environment-strict 还要求完整包清单一致",
    )
    parser.add_argument(
        "--check-environment-strict",
        action="store_true",
        help="与 --check-environment 配合：完整包清单（含与数值无关的包）也必须逐项一致，任何新增/删除/版本变化都判失败",
    )
    parser.add_argument(
        "--print-source-fingerprint",
        action="store_true",
        help="不训练：打印当前完整运行时代码指纹（experiment.py + exp/ + selfcheck/ 的逐文件 SHA-256 与规范化 source_tree_sha256）。用于冻结/预注册前记录代码身份，以及把源码复制到其它目录后确认指纹不变",
    )
    parser.add_argument(
        "--check-source",
        type=str,
        default=None,
        metavar="RUN_DIR_OR_JSON",
        help="不训练：只读核对当前源码树与运行记录中的 source_tree_sha256 是否一致，并列出修改/新增/删除的源文件；不一致时以非零状态码退出。用于重跑/续跑/归档核对「运行代码是否仍是 experiment.py + exp/ + selfcheck/ 的那一份」，旧运行缺少源码树指纹时判为无法核对",
    )
    parser.add_argument(
        "--expect-manifest-sha256",
        type=str,
        default=None,
        metavar="HEX",
        help="与 --verify-manifest 配合：要求清单自身的 SHA-256等于外部归档记录中的值（64 位十六进制）。只校验清单内文件不足以防清单被整体替换；把 --write-manifest打印的指纹写入 DOI/归档记录后，用本参数才能验证「被校验的清单就是被记录的那一份」",
    )
    parser.add_argument(
        "--audit-run",
        type=str,
        default=None,
        metavar="RUN_DIR",
        help="不训练：对已完成的运行目录做只读复现审计，核对 config.json、environment.json、metrics.jsonl、test 封条/账本、sanity 重复运行与 artifact_manifest 之间的身份是否互相一致；发现不一致时以非零状态码退出。用于归档前确认「这些文件确实属于同一次运行」",
    )
    parser.add_argument(
        "--audit-report",
        type=str,
        default=None,
        metavar="FILE",
        help="配合 --audit-run：把完整审计报告写入指定 JSON 文件（默认只打印）；建议写在运行目录之外，或在归档前重新生成 artifact_manifest",
    )
    parser.add_argument(
        "--audit-source",
        type=str,
        default=None,
        metavar="FILE_OR_DIR",
        help="配合 --audit-run：文件时核对 SHA-256 是否等于 script_sha256；目录时按 experiment.py + exp/ + selfcheck/ 重算源码树指纹并核对 source_tree_sha256（防止源码包与结果不匹配）",
    )
    parser.add_argument(
        "--audit-data",
        type=str,
        default=None,
        metavar="FILE",
        help="配合 --audit-run：核对归档语料的 SHA-256 是否等于 config.data.sha256",
    )
    parser.add_argument(
        "--audit-preregistration",
        type=str,
        default=None,
        metavar="FILE",
        help="配合 --audit-run：核对预注册文件的 SHA-256 与关键字段是否仍与运行记录一致（发现运行后编辑预注册）",
    )
    parser.add_argument(
        "--audit-strict",
        action="store_true",
        help="配合 --audit-run：把可复现性证据不足的警告也判为失败（未固定 PYTHONHASHSEED、未启用确定性算子、git 工作区脏、缺少 artifact_manifest 等），用于正式归档前的硬门",
    )
    parser.add_argument(
        "--compare-factors",
        type=str,
        default=",".join(DEFAULT_COMPARISON_FACTORS),
        help="对比时允许跨运行不同的实验因子（逗号分隔）；其余协议项（优化器/学习率/训练步数/数据增强/数据指纹等）必须完全一致，否则报警。默认: "
        + ",".join(DEFAULT_COMPARISON_FACTORS),
    )


def _MAIN_part_001():
    global \
        actual_manifest_sha, \
        alpha, \
        applied_fields, \
        args, \
        audit_error, \
        audit_report, \
        cards_report, \
        current_manifest, \
        data_manifest_mode, \
        environment_error, \
        error, \
        expected_manifest_sha, \
        group_separator_bytes, \
        hashseed_error, \
        lr, \
        manifest_dataset, \
        manifest_error, \
        manifest_group_separator, \
        manifest_path, \
        manifest_payload, \
        manifest_report, \
        manifest_written, \
        matches_expected, \
        missing_pilot, \
        omitted_modes, \
        order_seed_message, \
        parsed_factors, \
        pilot_conflicts, \
        prereg_power, \
        preregistration_error, \
        preregistration_payload, \
        preregistration_sha256, \
        recorded_manifest, \
        repro_archive, \
        report, \
        report_path, \
        seed, \
        seed_message, \
        source_error, \
        source_report, \
        suite_error, \
        tuning_labels
    parser.add_argument(
        "--compare-baseline",
        type=str,
        default=None,
        metavar="MODE",
        help="以指定模式作为基线，在统计报告中给出其余实验单元相对基线的差值（如 smelt 或 local_base）；同时核对基线是否真的强于无上下文 unigram 参考与调优好的 n-gram（稻草人守卫：战胜弱基线不能证明复杂模型的收益）",
    )
    parser.add_argument(
        "--compare-metric",
        type=str,
        default="val_loss",
        help="显著性检验使用的指标（默认 val_loss）；val_loss 来自验证集选中的 checkpoint，跨运行比较有选型偏差，建议同时/改用 val_loss_at_common_step（共同训练步数处的即时验证损失，不经过选型）、val_loss_curve_mean_to_common_step（共同窗口内的时均验证损失，用于 RQ1 收敛速度）或 val_loss_at_matched_flops（等训练计算量）；只允许 val 口径指标（测试集尘封协议：test 指标不参与跨运行对比与选择，只在单个运行的最终评估中出现）；可选: "
        + ", ".join(COMPARISON_METRIC_KEYS),
    )
    parser.add_argument(
        "--common-step",
        type=float,
        default=None,
        metavar="STEP",
        help="预注册的共同训练步数，用于 <metric>_at_common_step 派生指标。默认取各运行最后一个周期验证步的最小值，该步由观察到的端点决定（早停/不等步数时与结果相关），不是选型无关口径；正式对比应在训练前固定该步",
    )
    parser.add_argument(
        "--eval-bootstrap-block",
        type=int,
        default=1,
        metavar="N",
        help="评估窗口 bootstrap 的重采样单位：1=逐窗口 i.i.d.（默认，可能低估序列相关的不确定性）；N>1 时使用长度为 N 的循环移动块 bootstrap（连续窗口成块重采样，部分吸收局部自相关）。按文档/来源做 cluster bootstrap 仍是更合适的选择；本选项只缓解窗口级近似",
    )
    parser.add_argument(
        "--equivalence-margin",
        type=float,
        default=_DEFAULT_EQUIVALENCE_MARGIN,
        metavar="REL",
        help=f"等价性检验（TOST）的等价界，相对基线均值的比例（默认 {_DEFAULT_EQUIVALENCE_MARGIN:g}，即 1%%）：「不显著」只能说明未发现差异，不等于无差异；报告在预先声明的等价界内给出 TOST 判定，以及 80%% 功效下的最小可检出效应（MDE）与所需种子数，避免把功效不足误读成方法等价。若要把等价性作为研究主张，必须在预注册 power 中设 plan_equivalence=true 并在顶层或 power 块声明该界（两处都有时顶层优先），设计预检会同时检查 TOST 功效；命令行默认值不能代替声明",
    )
    parser.add_argument(
        "--plan-design",
        action="store_true",
        help="不训练：按 --seeds/--suite-modes/--suite-ablation 只生成并打印 design_plan.json（运行清单、随机化区组顺序、先验功效、解析 token 预算），供冻结/预注册前检查设计是否可执行；正式运行时同一份计划由子进程逐项核对",
    )
    parser.add_argument(
        "--design-readiness",
        action="store_true",
        help="不训练：只读聚合设计就绪度预检（hypothesis/preregistration/data/statistical_design/compute_budget/pilot_calibration/source_and_environment 七道门），每道门复用训练入口的同一批检查函数，给出 pass/warn/fail 与建议动作；fail 表示按当前参数启动会被既有硬门拒绝，以非零状态码退出。设计计划写入临时目录核对，不在运行目录留下文件",
    )
    parser.add_argument(
        "--readiness-report",
        type=str,
        default=None,
        metavar="FILE",
        help="配合 --design-readiness：把完整就绪度报告写入指定 JSON 文件（默认只打印），可作为「开跑前已就绪」的证据随设计材料归档",
    )
    parser.add_argument(
        "--design-pilot-runs",
        nargs="+",
        default=None,
        metavar="RUN",
        help="试点/先前运行目录（必须包含失败目录）：从相同 seed 的配对差值估计实际种子间 sd，并按处理单元估计脱落率，与预注册 power 的 expected_seed_sd_relative / expected_attrition_rate 对照。观测值更大时设计计划按观测值强制重算功效并写入 pilot_evidence；仍不足则在第一个子进程前拒绝。需配合 --preregistration 与 --seeds/--plan-design",
    )
    parser.add_argument(
        "--design-simulate",
        type=int,
        default=0,
        metavar="N",
        help="设计阶段蒙特卡洛验证的模拟次数（0=关闭，默认）：以预注册 power 的声明先验（配对差值 sd、最小效应、脱落率）模拟完整 Holm step-down 决策与随机脱落（Binomial），估计经验功效、零假设 FWER 与经验 MDE，写入 design_plan.json 的 design_simulation 块并被 plan_id 冻结。经验功效明显低于解析值或 FWER 超出 alpha 时在计划里写警告，供冻结前调查；解析 adequate 仍是启动判定口径。需配合 --preregistration 的 power 块",
    )
    parser.add_argument(
        "--design-simulation-seed",
        type=int,
        default=0,
        metavar="SEED",
        help="配合 --design-simulate：模拟的 RNG 种子（默认 0）。同一设计必须用同一种子才能复现模拟结果；换种子 = 换设计计划指纹",
    )
    parser.add_argument(
        "--budget-planning-overhead",
        type=float,
        default=1.5,
        metavar="FACTOR",
        help="预算协商的规划余量系数（默认 1.5，范围 [1.0, 20.0]）：墙钟估计只含前向+反向，规划按申报小时 / FACTOR 折算有效预算，余量覆盖评估、优化器更新、checkpoint I/O 与排队。进入 design_plan.json 的 budget_design 块并被 plan_id 冻结；有试点全流程计时时应传入更贴近实测的值",
    )
    parser.add_argument(
        "--design-history-append",
        type=str,
        default=None,
        metavar="FILE",
        help="不训练：向设计沿革账本（只追加 JSONL，SHA-256 哈希链）追加一条设计事件记录，需配合 --design-history-event。把「试点校准 → 设计修订 → 新预注册」的血缘变成机器可核对的链条，替代人工共同归档；每次追加前先核对已有链条，断链即拒绝追加",
    )
    parser.add_argument(
        "--design-history-event",
        type=str,
        default=None,
        choices=_DESIGN_HISTORY_EVENTS,
        metavar="EVENT",
        help="配合 --design-history-append：设计事件类型（plan_frozen=设计计划冻结 / pilot_evidence=试点证据归档 / preregistration_frozen=预注册冻结 / design_revised=试点后修订（note 必须写明原因） / analysis_locked=分析口径锁定 / note=备注）；被引用文件的 SHA-256 写进记录，之后被原地改写会在核对时暴露",
    )
    parser.add_argument(
        "--design-history-note",
        type=str,
        default=None,
        metavar="TEXT",
        help="配合 --design-history-append：本次事件的说明（如修订原因、依据的证据）",
    )
    parser.add_argument(
        "--design-history-ref",
        nargs="+",
        default=None,
        metavar="FILE",
        help="配合 --design-history-append：参与本次事件的文件（设计计划、预注册、试点证据、报告等），逐个记录 SHA-256；核对时文件被改写即判失败",
    )
    parser.add_argument(
        "--check-design-history",
        type=str,
        default=None,
        metavar="FILE",
        help="不训练：核对设计沿革账本（哈希链 + 引用文件指纹），发现记录被删改/插入/重排或冻结文件被原地改写时以非零状态码退出；用于归档前与开跑前确认设计血缘完整",
    )
    parser.add_argument(
        "--record-peek",
        type=str,
        default=None,
        metavar="FILE",
        help="不训练：向查看账本（只追加 JSONL，SHA-256 哈希链）追加一条「查看过中间结果」的记录，需配合 --peek-note。多种子套件每加一个种子看过一次对比就记一条；最终分析时 --sequential-testing --peek-ledger 从账本取实际查看次数 K，替代自报",
    )
    parser.add_argument(
        "--peek-note",
        type=str,
        default=None,
        metavar="TEXT",
        help="配合 --record-peek：本次查看了什么（如「seed 45 完成后看了 A vs smelt 对比」）",
    )
    parser.add_argument(
        "--peek-ledger",
        type=str,
        default=None,
        metavar="FILE",
        help="配合 --sequential-testing：从查看账本读取实际查看次数 K（账本缺失/为空/断链即报错），替代 --sequential-looks 的自报数字；两者互斥",
    )
    parser.add_argument(
        "--check-seed-set",
        nargs="+",
        default=None,
        metavar="RUN_DIR",
        help="不训练：把运行目录里实际出现的 (mode, seed) 与 --preregistration 的种子集合逐单元核对，需配合 --preregistration。预注册之外新出现的种子单元即失败（「加种子必须换新预注册」的机械执行）；同时报告未跑单元、伪重复（同单元多目录）与无法解析的目录（按脱落处理）",
    )
    parser.add_argument(
        "--allow-seed-addition",
        action="store_true",
        help="配合 --check-seed-set：显式承认存在预注册之外的种子单元，仍输出报告并把豁免写进报告（探索性分析用；确证结论必须换新预注册重新冻结）",
    )
    parser.add_argument(
        "--write-data-plan",
        type=str,
        default=None,
        metavar="FILE",
        help="不训练：用与训练入口完全相同的数据管线从当前语料生成 data_plan.json（语料/切分/清洗指纹、split 边界与隔离记录），并打印可直接粘进预注册的 data 块与 metadata.data_plan_id。用于冻结预注册前固定数据协议；同一冻结路径拒绝被不同内容的计划覆盖",
    )
    parser.add_argument(
        "--gen-preregistration",
        type=str,
        default=None,
        metavar="FILE",
        help="不训练：从当前 git HEAD 与 --data 语料自动生成预注册 JSON 模板，填入 frozen_commit、data.sha256 与 source_tree_sha256；其余字段给出可辩护默认值，研究者需按实际研究替换占位符后再冻结。全零占位符会被 schema 拒绝，生成后必须把 frozen_commit 替换为实际提交、data.sha256 替换为实际语料指纹。需配合 --data",
    )
    parser.add_argument(
        "--check-data-plan",
        type=str,
        default=None,
        metavar="PLAN_FILE",
        help="不训练：把冻结的 data_plan.json 与 --preregistration 声明的 data 块、以及当前语料/命令行口径三方逐项核对（内容与 plan_id 一致性、训练入口同一数据核对口径）；不一致时以非零状态码退出。需配合 --preregistration 与 --data",
    )
    parser.add_argument(
        "--data-plan",
        type=str,
        default=None,
        metavar="FILE",
        help="训练时的数据计划核对伴侣（需配合 --preregistration）：开跑前核对冻结的 data_plan.json 完整性（内容与 plan_id 一致）、预注册 metadata.data_plan_id 声明与 data 块是否与计划一致；预注册声明了 data_plan_id 而未提供该参数时拒绝训练。核对结果随 config.json 的 preregistration 记录落盘",
    )
    parser.add_argument(
        "--write-data-manifest",
        type=str,
        default=None,
        metavar="FILE",
        help="不训练：用与训练入口完全相同的数据管线从当前语料生成 data_manifest.json（smelt-isr/data-manifest/v1：逐 split 字节边界/内容指纹/窗口数、清洗规则、有效训练集指纹与剔除区间），并打印 manifest_id。用于预注册/归档前把「数据是哪一段字节」冻结成可核对的清单；同一冻结路径拒绝被不同内容的清单覆盖",
    )
    parser.add_argument(
        "--data-manifest",
        type=str,
        default=None,
        metavar="FILE",
        help="不训练：把冻结的 data_manifest.json 与当前 --data 语料逐项核对（语料/切分边界/切分指纹/窗口数/清洗规则/有效训练集），不一致时以非零状态码退出；清单内容与其 manifest_id 不一致时拒绝核对。归档复核时与 --audit-data 互补：后者核对归档语料是否是原语料，本参数核对切分事实是否被替换",
    )
    parser.add_argument(
        "--plan-evaluation-windows",
        action="store_true",
        help="不训练：只读评估窗口功效规划（用与训练入口完全相同的数据管线取实际 val 切分）：按 AR(1) 有效样本量模型（与分析层事后校正同一实现）由目标 CI 半宽反解达标所需的最少评估窗口数并换算 --eval-batches，同时披露目标在该切分上是否可达；输出可直接粘进预注册 data.evaluation_design 的块，训练入口会重算规划并核对实际窗口数不少于所需。需配合 --data 与 --eval-design-* 三个声明输入",
    )
    parser.add_argument(
        "--eval-design-target-ci-width",
        type=float,
        default=None,
        metavar="REL",
        help="配合 --plan-evaluation-windows：目标 CI 半宽（相对口径，如 0.01 = 相对窗口统计量均值的 1%%），与 --hypothesis-min-effect / --equivalence-margin 同一单位",
    )
    parser.add_argument(
        "--eval-design-pilot-sd-relative",
        type=float,
        default=None,
        metavar="REL",
        help="配合 --plan-evaluation-windows：试点估计的逐窗口统计量相对 sd（eval_windows.json 逐窗口损失或跨运行窗口配对差值）；相对同一均值，与目标宽度同口径",
    )
    parser.add_argument(
        "--eval-design-pilot-lag1",
        type=float,
        default=None,
        metavar="RHO",
        help="配合 --plan-evaluation-windows：试点估计的窗口序列 lag-1 自相关 ρ̂1（[-1, 1]）；设计层对任何 0<ρ̂1<1 都按 AR(1) 有效窗口模型折算并披露实际膨胀因子 √(n/n_eff)（只放宽不收窄），ρ̂1<0.3 仅是分析层的提示阈值（低于阈值时实测差异仍披露膨胀因子、只记警告备查）；实测 ρ̂1 高于试点假设时由最终评估后的 evaluation_design_audit.json 显式披露",
    )
    parser.add_argument(
        "--eval-design-confidence",
        type=float,
        default=0.95,
        metavar="P",
        help="配合 --plan-evaluation-windows：设计承诺的置信水平（默认 0.95）；必须与分析阶段使用的置信水平一致",
    )
    parser.add_argument(
        "--eval-design-min-effective-windows",
        type=float,
        default=3.0,
        metavar="N",
        help="配合 --plan-evaluation-windows：设计允许的最小有效窗口数（默认 3，与分析层「有效窗口 < 3 不给 p 值」的纪律一致）",
    )
    parser.add_argument(
        "--eval-design-pilot-source",
        type=str,
        default=None,
        metavar="TEXT",
        help="配合 --plan-evaluation-windows：试点统计量的来源说明（如「runs/pilot_smelt/eval_windows.json, 3 seeds」），随设计块冻结进预注册",
    )
    parser.add_argument(
        "--run-order",
        type=str,
        default=None,
        choices=_RUN_ORDER_SCHEMES,
        help="套件的执行顺序设计：grouped=按臂分组（历史行为，时间漂移与臂效应完全混杂）；blocked=按种子成完整区组、区组内保持原臂顺序；randomized=区组内随机化臂顺序（默认，随机化完整区组设计）；counterbalanced=在完整区组上用循环拉丁方限制性随机化，使每个处理在各区组位置上的出现次数尽可能相等（要求每个种子区组包含同一组处理）；williams=在完整区组上用 Williams 设计同时平衡位置与区组内一阶 carryover（偶数处理需 n 个区组、奇数处理需 2n 个区组的整数倍才能完全平衡）",
    )
    parser.add_argument(
        "--run-order-seed",
        type=int,
        default=None,
        metavar="SEED",
        help="随机化区组顺序的确定性种子（默认 0）；同一计划必须使用同一种子才能复现执行顺序，看到结果后换顺序不再是原设计",
    )
    parser.add_argument(
        "--sweep-stop-on-failure",
        action="store_true",
        help="种子套件遇到首个训练期失败即停止（默认 continue：保留失败目录并继续执行剩余计划，以维持完整区组并让失败率/脱落界按计划分母计算；启动前失败仍立即停止）。该策略写入 design_plan.json 的 failure_policy 并受 plan_id 冻结",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        metavar="SEED",
        help="多随机种子运行：每个种子训练一次到 <out>/seed<SEED>，结束后自动给出 Mean ± Std 与显著性检验（关键实验建议 3~5 个种子）",
    )
    parser.add_argument(
        "--suite-modes",
        nargs="+",
        choices=sorted(Config.MODEL_MODES),
        default=None,
        metavar="MODE",
        help="配合 --seeds：把同一套受控设置依次应用到多个模式（输出 <out>/<mode>_seed<SEED>），用于严格控变量的模式对比",
    )
    parser.add_argument(
        "--suite-ablation",
        action="store_true",
        help="配合 --seeds：运行「延迟合并 × 均衡损失」全因子消融（立即合并对照 local_base 与各延迟合并方案 A/B × balance_coef=0/当前值）；balance 关闭臂为 0，开启臂取 --balance-coef。每个创新点都必须证明各自有用，默认覆盖 A 与 B 两个方案。机制归因（延迟合并本身为何有效）需显式加 --ablation-mechanism-controls 运行单因素对照臂；不加也能运行，但报告会把延迟合并的机制归因判为 blocked",
    )
    parser.add_argument(
        "--ablation-modes",
        nargs="+",
        choices=sorted(_DELAYED_MERGE_MODES),
        default=None,
        metavar="MODE",
        help="配合 --suite-ablation：声明本轮消融必须覆盖的延迟合并方案（默认 A B）；只跑部分方案时结论只能覆盖已跑方案，覆盖检查会按声明核对",
    )
    parser.add_argument(
        "--allow-partial-ablation",
        action="store_true",
        help="显式允许 --suite-ablation 只覆盖 --ablation-modes 声明的部分延迟合并方案（阶段性调试用）。报告会记录 partial 与未覆盖的项目方案；正式结论仍须覆盖 A 与 B 全部方案",
    )
    parser.add_argument(
        "--ablation-mechanism-controls",
        action="store_true",
        help="配合 --suite-ablation：额外运行每个延迟合并方案的单因素机制对照臂（A→local_base_k2：只改合并时机；B→B_early：只改合并位置），同样跑 balance_coef=0/当前值两档。2×2 主效应是多因素对比（含均衡损失轴与第二轮路由宽度/合并作用域差异），延迟合并的机制归因必须由这些单因素对比支撑；缺少时报告会把该方案的归因判为未就绪",
    )
    parser.add_argument(
        "--allow-underpowered",
        action="store_true",
        help="显式允许套件在少于 3 个随机种子下运行（低统计功效，仅用于冒烟/调试；关键结论不得据此做显著性主张，豁免会记录进报告）",
    )
    parser.add_argument(
        "--allow-over-compute-budget",
        action="store_true",
        help="显式允许套件在训练墙钟估计超出预注册 compute_budget.max_total_training_hours 时运行（豁免随报告落盘；正确做法是调整设计或更新预注册后重新冻结）",
    )
    parser.add_argument(
        "--device-memory-gb",
        type=float,
        default=None,
        metavar="GB",
        help="训练设备的可用显存声明（GiB）：设计计划的显存可行性预检与启动门按它判定「该配置放不放得下」；未声明时退回预注册 compute_budget.device_memory_gb，再退回当前进程的 CUDA 探测（计划机器 ≠ 训练机器时必须显式声明）",
    )
    parser.add_argument(
        "--allow-over-memory-budget",
        action="store_true",
        help="显式允许套件在显存峰值估计超出可用显存（--device-memory-gb / 预注册 device_memory_gb / CUDA 探测）时运行（豁免随报告落盘；OOM 是配置 × 设备的确定性失败，正确做法是减 batch/seq、开启 --grad-checkpoint 或更新预注册后重新冻结）",
    )
    parser.add_argument(
        "--suite-baseline-tuning",
        action="store_true",
        help="配合 --seeds：对简单基线（--baseline-tuning-mode）做预注册的学习率网格搜索（--baseline-tuning-lrs，训练配置固定），在 val 上选 winner 并写出 baseline_tuning.json；没调过参的弱基线只能证明复杂模型比稻草人强",
    )
    parser.add_argument(
        "--suite-cleaning-ablation",
        action="store_true",
        help="配合 --seeds：清洗消融套件——对当前命令行声明的训练集清洗运行坐标式单因子消融（noclean 参照臂 / full 处理臂 / 每种已启用清洗的 *_only 单因子臂），量化每种清洗对 --compare-metric 的因果效应。臂间只有清洗开关不同（近重复参数在所有臂显式同值）；处理即清洗开关，因此不适用 --preregistration，设计冻结由 design_plan.json 承担。报告写 <out>/cleaning_ablation.json",
    )
    parser.add_argument(
        "--cleaning-ablation-kinds",
        nargs="+",
        choices=[
            "dedup",
            "shared_chunks",
            "near_dup",
            "corrupt_groups",
            "corrupt_bytes",
            "degenerate_groups",
            "degenerate_runs",
        ],
        default=None,
        metavar="KIND",
        help="配合 --suite-cleaning-ablation：声明本轮消融必须覆盖的清洗类型（默认消融全部已启用类型）；声明集未覆盖实际启用的清洗时报错，防止「只消融好走的轴」",
    )
    parser.add_argument(
        "--baseline-tuning-lrs",
        nargs="+",
        type=float,
        default=list(_DEFAULT_BASELINE_TUNING_LRS),
        help="基线调参的学习率候选网格（默认 "
        + " ".join((format(lr, "g") for lr in _DEFAULT_BASELINE_TUNING_LRS))
        + "）；候选之间只有学习率不同，其余设置逐项一致",
    )
    parser.add_argument(
        "--baseline-tuning-mode",
        type=str,
        default="dense",
        choices=sorted(Config.MODEL_MODES),
        help="基线调参的模式（默认 dense：最简单的神经基线；先调强简单基线，再谈复杂模型）",
    )
    parser.add_argument(
        "--baseline-tuning-dense-hiddens",
        nargs="+",
        type=int,
        default=[],
        metavar="N",
        help="基线调参的容量轴候选（dense 模式的 FFN 隐藏宽度）：与学习率轴一起构成坐标式多轴调参——每个候选相对基线配置只改一个轴，逐轴判定 winner。只对 dense 模式生效",
    )
    parser.add_argument(
        "--baseline-tuning-weight-decays",
        nargs="+",
        type=float,
        default=[],
        metavar="WD",
        help="基线调参的正则轴候选（权重衰减）：与学习率/容量轴一起构成坐标式多轴调参——每个候选相对基线配置只改一个轴，逐轴判定 winner",
    )
    parser.add_argument(
        "--baseline-tuning-metric",
        type=str,
        default=None,
        choices=_BASELINE_TUNING_METRIC_KEYS,
        metavar="METRIC",
        help="基线调参的 val 选择指标；缺省时优先跟随 --primary-metric（预注册主指标），否则用 --compare-metric。在 val_loss 上调强的基线不能证明它在 macro F1 / PR-AUC 上也已调强",
    )
    parser.add_argument(
        "--baseline-tuning-from",
        type=str,
        default=None,
        metavar="PATH",
        help="把 --suite-baseline-tuning 生成的调参报告作为本次基线训练的调参来源：核对模式/学习率/训练步数/数据指纹及完整训练协议（warmup/调度/weight decay/数据划分等）与调参时逐项一致，并写入 config.json 的 baseline_tuning 字段，供基线合理性检查核对",
    )
    parser.add_argument(
        "--skip-sanity-check",
        action="store_true",
        help="跳过全量训练前的过拟合小批量 sanity check（默认在新训练开始时运行）",
    )
    parser.add_argument(
        "--sanity-only", action="store_true", help="只运行 sanity check 并写出结果，不开始全量训练"
    )
    parser.add_argument(
        "--require-pythonhashseed",
        action="store_true",
        help="要求进程启动前显式设置 PYTHONHASHSEED（set_seed 的 setdefault 无法追溯地固定当前解释器的哈希随机化）；未设置时直接报错退出，用于严格逐位复现的正式运行",
    )
    parser.add_argument(
        "--strict-determinism",
        action="store_true",
        help="遇到没有确定性实现的 PyTorch 算子时直接报错（默认仅告警并继续）；正式复现实验建议开启",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        metavar="N",
        help="固定 PyTorch CPU 线程数（默认沿用环境设置）。CPU 归约顺序可能随线程数变化，严格复现时显式固定；实际生效值写入 config.json 的 run_metadata",
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="允许 CUDA fp32 矩阵乘使用 TF32（默认关闭）。TF32 只保留 10 位尾数，会改变数值结果，且不同 GPU 架构上的实现不完全一致；关闭时使用完整 fp32，同一台机器上的同种子结果更稳定。开启状态会写入 run_metadata 并参与 --compare 的复现性核对",
    )
    parser.add_argument("--sanity-batch-size", type=int, default=4)
    parser.add_argument("--sanity-steps", type=int, default=300)
    parser.add_argument("--sanity-lr", type=float, default=0.003)
    parser.add_argument(
        "--sanity-repeats",
        type=int,
        default=2,
        metavar="N",
        help="sanity check 的重复运行次数（默认 2）：第一次通过后再用完全相同的模型/批次/种子训练一次，要求初始与最终损失、准确率和梯度范数逐位一致，作为「同一台机器上同种子可复现」的运行时证据；不一致会拒绝开始全量训练。设为 1 可关闭重复校验",
    )
    parser.add_argument("--sanity-loss-threshold", type=float, default=0.1)
    parser.add_argument("--sanity-acc-threshold", type=float, default=0.99)
    parser.add_argument(
        "--sanity-min-loss-reduction",
        type=float,
        default=0.5,
        metavar="REL",
        help="sanity check 要求最终 loss 相对第一次前向至少下降的比例（默认 0.5 = 50%%）：只满足绝对阈值或准确率阈值还不够，必须观察到真实的学习信号，避免恒定小损失等实现错误假通过",
    )
    parser.add_argument(
        "--note", type=str, default="", help="本轮实验备注，随 config.json 一起存档"
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    # 等价界是否由训练前显式声明：命令行显式给 --equivalence-margin，或
    # 之后由预注册文件补齐（applied_fields 含 equivalence_margin /
    # power.equivalence_margin）。argparse 默认值 0.01 不是预注册声明，
    # 运行记录/核对/覆盖审计据此区分「默认界」与「训练前声明的界」。
    args.equivalence_margin_explicit = bool(
        _argv_has_flag("--equivalence-margin", parser)
    )
    _normalize_clean_against_test(args)
    # 科研方法改进：多种子/套件运行必须声明假设，避免无假设的超参数排列组合
    if not args.skip_hypothesis_check:
        needs_hypothesis = False
        if args.seeds is not None and len(args.seeds) > 1:
            needs_hypothesis = True
        if args.suite_modes is not None:
            needs_hypothesis = True
        if args.suite_ablation:
            needs_hypothesis = True
        if getattr(args, "suite_cleaning_ablation", False):
            needs_hypothesis = True
        if needs_hypothesis and args.hypothesis is not None and not args.hypothesis.strip():
            parser.error(
                "--seeds / --suite-modes / --suite-ablation / --suite-cleaning-ablation 多种子/对比实验必须通过 --hypothesis 明确科学假设（可使用 --skip-hypothesis-check 显式豁免，豁免会被记录进 config.json）"
            )
    source_error = source_mode_error(args)
    if source_error is not None:
        parser.error(source_error)
    # 只读/归档/核对入口的全局互斥：这些入口都会在后续分支里短路
    # 返回，若只在各自分支前检查冲突，先执行的入口会静默忽略后
    # 面的入口与参数（例如 --audit-run + --export-repro-package 只
    # 执行审计，--export-repro-package + --out 只导出归档）。放在这
    # 里可在任何入口执行前统一拒绝。
    read_only_error = read_only_entry_conflict_error(args)
    if read_only_error is not None:
        parser.error(read_only_error)
    if args.print_source_fingerprint:
        print(json.dumps(_json_safe(source_tree_fingerprint()), ensure_ascii=False, indent=2))
        raise _SC_RETURN(None)
    if args.gen_preregistration is not None:
        if args.data is None:
            parser.error(
                "--gen-preregistration 需要 --data：用于计算语料 SHA-256 并冻结进预注册 data 块"
            )
        gen_error = _gen_preregistration_template(args)
        if gen_error is not None:
            parser.error(gen_error)
        raise _SC_RETURN(None)
    if args.check_source is not None:
        try:
            source_report = check_source_tree_against_run(Path(args.check_source))
        except (OSError, ValueError) as error:
            parser.error(f"--check-source 失败: {error}")
        print_source_check(source_report)
        print(json.dumps(_json_safe(source_report), ensure_ascii=False, indent=2))
        if not source_report["ok"]:
            raise SystemExit(1)
        raise _SC_RETURN(None)
    if args.compare_report is not None and args.compare is None:
        parser.error("--compare-report 只能配合 --compare 使用：它保存的是只读对比分析，不参与训练")
    if args.compare_csv is not None and args.compare is None:
        parser.error(
            "--compare-csv 只能配合 --compare 使用：它导出的是只读对比分析的结果表格，不参与训练"
        )
    if args.compare_preregistration is not None and args.compare is None:
        parser.error(
            "--compare-preregistration 只能配合 --compare 使用：它核对的是只读对比分析是否覆盖预注册，不参与训练"
        )
    if getattr(args, "bayesian", False) and args.compare is None:
        parser.error(
            "--bayesian 只能配合 --compare 使用：它是只读对比分析的贝叶斯补充证据，不参与训练"
        )
    if getattr(args, "meta_analysis", False) and args.compare is None:
        parser.error(
            "--meta-analysis 只能配合 --compare 使用：它汇总的是只读对比分析的效应量，不参与训练"
        )
    if getattr(args, "pcurve", False) and args.compare is None:
        parser.error(
            "--pcurve 只能配合 --compare 使用：它分析的是只读对比报告的显著结果，不参与训练"
        )
    if getattr(args, "pcurve_holm", False) and not getattr(args, "pcurve", False):
        parser.error("--pcurve-holm 需要 --pcurve：单独使用会让 Holm 校正口径静默失效")
    if _argv_has_flag("--bayesian-prior-scale", parser) and not getattr(
        args, "bayesian", False
    ):
        parser.error(
            "--bayesian-prior-scale 需要 --bayesian：单独使用不会计算贝叶斯分析，先验尺度会静默失效"
        )
    if (
        getattr(args, "time_to_quality", None) is not None
        or getattr(args, "time_to_quality_rel_unigram", None) is not None
    ) and args.compare is None:
        parser.error(
            "--time-to-quality/--time-to-quality-rel-unigram 只能配合 --compare 使用：它们声明的是对比分析的质量目标，不参与训练"
        )
    if getattr(args, "blind_analysis", None) is not None and args.compare is None:
        parser.error(
            "--blind-analysis 只能配合 --compare 使用：它匿名化的是只读对比分析的运行标签，不参与训练"
        )
    if getattr(args, "sequential_testing", False) and args.compare is None:
        parser.error(
            "--sequential-testing 只能配合 --compare 使用：它校正的是只读对比分析的查看次数，不参与训练"
        )
    if getattr(args, "negative_controls", False) and args.compare is None:
        parser.error(
            "--negative-controls 只能配合 --compare 使用：它校验的是只读对比分析的分析管线，不参与训练"
        )
    if getattr(args, "multiverse_analysis", False) and args.compare is None:
        parser.error(
            "--multiverse-analysis 只能配合 --compare 使用：它枚举的是只读对比分析的可辩护规范，不参与训练"
        )
    if getattr(args, "multiverse_analysis", False):
        multiverse_trim_error = validate_multiverse_options(
            trim=getattr(args, "multiverse_trim", 0.2),
            n_bootstrap=int(getattr(args, "multiverse_bootstrap", 2000)),
        )
        if multiverse_trim_error is not None:
            parser.error(multiverse_trim_error)
    if getattr(args, "seed_stability", False) and args.compare is None:
        parser.error(
            "--seed-stability 只能配合 --compare 使用：它诊断的是只读对比分析的种子抽样稳定性，不参与训练"
        )
    if getattr(args, "seed_stability", False):
        seed_stability_error = validate_seed_stability_options(
            min_seeds=int(getattr(args, "seed_stability_min_seeds", 4)),
            max_splits=int(getattr(args, "seed_stability_max_splits", 100000)),
        )
        if seed_stability_error is not None:
            parser.error(seed_stability_error)
    if (
        getattr(args, "seed_stability_min_seeds", None) is not None
        and int(getattr(args, "seed_stability_min_seeds")) != 4
        and not getattr(args, "seed_stability", False)
    ):
        parser.error("--seed-stability-min-seeds 需要 --seed-stability：单独使用会让阈值静默失效")
    if (
        getattr(args, "seed_stability_max_splits", None) is not None
        and int(getattr(args, "seed_stability_max_splits")) != 100000
        and not getattr(args, "seed_stability", False)
    ):
        parser.error("--seed-stability-max-splits 需要 --seed-stability：单独使用会让上限静默失效")
    if getattr(args, "bootstrap_diagnostics", False) and args.compare is None:
        parser.error(
            "--bootstrap-diagnostics 只能配合 --compare 使用：它诊断的是只读对比分析的重分充分性，不参与训练"
        )
    if getattr(args, "bootstrap_diagnostics", False):
        bootstrap_adequacy_error = validate_bootstrap_adequacy_options(
            n_bootstrap=int(getattr(args, "bootstrap_diagnostics_b", 2000)),
            replications=int(getattr(args, "bootstrap_diagnostics_replicates", 4)),
        )
        if bootstrap_adequacy_error is not None:
            parser.error(bootstrap_adequacy_error)
    if (
        getattr(args, "bootstrap_diagnostics_b", None) is not None
        and int(getattr(args, "bootstrap_diagnostics_b")) != 2000
        and not getattr(args, "bootstrap_diagnostics", False)
    ):
        parser.error("--bootstrap-diagnostics-b 需要 --bootstrap-diagnostics 使用")
    if (
        getattr(args, "bootstrap_diagnostics_replicates", None) is not None
        and int(getattr(args, "bootstrap_diagnostics_replicates")) != 4
        and not getattr(args, "bootstrap_diagnostics", False)
    ):
        parser.error("--bootstrap-diagnostics-replicates 需要 --bootstrap-diagnostics 使用")
    if getattr(args, "trajectory", False) and args.compare is None:
        parser.error(
            "--trajectory 只能配合 --compare 使用：它分析的是只读对比分析的效应轨迹，不参与训练"
        )
    trajectory_alpha = getattr(args, "trajectory_alpha", None)
    if trajectory_alpha is not None and getattr(args, "trajectory", False):
        parser.error(
            "--trajectory-alpha 与 --trajectory 互斥：只能二选一（--trajectory 使用默认阈值）"
        )
    if trajectory_alpha is not None and args.compare is None:
        parser.error(
            "--trajectory-alpha 只能配合 --compare 使用：它分析的是只读对比分析的效应轨迹，不参与训练"
        )
    if trajectory_alpha is not None:
        trajectory_options_error = validate_trajectory_options(alpha=float(trajectory_alpha))
        if trajectory_options_error is not None:
            parser.error(trajectory_options_error)
    if getattr(args, "effect_size_calibration", False) and args.compare is None:
        parser.error(
            "--effect-size-calibration 只能配合 --compare 使用：它校准的是只读对比分析的效应量分布，不参与训练"
        )
    if getattr(args, "effect_size_calibration_from", None) is not None and not getattr(
        args, "effect_size_calibration", False
    ):
        parser.error(
            "--effect-size-calibration-from 需要 --effect-size-calibration：单独使用会让历史基准静默失效"
        )
    if getattr(args, "curve_phenotype", False) and args.compare is None:
        parser.error(
            "--curve-phenotype 只能配合 --compare 使用：它聚类的是只读对比分析的验证曲线，不参与训练"
        )
    if getattr(args, "curve_phenotype", False):
        try:
            validate_curve_phenotype_options(
                grid_points=int(getattr(args, "curve_phenotype_grid", 64)),
                cut_fraction=float(getattr(args, "curve_phenotype_threshold", 0.5)),
                band_fraction=float(getattr(args, "curve_phenotype_band", 0.1)),
            )
        except ValueError as curve_phenotype_error:
            parser.error(str(curve_phenotype_error))
    if getattr(args, "type_sm_error", False) and args.compare is None:
        parser.error(
            "--type-sm-error 只能配合 --compare 使用：它诊断的是只读对比分析的设计精度，不参与训练"
        )
    if getattr(args, "type_sm_effect", None) is not None and not getattr(
        args, "type_sm_error", False
    ):
        parser.error("--type-sm-effect 需要 --type-sm-error：单独使用会让设计效应声明静默失效")
    if (
        getattr(args, "type_sm_effect", None) is not None
        and float(getattr(args, "type_sm_effect")) <= 0.0
    ):
        parser.error("--type-sm-effect 必须是正数（相对基线均值的比例，如 0.02 = 2%）")
    if (
        getattr(args, "blind_analysis", None) is not None
        and getattr(args, "unblind_with", None) is not None
    ):
        parser.error(
            "--blind-analysis 与 --unblind-with 不能同时使用：同一次分析不能既匿名化又解盲"
        )
    if getattr(args, "sequential_looks", None) is not None and not getattr(
        args, "sequential_testing", False
    ):
        parser.error("--sequential-looks 需要 --sequential-testing：单独使用会让校正静默失效")
    if _argv_has_flag("--sequential-boundary", parser) and not getattr(
        args, "sequential_testing", False
    ):
        parser.error(
            "--sequential-boundary 需要 --sequential-testing：单独使用会让边界形状静默失效"
        )
    if _argv_has_flag("--negative-control-permutations", parser) and not (
        getattr(args, "negative_controls", False)
        or getattr(args, "data_methodology_audit", False)
    ):
        parser.error(
            "--negative-control-permutations 需要 --negative-controls 或 "
            "--data-methodology-audit：单独使用不会触发负对照，置换次数会静默失效"
        )
    if (
        getattr(args, "negative_control_permutations", 1000) is not None
        and int(getattr(args, "negative_control_permutations", 1000)) <= 0
        and (
            getattr(args, "negative_controls", False)
            or getattr(args, "data_methodology_audit", False)
        )
    ):
        parser.error("--negative-control-permutations 必须是正整数")
    if (
        getattr(args, "unblind_analyst", None) is not None
        and getattr(args, "unblind_with", None) is None
    ):
        parser.error("--unblind-analyst 需要 --unblind-with：单独使用会让操作者信息无处记录")
    if (
        getattr(args, "unblind_conclusion", None) is not None
        and getattr(args, "unblind_with", None) is None
    ):
        parser.error("--unblind-conclusion 需要 --unblind-with：单独使用会让结论说明无处记录")
    if args.conclusion_cards is not None and args.compare is None:
        parser.error(
            "--conclusion-cards 只能配合 --compare 使用：卡片合成的是只读对比分析的既有判定，不参与训练"
        )
    if args.allow_preregistration_coverage_deviation and args.compare_preregistration is None:
        parser.error(
            "--allow-preregistration-coverage-deviation 需要 --compare-preregistration：单独使用会让覆盖门静默失效"
        )
    audit_error = audit_mode_error(args)
    if audit_error is not None:
        parser.error(audit_error)
    if args.audit_run is not None:
        try:
            audit_report = audit_run_directory(
                Path(args.audit_run),
                source_path=args.audit_source,
                data_path=args.audit_data,
                preregistration_path=args.audit_preregistration,
                strict=bool(args.audit_strict),
            )
        except (OSError, ValueError) as error:
            parser.error(f"--audit-run 失败: {error}")
        print_run_audit(audit_report)
        if args.audit_report is not None:
            report_path = Path(args.audit_report)
            try:
                _atomic_write_json(report_path, audit_report)
            except OSError as error:
                parser.error(f"--audit-report 写入失败: {error}")
            print(f"[audit] 完整报告已写入 {report_path}（sha256={_sha256_file(report_path)}）")
        else:
            print(json.dumps(_json_safe(audit_report), ensure_ascii=False, indent=2))
        if not audit_report["ok"]:
            raise SystemExit(1)
        raise _SC_RETURN(None)
    if getattr(args, "unblind_with", None) is not None:
        try:
            unblind_record = unblind_and_record(
                args.unblind_with,
                analyst=getattr(args, "unblind_analyst", None),
                conclusion=getattr(args, "unblind_conclusion", None),
            )
        except (OSError, ValueError) as error:
            parser.error(f"--unblind-with 失败: {error}")
        print(
            f"[blinding] 已记录解盲：{args.unblind_with}（时间 {unblind_record.get('unblinded_utc')}，操作者 {unblind_record.get('analyst')}）"
        )
        raise _SC_RETURN(None)
    environment_error = environment_mode_error(args)
    if environment_error is not None:
        parser.error(environment_error)
    if args.check_environment is not None:
        try:
            report = check_environment_snapshot(
                Path(args.check_environment), strict=bool(args.check_environment_strict)
            )
        except (OSError, ValueError) as error:
            parser.error(f"--check-environment 失败: {error}")
        print_environment_check(report)
        print(json.dumps(_json_safe(report), ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(1)
        raise _SC_RETURN(None)
    manifest_error = manifest_mode_error(args)
    if manifest_error is not None:
        parser.error(manifest_error)
    if args.write_manifest is not None:
        try:
            manifest_path = write_artifact_manifest(Path(args.write_manifest))
        except (OSError, ValueError) as error:
            parser.error(f"--write-manifest 失败: {error}")
        print(
            f"[manifest] 已写入 {manifest_path}（sha256={_sha256_file(manifest_path)}）；请把这个清单指纹记入外部归档记录，并确认所有训练/评估进程已结束"
        )
        raise _SC_RETURN(None)
    if args.verify_manifest is not None:
        report = verify_artifact_manifest(
            Path(args.verify_manifest), strict=bool(args.verify_manifest_strict)
        )
        expected_manifest_sha = args.expect_manifest_sha256
        if expected_manifest_sha is not None:
            expected_manifest_sha = expected_manifest_sha.lower()
            actual_manifest_sha = report.get("manifest_sha256")
            matches_expected = (
                isinstance(actual_manifest_sha, str)
                and actual_manifest_sha.lower() == expected_manifest_sha
            )
            report["expected_manifest_sha256"] = expected_manifest_sha
            report["manifest_sha256_matches_expected"] = matches_expected
            report["ok"] = bool(report["ok"]) and matches_expected
        print(json.dumps(_json_safe(report), ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(1)
        raise _SC_RETURN(None)
    repro_mode = repro_package_mode_error(args)
    if repro_mode is not None:
        parser.error(repro_mode)
    if args.export_repro_package is not None:
        try:
            repro_archive = export_reproducibility_package(
                list(args.export_repro_package),
                Path(args.repro_package_out),
                format=args.repro_package_format,
            )
        except (OSError, ValueError) as error:
            # 只读归档入口的坏输入按 CLI 惯例退出 2 且不打印 traceback
            # （与 --audit-run / --check-environment / --write-manifest 一致）。
            parser.error(f"--export-repro-package 失败: {error}")
        print(
            f"[repro-package] 已导出 {repro_archive}（sha256={_sha256_file(repro_archive)}）；建议把归档与其 SHA-256 一起上传到 Zenodo/OSF 等外部不可变存储并记录 DOI"
        )
        print(
            f"[repro-package] 复核命令: python experiment.py --print-source-fingerprint 与归档内 source_tree_fingerprint.json 的 sha256 对照"
        )
        raise _SC_RETURN(None)
    apply_paper_cli(args, parser)
    data_plan_mode = data_plan_mode_error(args)
    if data_plan_mode is not None:
        parser.error(data_plan_mode)
    if args.write_data_plan is not None or args.check_data_plan is not None:
        try:
            prep_group_separator_bytes, prep_time_order_evidence = data_protocol_cli_setup(args)
        except ValueError as error:
            parser.error(str(error))
        try:
            prep_dataset = build_byte_dataset(
                args, args.seq_len, prep_group_separator_bytes, device=None
            )
        except (OSError, ValueError) as error:
            parser.error(f"数据管线初始化失败: {error}")
    if args.write_data_plan is not None:
        try:
            prep_plan = build_data_plan(
                args, prep_dataset, time_order_evidence=prep_time_order_evidence
            )
            prep_written = write_data_plan(Path(args.write_data_plan), prep_plan)
        except (OSError, ValueError) as error:
            parser.error(f"--write-data-plan 失败: {error}")
        if prep_written["written"]:
            print(
                f"[data-plan] 已写入 {prep_written['path']}（plan_id={str(prep_written['plan_id'])[:12]}...，sha256={str(prep_written['file_sha256'])[:12]}...）；冻结后同一路径拒绝被不同内容的计划覆盖"
            )
        else:
            print(
                f"[data-plan] 已存在同一份数据计划 {prep_written['path']}（plan_id 一致，未改写已冻结文件）"
            )
        print("[data-plan] 应写入预注册的 data 块（并在 metadata 中声明 data_plan_id）:")
        print(
            json.dumps(
                _json_safe(prep_plan["preregistration_data_block"]), ensure_ascii=False, indent=2
            )
        )
        print(f"[data-plan] metadata.data_plan_id = {prep_written['plan_id']}")
        print(
            f"[data-plan] 训练时传 --data-plan {prep_written['path']} 在开跑前逐项核对该协议；归档时把数据计划与预注册文件一起保存"
        )
        raise _SC_RETURN(None)
    if args.check_data_plan is not None:
        try:
            check_plan = load_data_plan(args.check_data_plan)
            check_payload, check_sha256 = load_preregistration(args.preregistration)
        except ValueError as error:
            parser.error(f"--check-data-plan 失败: {error}")
        check_report = check_data_plan(check_payload, check_plan, args=args, dataset=prep_dataset)
        print_data_plan_check(check_report)
        print(f"[data-plan] 预注册文件 sha256={check_sha256}")
        if not check_report["ok"]:
            raise SystemExit(1)
        print(
            "[data-plan] 核对通过：当前语料/命令行与预注册声明的数据协议一致，可把预注册文件与数据计划一起冻结归档"
        )
        raise _SC_RETURN(None)
    eval_design_mode_error = evaluation_design_mode_error(args)
    if eval_design_mode_error is not None:
        parser.error(eval_design_mode_error)
    if args.plan_evaluation_windows:
        try:
            eval_design_group_separator, _ = data_protocol_cli_setup(args)
        except ValueError as error:
            parser.error(str(error))
        try:
            eval_design_dataset = build_byte_dataset(
                args, args.seq_len, eval_design_group_separator, device=None
            )
        except (OSError, ValueError) as error:
            parser.error(f"数据管线初始化失败: {error}")
        eval_design_plan, eval_design_block = build_evaluation_design_plan_from_args(
            args, eval_design_dataset
        )
        print(
            "[eval-design] 评估窗口功效设计（预注册 data.evaluation_design 候选块，可直接粘进预注册 data 段）:"
        )
        print(json.dumps(_json_safe(eval_design_block), ensure_ascii=False, indent=2))
        for eval_design_line in format_evaluation_design_summary(eval_design_plan):
            print(eval_design_line)
        if not eval_design_plan.get("achievable"):
            print(
                "[eval-design] 目标在当前切分上不可达：请调整目标宽度/试点输入后重算；不可达的设计块不应粘进预注册"
            )
        else:
            print(
                "[eval-design] 把该块粘进预注册 data.evaluation_design 后一起冻结；训练入口会按实际切分重算并核对 --eval-batches 与 planned_eval_batches 一致、实际窗口数不少于所需；最终评估后会写 evaluation_design_audit.json 对照实测 ρ̂1"
            )
        print(
            "[eval-design] 注意：试点统计量应来自与正式运行可比的口径（同 --data/--split-policy/同 seq_len 的试点运行）；换语料或切分后设计必须重新规划并重新预注册"
        )
        raise _SC_RETURN(None)
    data_manifest_mode = data_manifest_mode_error(args)
    if data_manifest_mode is not None:
        parser.error(data_manifest_mode)
    if args.write_data_manifest is not None or args.data_manifest is not None:
        try:
            manifest_group_separator, _ = data_protocol_cli_setup(args)
        except ValueError as error:
            parser.error(str(error))
        try:
            manifest_dataset = build_byte_dataset(
                args, args.seq_len, manifest_group_separator, device=None
            )
        except (OSError, ValueError) as error:
            parser.error(f"数据管线初始化失败: {error}")
    if args.write_data_manifest is not None:
        try:
            manifest_payload = build_data_manifest(manifest_dataset, args)
            manifest_written = write_data_manifest(Path(args.write_data_manifest), manifest_payload)
        except (OSError, ValueError) as error:
            parser.error(f"--write-data-manifest 失败: {error}")
        if manifest_written["written"]:
            print(
                f"[data-manifest] 已写入 {manifest_written['path']}（manifest_id={str(manifest_written['manifest_id'])[:12]}...，sha256={str(manifest_written['file_sha256'])[:12]}...）；冻结后同一路径拒绝被不同内容的清单覆盖"
            )
        else:
            print(
                f"[data-manifest] 已存在同一份数据清单 {manifest_written['path']}（manifest_id 一致，未改写已冻结文件）"
            )
        print("[data-manifest] 归档时把数据清单与预注册/数据计划一起保存；复核命令:")
        print(
            f"python experiment.py --data {args.data} --data-manifest {args.write_data_manifest} --group-separator {args.group_separator}"
            if args.group_separator
            else f"python experiment.py --data {args.data} --data-manifest {args.write_data_manifest}"
        )
        raise _SC_RETURN(None)
    if args.data_manifest is not None:
        try:
            recorded_manifest = load_data_manifest(args.data_manifest)
        except ValueError as error:
            parser.error(str(error))
        current_manifest = build_data_manifest(manifest_dataset, args)
        manifest_report = {
            "ok": True,
            "differences": data_manifest_differences(recorded_manifest, current_manifest),
        }
        manifest_report["ok"] = not manifest_report["differences"]
        print_data_manifest_check(manifest_report)
        print(
            f"[data-manifest] 冻结清单 manifest_id={str(recorded_manifest.get('manifest_id'))[:12]}..."
        )
        if not manifest_report["ok"]:
            raise SystemExit(1)
        print("[data-manifest] 当前语料/切分事实与冻结清单一致")
        raise _SC_RETURN(None)
    research_ledger_error = research_ledger_mode_error(args)
    if research_ledger_error is not None:
        parser.error(research_ledger_error)
    if args.design_history_append is not None:
        try:
            history_record = design_history_append(
                args.design_history_append,
                str(args.design_history_event),
                note=args.design_history_note,
                refs=list(args.design_history_ref or []),
            )
        except (OSError, ValueError) as error:
            parser.error(f"--design-history-append 失败: {error}")
        print(
            f"[design-history] 已追加事件 {history_record['event']}（index={history_record['index']}，record_sha256={str(history_record['record_sha256'])[:12]}...）→ {args.design_history_append}"
        )
        raise _SC_RETURN(None)
    if args.check_design_history is not None:
        history_report = design_history_verify(args.check_design_history)
        for line in print_design_history_verify(history_report):
            print(line)
        if not history_report["ok"]:
            raise SystemExit(1)
        raise _SC_RETURN(None)
    if args.record_peek is not None:
        try:
            peek_record = peek_ledger_append(args.record_peek, note=args.peek_note)
        except (OSError, ValueError) as error:
            parser.error(f"--record-peek 失败: {error}")
        print(
            f"[peek-ledger] 已记录一次中间查看（index={peek_record['index']}，record_sha256={str(peek_record['record_sha256'])[:12]}...）→ {args.record_peek}"
        )
        raise _SC_RETURN(None)
    if args.check_seed_set is not None:
        try:
            seed_report = seed_set_check(list(args.check_seed_set), args.preregistration)
        except ValueError as error:
            parser.error(f"--check-seed-set 失败: {error}")
        for line in print_seed_set_check(seed_report):
            print(line)
        if seed_report["blocked"]:
            if not args.allow_seed_addition:
                raise SystemExit(1)
            seed_report["allow_seed_addition_override"] = True
            print(
                "[seed-set] [warn] 已显式允许预注册之外的种子单元（override）：报告不能作为确证结论，确证分析必须换新预注册重新冻结"
            )
        raise _SC_RETURN(None)
    if args.preregistration is not None and (not args.design_readiness):
        if any(
            (
                flag
                for flag in (
                    args.compare is not None,
                    args.final_test_comparison is not None,
                    args.sanity_only,
                    args.statistical_baseline,
                    args.suite_baseline_tuning,
                    getattr(args, "suite_cleaning_ablation", False),
                )
            )
        ):
            parser.error(
                "--preregistration 只适用于神经训练/多种子确证运行：--compare / --final-test-comparison / --sanity-only / --statistical-baseline / --suite-baseline-tuning / --suite-cleaning-ablation 不执行预注册的训练协议（清洗消融的处理正是 data.cleaning 本身，按臂预注册属后续扩展；设计冻结由 design_plan.json 承担）"
            )
        try:
            preregistration_payload, preregistration_sha256 = load_preregistration(
                args.preregistration
            )
        except ValueError as error:
            parser.error(str(error))
        applied_fields, preregistration_error = preregistration_apply(
            args,
            preregistration_payload,
            current_commit=_git_output("rev-parse", "HEAD"),
            working_tree_dirty=bool(_git_output("status", "--porcelain")),
            current_script_sha256=_script_sha256(),
            current_source_tree_sha256=_source_tree_sha256(),
            frozen_code_matches=preregistration_frozen_commit_status(
                str(preregistration_payload["frozen_commit"])
            ),
            parser=parser,
        )
        if preregistration_error is not None:
            parser.error(preregistration_error)
        # 预注册文件声明了等价界（顶层或 power 块）并补齐到 args：
        # 与命令行显式给出同等视为「训练前声明」。
        args.equivalence_margin_explicit = _equivalence_margin_explicit_from_applied(
            applied_fields,
            args.equivalence_margin_explicit,
        )
        args.preregistration_record = preregistration_record(
            preregistration_payload,
            args.preregistration,
            preregistration_sha256,
            applied_fields,
            args,
        )
        print(
            f"""[prereg] study_id={preregistration_payload["study_id"]}，冻结提交 {str(preregistration_payload["frozen_commit"])[:12]}...，种子={preregistration_payload["seeds"]}"""
            + (
                "；由文件补齐: " + ", ".join(applied_fields)
                if applied_fields
                else "；命令行与预注册逐项一致"
            )
        )
        preregistration_metadata = preregistration_payload.get("metadata")
        preregistration_declared_plan_id = (
            preregistration_metadata.get("data_plan_id")
            if isinstance(preregistration_metadata, dict)
            else None
        )
        if preregistration_declared_plan_id is not None and args.data_plan is None:
            parser.error(
                "预注册 metadata.data_plan_id 已声明：训练时必须传 --data-plan FILE 核对冻结的数据计划，否则该声明无法兑现"
            )
        if args.data_plan is not None:
            try:
                args.data_plan_payload = load_data_plan(args.data_plan)
            except ValueError as error:
                parser.error(f"--data-plan 无法读取: {error}")
            if preregistration_declared_plan_id is not None and str(
                preregistration_declared_plan_id
            ) != str(args.data_plan_payload["plan_id"]):
                parser.error(
                    f"--data-plan 的 plan_id={str(args.data_plan_payload['plan_id'])[:12]}... 与预注册 metadata.data_plan_id={str(preregistration_declared_plan_id)[:12]}... 不一致：冻结的数据计划被替换过，数据协议不能在预注册后更换"
                )
    if args.design_pilot_runs is not None:
        pilot_conflicts = [
            flag
            for flag, active in (
                ("--compare", args.compare is not None),
                ("--final-test-comparison", args.final_test_comparison is not None),
                ("--evaluate-test", bool(args.evaluate_test)),
                ("--resume", args.resume is not None),
                ("--sanity-only", bool(args.sanity_only)),
                ("--statistical-baseline", bool(args.statistical_baseline)),
                ("--suite-baseline-tuning", bool(args.suite_baseline_tuning)),
                (
                    "--suite-cleaning-ablation",
                    bool(getattr(args, "suite_cleaning_ablation", False)),
                ),
            )
            if active
        ]
        if pilot_conflicts:
            parser.error(
                "--design-pilot-runs 只用于训练前的设计校准，不能与以下只读/评估/恢复入口同时使用: "
                + ", ".join(pilot_conflicts)
            )
        if args.preregistration is None:
            parser.error(
                "--design-pilot-runs 需要 --preregistration：试点证据必须对照预注册 power 中声明的 expected_seed_sd_relative 与 expected_attrition_rate，不能只生成一份未冻结的描述性统计"
            )
        if args.seeds is None:
            parser.error(
                "--design-pilot-runs 需要 --seeds（或由预注册文件补齐 seeds）：试点证据用于设计计划，单次训练没有计划可校准"
            )
        prereg_power = None
        if isinstance(getattr(args, "preregistration_record", None), dict):
            prereg_power = args.preregistration_record.get("power")
        elif args.design_readiness and args.preregistration is not None:
            try:
                prereg_power = load_preregistration(args.preregistration)[0].get("power")
            except ValueError:
                prereg_power = None
        if not isinstance(prereg_power, dict):
            parser.error(
                "--design-pilot-runs 需要预注册文件包含 power 块：没有 expected_seed_sd_relative / expected_attrition_rate 就没有可对照的先验声明"
            )
        missing_pilot = [path for path in args.design_pilot_runs if not _path_is_dir(path)]
        if missing_pilot:
            parser.error("--design-pilot-runs 的试点运行目录不存在: " + ", ".join(missing_pilot))
    if args.design_simulate:
        simulate_conflicts = [
            flag
            for flag, active in (
                ("--compare", args.compare is not None),
                ("--final-test-comparison", args.final_test_comparison is not None),
                ("--evaluate-test", bool(args.evaluate_test)),
                ("--resume", args.resume is not None),
                ("--sanity-only", bool(args.sanity_only)),
                ("--statistical-baseline", bool(args.statistical_baseline)),
                ("--design-readiness", bool(args.design_readiness)),
            )
            if active
        ]
        if simulate_conflicts:
            parser.error(
                "--design-simulate 只用于训练/设计计划入口的设计验证，不能与以下只读/评估/恢复入口同时使用: "
                + ", ".join(simulate_conflicts)
            )
        if args.design_simulate < 0:
            parser.error("--design-simulate 不能为负；0 表示关闭设计模拟")
        if args.design_simulate < 100:
            parser.error(
                "--design-simulate 至少需要 100 次模拟才能给出可判读的功效估计（更小规模的 MC 误差无法区分设计好坏）"
            )
        if args.design_simulate > 200000:
            parser.error(
                "--design-simulate 最多 200000 次模拟：更大的规模只增加运行时间，解析功效公式在此精度下已足够"
            )
        prereg_power_simulate = None
        if isinstance(getattr(args, "preregistration_record", None), dict):
            prereg_power_simulate = args.preregistration_record.get("power")
        elif args.design_readiness and args.preregistration is not None:
            try:
                prereg_power_simulate = load_preregistration(args.preregistration)[0].get("power")
            except ValueError:
                prereg_power_simulate = None
        if not isinstance(prereg_power_simulate, dict):
            parser.error(
                "--design-simulate 需要预注册 power 块：模拟以声明的 expected_seed_sd_relative / min_effect / expected_attrition_rate 为输入，没有先验声明就没有可模拟的设计"
            )
    if (
        not math.isfinite(args.budget_planning_overhead)
        or not 1.0 <= args.budget_planning_overhead <= 20.0
    ):
        parser.error(
            "--budget-planning-overhead 必须落在 [1.0, 20.0]：它是墙钟估计之外的规划余量（评估/优化器更新/checkpoint I/O/排队），1.0 表示按纯前向+反向外推申报预算，过小的余量会把不可行的设计规划成可行"
        )
    if args.readiness_report is not None and not args.design_readiness:
        parser.error(
            "--readiness-report 只能配合 --design-readiness 使用：它保存的是只读就绪度报告，不参与训练"
        )
    if args.design_readiness:
        readiness_conflicts = [
            flag
            for flag, active in (
                ("--compare", args.compare is not None),
                ("--final-test-comparison", args.final_test_comparison is not None),
                ("--evaluate-test", bool(args.evaluate_test)),
                ("--resume", args.resume is not None),
                ("--sanity-only", bool(args.sanity_only)),
                ("--statistical-baseline", bool(args.statistical_baseline)),
                ("--suite-baseline-tuning", bool(args.suite_baseline_tuning)),
                ("--plan-design", bool(args.plan_design)),
                ("--write-data-plan", args.write_data_plan is not None),
                ("--check-data-plan", args.check_data_plan is not None),
                ("--write-data-manifest", args.write_data_manifest is not None),
                ("--data-manifest", args.data_manifest is not None),
                (
                    "--plan-evaluation-windows",
                    bool(getattr(args, "plan_evaluation_windows", False)),
                ),
            )
            if active
        ]
        if readiness_conflicts:
            parser.error(
                "--design-readiness 是只读就绪度预检，不能与以下训练/评估/只读入口同时使用: "
                + ", ".join(readiness_conflicts)
            )
    if args.wsd_stable_steps is not None and args.wsd_stable_steps < 0:
        parser.error("--wsd-stable-steps 不能为负")
    if args.wsd_stable_steps is not None:
        args.wsd_stable_steps = min(int(args.wsd_stable_steps), int(args.steps))
    if not math.isfinite(args.wsd_final_lr_ratio) or not 0.0 <= args.wsd_final_lr_ratio <= 1.0:
        parser.error("--wsd-final-lr-ratio 必须落在 [0, 1]")
    if args.save_at_steps is not None:
        args.save_at_steps = sorted({int(step) for step in args.save_at_steps})
        if any((step <= 0 for step in args.save_at_steps)):
            parser.error("--save-at-steps 的步数必须为正整数")
    hashseed_error = pythonhashseed_error(args.require_pythonhashseed)
    if hashseed_error:
        parser.error(hashseed_error)
    seed_message = seed_error(args.seed)
    if seed_message:
        parser.error("--seed 无效: " + seed_message)
    try:
        configure_cpu_threads(args.torch_threads)
    except (RuntimeError, ValueError) as error:
        parser.error(f"--torch-threads 无法生效: {error}")
    if args.steps <= 0:
        parser.error("--steps 必须为正整数")
    if args.batch_size <= 0:
        parser.error("--batch-size 必须为正整数")
    if args.eval_interval <= 0:
        parser.error("--eval-interval 必须为正整数")
    if args.eval_batches <= 0:
        parser.error("--eval-batches 必须为正整数")
    if args.eval_bootstrap < 0:
        parser.error("--eval-bootstrap 不能为负")
    if args.eval_bootstrap_block <= 0:
        parser.error("--eval-bootstrap-block 必须为正整数")
    if args.routing_intervention_batches is not None and args.routing_intervention_batches < 0:
        parser.error("--routing-intervention-batches 不能为负")
    if args.save_interval <= 0:
        parser.error("--save-interval 必须为正整数")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps 不能为负")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr 必须是有限正数")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay 必须是有限非负数")
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        parser.error("--grad-clip 必须为正数")
    if not math.isfinite(args.equivalence_margin) or args.equivalence_margin <= 0.0:
        parser.error("--equivalence-margin 必须是有限正数（相对基线均值的比例，如 0.01 = 1%）")
    if not math.isfinite(args.bayesian_prior_scale) or args.bayesian_prior_scale <= 0.0:
        parser.error("--bayesian-prior-scale 必须是有限正数（Cauchy 先验尺度，如 0.707）")
    if args.skip_sanity_check and args.sanity_only:
        parser.error("--skip-sanity-check 与 --sanity-only 不能同时使用")
    if args.sanity_only and args.evaluate_test:
        parser.error("--evaluate-test 需要完整训练后的模型，不能与 --sanity-only 同时使用")
    if args.sanity_batch_size <= 0:
        parser.error("--sanity-batch-size 必须为正整数")
    if args.sanity_steps <= 0:
        parser.error("--sanity-steps 必须为正整数")
    if args.sanity_repeats <= 0:
        parser.error("--sanity-repeats 必须为正整数")
    if not math.isfinite(args.sanity_lr) or args.sanity_lr <= 0:
        parser.error("--sanity-lr 必须是有限正数")
    if not math.isfinite(args.sanity_loss_threshold) or args.sanity_loss_threshold < 0:
        parser.error("--sanity-loss-threshold 必须是非负有限数")
    if not 0.0 < args.sanity_acc_threshold <= 1.0:
        parser.error("--sanity-acc-threshold 必须落在 (0, 1]")
    if (
        not math.isfinite(args.sanity_min_loss_reduction)
        or not 0.0 <= args.sanity_min_loss_reduction < 1.0
    ):
        parser.error("--sanity-min-loss-reduction 必须落在 [0, 1)")
    if not math.isfinite(args.val_fraction) or not 0.0 < args.val_fraction < 1.0:
        parser.error("--val-fraction 必须落在 (0, 1)（验证集用于选型/早停，不能为空）")
    if not math.isfinite(args.test_fraction) or not 0.0 <= args.test_fraction < 1.0:
        parser.error("--test-fraction 必须落在 [0, 1)")
    if args.val_fraction + args.test_fraction >= 1.0:
        parser.error("--val-fraction + --test-fraction 必须小于 1（训练集不能为空）")
    group_separator_bytes = None
    if args.group_separator is not None:
        try:
            group_separator_bytes = parse_group_separator(args.group_separator)
        except ValueError as error:
            parser.error(f"--group-separator 无效: {error}")
    if args.early_stop_patience < 0:
        parser.error("--early-stop-patience 不能为负")
    if not math.isfinite(args.early_stop_min_delta) or args.early_stop_min_delta < 0:
        parser.error("--early-stop-min-delta 必须是有限非负数")
    if args.bad_cases < 0:
        parser.error("--bad-cases 不能为负")
    if args.dense_fnn_hidden is not None and args.dense_fnn_hidden <= 0:
        parser.error("--dense-fnn-hidden 必须为正整数")
    if not 1 <= args.ngram_max_order <= _NGRAM_MAX_ORDER:
        parser.error(f"--ngram-max-order 必须落在 [1, {_NGRAM_MAX_ORDER}]")
    for alpha in args.ngram_alpha_grid:
        if not math.isfinite(alpha) or alpha <= 0:
            parser.error(
                "--ngram-alpha-grid 的每个取值必须是有限正数（α→0 时未见的 (ctx,c) 对会得到零概率与无穷损失）"
            )
    if not args.ngram_alpha_grid:
        parser.error("--ngram-alpha-grid 至少需要一个候选值")
    if args.ngram_tuning_metric is not None and (not args.statistical_baseline):
        parser.error(
            "--ngram-tuning-metric 只适用于 --statistical-baseline：神经模型的调参口径请用 --baseline-tuning-metric / --primary-metric"
        )
    try:
        parsed_factors = parse_factor_spec(args.compare_factors)
    except ValueError as error:
        parser.error(str(error))
    if getattr(args, "suite_cleaning_ablation", False) and _argv_has_flag(
        "--compare-factors", parser
    ):
        parser.error(
            "--suite-cleaning-ablation 的分组因子由计划自动声明（实际在臂间变化的清洗开关 + 逐 split/有效训练集指纹），不接受 --compare-factors 覆盖；把清洗开关收窄成受控变量会让套件产出「跑了但不按处理分组」的报告"
        )
    suite_error = suite_factor_error(parsed_factors, args.suite_modes, bool(args.suite_ablation))
    if suite_error is not None:
        parser.error(suite_error)
    if args.compare_metric not in COMPARISON_METRIC_KEYS:
        parser.error("--compare-metric 必须是以下之一: " + ", ".join(COMPARISON_METRIC_KEYS))
    if args.seeds is not None:
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("--seeds 存在重复的随机种子")
        for seed in args.seeds:
            seed_message = seed_error(seed)
            if seed_message:
                parser.error(f"--seeds 中的 {seed} 无效: {seed_message}")
        if args.compare is not None:
            parser.error("--seeds 不能与 --compare 同时使用（对比已完成的运行请直接用 --compare）")
        if args.resume is not None:
            parser.error("--seeds 不能与 --resume 同时使用（每个种子都必须是独立的全新训练）")
        if args.statistical_baseline:
            parser.error(
                "--statistical-baseline 是确定性统计基线，不受随机种子影响，不能与 --seeds 同时使用"
            )
        if args.sanity_only:
            parser.error("--sanity-only 不能与 --seeds 同时使用")
        if args.evaluate_test:
            parser.error(
                "--evaluate-test 不能与 --seeds 同时使用（多种子套件会对测试集重复解封，让测试集退化为选择指标；请在模型与超参数冻结后，改用全新目录对单个最终运行评估一次测试集）"
            )
        if args.data is None and (not args.plan_design) and (not args.design_readiness):
            parser.error("--seeds 需要 --data")
        if args.out is None and (not args.design_readiness):
            parser.error("--seeds 需要 --out")
    if (
        args.suite_modes
        or args.suite_ablation
        or args.suite_baseline_tuning
        or getattr(args, "suite_cleaning_ablation", False)
    ) and args.seeds is None:
        parser.error(
            "--suite-modes / --suite-ablation / --suite-baseline-tuning / --suite-cleaning-ablation 必须配合 --seeds 使用（关键实验至少 3~5 个种子）"
        )
    if args.sweep_stop_on_failure and args.seeds is None:
        parser.error(
            "--sweep-stop-on-failure 需要 --seeds（或由预注册文件补齐 seeds）：它只控制种子套件的失败策略"
        )
    if args.sweep_stop_on_failure and args.suite_baseline_tuning:
        parser.error(
            "--suite-baseline-tuning 必须跑完整调参网格：任何候选失败都不能用 --sweep-stop-on-failure 继续选 winner；该套件固定失败即停止"
        )
    if args.run_order_seed is not None:
        order_seed_message = seed_error(args.run_order_seed)
        if order_seed_message:
            parser.error(f"--run-order-seed 无效: {order_seed_message}")
    if (
        sum(
            (
                bool(flag)
                for flag in (
                    args.suite_modes,
                    args.suite_ablation,
                    args.suite_baseline_tuning,
                    getattr(args, "suite_cleaning_ablation", False),
                )
            )
        )
        > 1
    ):
        parser.error(
            "--suite-modes / --suite-ablation / --suite-baseline-tuning / --suite-cleaning-ablation 只能同时使用一个"
        )
    if args.suite_modes is not None and len(set(args.suite_modes)) != len(args.suite_modes):
        parser.error("--suite-modes 存在重复的模式")
    if args.suite_ablation and (not args.balance_coef > 0):
        parser.error("--suite-ablation 需要正的 --balance-coef 作为开启臂（关闭臂固定为 0）")
    if args.ablation_modes is not None and (not args.suite_ablation):
        parser.error(
            "--ablation-modes 只适用于 --suite-ablation（用于声明本轮必须覆盖哪些延迟合并方案）"
        )
    if args.ablation_modes is not None and len(set(args.ablation_modes)) != len(
        args.ablation_modes
    ):
        parser.error(
            "--ablation-modes 存在重复的延迟合并方案（重复方案会重复运行同一消融单元、覆盖输出目录）"
        )
    if args.allow_partial_ablation and (not args.suite_ablation):
        parser.error(
            "--allow-partial-ablation 只适用于 --suite-ablation（用于显式允许阶段性部分消融）"
        )
    if args.ablation_mechanism_controls and (not args.suite_ablation):
        parser.error(
            "--ablation-mechanism-controls 只适用于 --suite-ablation（它给消融套件补上单因素机制对照臂）"
        )
    if getattr(args, "cleaning_ablation_kinds", None) is not None and (
        not getattr(args, "suite_cleaning_ablation", False)
    ):
        parser.error(
            "--cleaning-ablation-kinds 只适用于 --suite-cleaning-ablation（用于声明本轮必须覆盖哪些清洗类型）"
        )
    if getattr(args, "suite_cleaning_ablation", False):
        cleaning_suite_error = cleaning_ablation_cli_error(args)
        if cleaning_suite_error is not None:
            parser.error(cleaning_suite_error)
    if args.suite_ablation and not args.ablation_mechanism_controls:
        # 文档与 README 把机制对照写成显式 opt-in：--suite-ablation 本身
        # 仍可运行（探索性全因子），缺对照臂时由报告层把延迟合并的机制
        # 归因判为 blocked，而不是在 CLI 解析阶段直接拒绝文档里的命令。
        print(
            "[ablation] [warn] --suite-ablation 未带 --ablation-mechanism-controls："
            "2×2 主效应是多因素对比，报告会把延迟合并的机制归因判为 blocked"
            "（不能宣称「延迟合并方案 A/B 各自有用」）。需要机制归因请补加 "
            "--ablation-mechanism-controls 运行单因素机制对照臂 "
            "(A↔local_base_k2 只改合并时机，B↔B_early 只改合并位置)"
        )
    if args.suite_ablation and args.ablation_modes is not None:
        omitted_modes = [mode for mode in _DELAYED_MERGE_MODES if mode not in args.ablation_modes]
        if omitted_modes and (not args.allow_partial_ablation):
            parser.error(
                "--ablation-modes 未覆盖项目声明的延迟合并方案 "
                + ", ".join(omitted_modes)
                + "：只跑部分方案不能支撑「全部创新点各自有用」。如确需阶段性部分消融，请显式加 --allow-partial-ablation（报告会记录 partial 与未覆盖方案）"
            )
    if args.allow_underpowered and (
        not (
            args.suite_modes
            or args.suite_ablation
            or args.suite_baseline_tuning
            or getattr(args, "suite_cleaning_ablation", False)
        )
    ):
        parser.error(
            "--allow-underpowered 只适用于种子套件（--suite-modes / --suite-ablation / --suite-baseline-tuning / --suite-cleaning-ablation）"
        )
    if (
        args.seeds is not None
        and (
            args.suite_modes
            or args.suite_ablation
            or args.suite_baseline_tuning
            or getattr(args, "suite_cleaning_ablation", False)
        )
        and (len(args.seeds) < _MIN_SEEDS_FOR_STATS)
        and (not args.allow_underpowered)
        and (not getattr(args, "plan_design", False))
        and (not args.design_readiness)
    ):
        parser.error(
            f"关键套件（--suite-modes / --suite-ablation / --suite-baseline-tuning / --suite-cleaning-ablation）至少需要 {_MIN_SEEDS_FOR_STATS} 个不同随机种子才能支撑统计结论；种子太少时 Mean ± Std 与显著性检验不可信。冒烟/调试请显式加 --allow-underpowered（豁免会记录进报告），正式实验请用 3~5 个种子"
        )
    if args.statistical_baseline and args.resume is not None:
        parser.error(
            "--statistical-baseline 不能与 --resume 同时使用（统计基线没有可恢复的训练状态，检查点会被静默忽略）"
        )
    for lr in args.baseline_tuning_lrs:
        if not math.isfinite(lr) or lr <= 0:
            parser.error("--baseline-tuning-lrs 的每个候选必须是有限正数")
    if len(set(args.baseline_tuning_lrs)) != len(args.baseline_tuning_lrs):
        parser.error("--baseline-tuning-lrs 存在重复候选")
    tuning_labels = [f"""lr{format(lr, "g")}""" for lr in args.baseline_tuning_lrs]
    if len(set(tuning_labels)) != len(tuning_labels):
        parser.error(
            "--baseline-tuning-lrs 的候选在输出目录名中格式化后重名（%g 精度不足）：请改用差异更大的学习率候选，避免调参运行互相覆盖"
        )
    if args.suite_baseline_tuning and len(set(args.baseline_tuning_lrs)) < 2:
        parser.error(
            "--suite-baseline-tuning 至少需要两个不同的学习率候选（--baseline-tuning-lrs），单档网格不构成调参"
        )


def _MAIN_part_002():
    global \
        _, \
        amp_change_error, \
        amp_dtype, \
        candidates_error, \
        cfg, \
        checkpoint_git_commit, \
        checkpoint_script_sha256, \
        checkpoint_source_tree_sha256, \
        code_changed, \
        compare_analysis, \
        compare_conflicts, \
        compare_rows, \
        conflicts, \
        coverage, \
        coverage_ok, \
        current_git_commit, \
        current_script_sha256, \
        current_source_tree_sha256, \
        current_value, \
        dense_fnn_hidden, \
        design, \
        device, \
        error, \
        evidence_field, \
        flag, \
        formatted, \
        formatter, \
        hypothesis_error, \
        integer, \
        invalid, \
        invalid_compare_paths, \
        item, \
        known_config_fields, \
        numerical_error, \
        out_dir, \
        overwrite_error, \
        plan, \
        plan_root, \
        preregistration_error, \
        preregistration_payload, \
        preregistration_sha256, \
        report, \
        rng_payload, \
        same_run_dir, \
        saved_args, \
        saved_batch, \
        saved_config, \
        saved_data_doc_weighting_sha256, \
        saved_data_effective_train_sha256, \
        saved_data_sha256, \
        saved_data_split_isolation, \
        saved_data_split_sha256, \
        saved_data_test_fraction, \
        saved_data_val_fraction, \
        saved_masks, \
        saved_numerical_state, \
        saved_out, \
        saved_value, \
        scaler, \
        schedule_field, \
        source_tree_changed, \
        start_step, \
        unknown_config_fields, \
        values
    for flag, values, formatter, integer in (
        (
            "--baseline-tuning-dense-hiddens",
            list(args.baseline_tuning_dense_hiddens),
            lambda value: f"h{value}",
            True,
        ),
        (
            "--baseline-tuning-weight-decays",
            list(args.baseline_tuning_weight_decays),
            lambda value: f"""wd{format(value, "g")}""",
            False,
        ),
    ):
        if not values:
            continue
        candidates_error = baseline_tuning_axis_candidates_error(flag, values, integer)
        if candidates_error is not None:
            parser.error(candidates_error)
        if args.suite_baseline_tuning and len(set(values)) < 2:
            parser.error(f"{flag} 至少需要两个不同的候选，单档不算调参")
        formatted = [formatter(value) for value in values]
        if len(set(formatted)) != len(formatted):
            parser.error(
                f"{flag} 的候选在输出目录名中格式化后重名：请改用差异更大的候选，避免调参运行互相覆盖"
            )
    if args.baseline_tuning_dense_hiddens and args.baseline_tuning_mode != "dense":
        parser.error(
            "--baseline-tuning-dense-hiddens 只对 dense 基线生效（--baseline-tuning-mode=dense）：容量轴在其它模式下不改变模型，白烧算力"
        )
    if args.baseline_tuning_from is not None:
        if args.suite_baseline_tuning:
            parser.error(
                "--baseline-tuning-from 不能在调参套件（--suite-baseline-tuning）中使用：调参结束时才会生成报告"
            )
        if args.statistical_baseline:
            parser.error("--baseline-tuning-from 只适用于神经基线训练，统计基线没有学习率")
        if args.compare is not None:
            parser.error("--baseline-tuning-from 需要训练基线，不能与只读的 --compare 同时使用")
        if args.resume is not None:
            parser.error(
                "--baseline-tuning-from 不能与 --resume 同时使用（恢复训练的学习率由检查点决定，调参来源已记录在原运行的 config.json）"
            )
    hypothesis_error = hypothesis_check_error(args)
    if hypothesis_error is not None and (not args.design_readiness):
        parser.error(hypothesis_error)
    preregistration_error = hypothesis_preregistration_error(args)
    if preregistration_error is not None and (not args.design_readiness):
        parser.error(preregistration_error)
    if args.final_test_comparison is not None:
        invalid = [path for path in args.final_test_comparison if not _path_is_dir(path)]
        if invalid:
            parser.error("--final-test-comparison 的运行目录不存在: " + ", ".join(invalid))
        report = print_final_test_comparison(
            list(args.final_test_comparison), effective_test_ledger_path(args)
        )
        print(json.dumps(_json_safe(report), ensure_ascii=False, indent=2))
        raise _SC_RETURN(None)
    if args.compare_report is not None and args.compare is None:
        parser.error("--compare-report 只能配合 --compare 使用：它保存的是只读对比分析，不参与训练")
    if args.compare_csv is not None and args.compare is None:
        parser.error(
            "--compare-csv 只能配合 --compare 使用：它导出的是只读对比分析的结果表格，不参与训练"
        )
    if args.compare_preregistration is not None and args.compare is None:
        parser.error(
            "--compare-preregistration 只能配合 --compare 使用：它核对的是只读对比分析是否覆盖预注册，不参与训练"
        )
    if args.allow_preregistration_coverage_deviation and args.compare_preregistration is None:
        parser.error(
            "--allow-preregistration-coverage-deviation 需要 --compare-preregistration：单独使用会让覆盖门静默失效"
        )
    if args.compare is not None:
        compare_conflicts = [
            flag
            for flag, active in (
                ("--resume", args.resume is not None),
                ("--evaluate-test", bool(args.evaluate_test)),
                ("--sanity-only", bool(args.sanity_only)),
                ("--statistical-baseline", bool(args.statistical_baseline)),
                ("--suite-baseline-tuning", bool(args.suite_baseline_tuning)),
                ("--plan-design", bool(args.plan_design)),
                ("--design-pilot-runs", args.design_pilot_runs is not None),
                ("--design-readiness", bool(args.design_readiness)),
                (
                    "--plan-evaluation-windows",
                    bool(getattr(args, "plan_evaluation_windows", False)),
                ),
            )
            if active
        ]
        if compare_conflicts:
            parser.error(
                "--compare 是只读对比入口，不能与以下训练/评估参数同时使用（否则会被静默忽略）: "
                + ", ".join(compare_conflicts)
            )
        invalid_compare_paths = [path for path in args.compare if not _path_is_dir(path)]
        if invalid_compare_paths:
            parser.error(
                "--compare 的运行目录不存在或不是目录: " + ", ".join(invalid_compare_paths)
            )
        compare_rows = compare_runs(args.compare)
        if getattr(args, "blind_analysis", None) is not None:
            try:
                compare_rows = apply_blind_analysis(compare_rows, args.blind_analysis)
            except (OSError, ValueError) as error:
                parser.error(f"--blind-analysis 无法应用: {error}")
            print("[blinding] 已按盲分析映射匿名化全部运行后再做统计；解盲前报告不得指名具体方案")
        # 时间-质量（首达步）分析：必须在 print_comparison_analysis
        # 之前执行——它写回的行级派生指标 steps_to_quality_target
        # 要进入聚合、对比与显著性检验管线；报告本体在对比分析
        # 之后追加（与 seed_stability 等扩展同一顺序）。
        time_to_quality_report = None
        if (
            getattr(args, "time_to_quality", None) is not None
            or getattr(args, "time_to_quality_rel_unigram", None) is not None
        ):
            # 目标声明的底层指标：默认跟随判定指标；判定指标已经
            # 是派生的首达步指标时必须显式指定底层指标，否则
            # 「对首达步再设目标」没有定义。
            time_to_quality_metric, time_to_quality_metric_error = (
                resolve_time_to_quality_metric(
                    args.compare_metric,
                    getattr(args, "time_to_quality_metric", None),
                )
            )
            if time_to_quality_metric_error is not None:
                parser.error(time_to_quality_metric_error)
            try:
                time_to_quality_report = run_time_to_quality_analysis(
                    compare_rows,
                    metric=str(time_to_quality_metric),
                    target=(
                        float(args.time_to_quality)
                        if getattr(args, "time_to_quality", None) is not None
                        else None
                    ),
                    rel_unigram=(
                        float(args.time_to_quality_rel_unigram)
                        if getattr(args, "time_to_quality_rel_unigram", None) is not None
                        else None
                    ),
                    group_keys=[
                        key for key in parse_factor_spec(args.compare_factors) if key != "seed"
                    ],
                )
            except ValueError as error:
                parser.error(f"--time-to-quality 无法执行: {error}")
        print_comparison(compare_rows)
        compare_analysis = print_comparison_analysis(
            compare_rows,
            factors=parse_factor_spec(args.compare_factors),
            baseline_mode=args.compare_baseline,
            metric=args.compare_metric,
            equivalence_margin=args.equivalence_margin,
            common_step=args.common_step,
            bayesian=bool(args.bayesian),
            bayesian_prior_scale=float(args.bayesian_prior_scale),
            meta_analysis=bool(getattr(args, "meta_analysis", False)),
        )
        if time_to_quality_report is not None:
            compare_analysis["time_to_quality"] = time_to_quality_report
            for line in format_time_to_quality_summary(time_to_quality_report):
                print(line)
        preregistration_coverage = compare_analysis.get("preregistration_coverage")
        if args.compare_preregistration is not None:
            try:
                preregistration_payload, preregistration_sha256 = load_preregistration(
                    args.compare_preregistration
                )
            except ValueError as error:
                parser.error(f"--compare-preregistration 无法读取: {error}")
            # 序贯检验边界形状的预注册核对：预注册声明了
            # stopping_rules.boundary_shape 且本轮启用
            # --sequential-testing 时，未显式给出的
            # --sequential-boundary 由预注册值补齐（与训练入口
            # preregistration_apply 同一语义）；显式给出冲突值
            # 直接拒绝——看到结果后换更容易通过的边界形状，等价
            # 于用 α 花费公式挑选 p 值。
            _declared_stopping = preregistration_payload.get("stopping_rules")
            _declared_boundary = (
                _declared_stopping.get("boundary_shape")
                if isinstance(_declared_stopping, dict)
                else None
            )
            if _declared_boundary is not None and getattr(args, "sequential_testing", False):
                if _argv_has_flag("--sequential-boundary", parser):
                    if str(getattr(args, "sequential_boundary", "")) != str(_declared_boundary):
                        parser.error(
                            f"--sequential-boundary={getattr(args, 'sequential_boundary', None)} 与预注册 stopping_rules.boundary_shape={_declared_boundary} 不一致：边界形状不能在看到数据后被命令行覆盖；如需新研究阶段，请重新冻结并写新的预注册文件"
                        )
                else:
                    args.sequential_boundary = str(_declared_boundary)
                    print(
                        f"[sequential] 边界形状取预注册 stopping_rules.boundary_shape={_declared_boundary}"
                    )
            baseline_info = compare_analysis.get("baseline_preregistration")
            if not isinstance(baseline_info, dict):
                baseline_info = {}
            common_step_info = compare_analysis.get("common_step")
            if not isinstance(common_step_info, dict):
                common_step_info = {}
            coverage = preregistration_analysis_coverage(
                compare_rows,
                preregistration_payload,
                file_sha256=preregistration_sha256,
                metric=compare_analysis.get("metric"),
                baseline_mode=baseline_info.get("baseline_mode"),
                common_step=common_step_info.get("target_step"),
                common_step_data_dependent=bool(common_step_info.get("target_step_data_dependent")),
                sequential_boundary=(
                    str(getattr(args, "sequential_boundary", "obrien_fleming"))
                    if getattr(args, "sequential_testing", False)
                    else None
                ),
                equivalence_margin=compare_analysis.get("equivalence_margin"),
            )
            compare_analysis["preregistration_coverage"] = coverage
            preregistration_coverage = coverage
            print_preregistration_analysis_coverage(coverage)
            coverage_ok = coverage.get("ok") is True
            if not coverage_ok:
                if not args.allow_preregistration_coverage_deviation:
                    raise SystemExit(1)
                compare_analysis["preregistration_coverage_override"] = True
                print(
                    "[prereg-coverage] [warn] 已显式允许偏离：报告会标记 override，不能作为确证结论"
                )
            # 额外增强：把 coverage 结果的关键摘要写入 comparison_analysis.json 便于复核。
            # 键名与 preregistration_analysis_coverage 的返回值一一对应：
            # 此前读的是它从不产出的键（study_id_match 等），一份
            # 完整覆盖且与预注册一致的分析会被写成「不匹配」。
            compare_analysis["preregistration_detail"] = {
                "study_id": coverage.get("study_id"),
                "ok": coverage.get("ok", False),
                "missing_comparisons": coverage.get("missing_comparisons", []),
                "missing_seed_cells": coverage.get("missing_seed_cells", []),
                "extra_seed_cells": coverage.get("extra_seed_cells", []),
                "preregistration_mismatches": coverage.get("preregistration_mismatches", []),
                "data_mismatches": coverage.get("data_mismatches", []),
                "analysis_metric": compare_analysis.get("metric"),
                "equivalence_margin": str(compare_analysis.get("equivalence_margin"))
                if compare_analysis.get("equivalence_margin")
                else None,
            }
        # 单因子对比与 --compare-baseline 基线直接对比可能包含同一对实验
        # 单元：扩展分析只使用去重后的唯一对比（与分析流程同一身份键，
        # 保留先出现的单因子条目），并把跳过数量/明细写入报告，避免
        # meta/sequential/negative-controls/pcurve/type-sm 等重复计数。
        compare_contrasts = _dedupe_compare_contrasts(compare_analysis)
        enabled_extensions = {
            "meta_analysis": bool(getattr(args, "meta_analysis", False)),
            "sequential_testing": bool(getattr(args, "sequential_testing", False)),
            # --data-methodology-audit 也会触发并落盘 negative_controls：
            # 覆盖审计的启用标记必须包含该间接触发源，否则报告会同时
            # 声称「已跑负对照」与「没有负对照」。
            "negative_controls": bool(
                getattr(args, "negative_controls", False)
                or getattr(args, "data_methodology_audit", False)
            ),
            "multiverse_analysis": bool(getattr(args, "multiverse_analysis", False)),
            "blinding": bool(getattr(args, "blind_analysis", None) is not None),
            "bayesian": bool(getattr(args, "bayesian", False)),
            "effect_size_calibration": bool(getattr(args, "effect_size_calibration", False)),
            "curve_phenotypes": bool(getattr(args, "curve_phenotype", False)),
            "type_sm_error": bool(getattr(args, "type_sm_error", False)),
            "seed_stability": bool(getattr(args, "seed_stability", False)),
            "bootstrap_diagnostics": bool(getattr(args, "bootstrap_diagnostics", False)),
            "trajectory_analysis": bool(
                getattr(args, "trajectory", False)
                or getattr(args, "trajectory_alpha", None) is not None
            ),
            "pcurve": bool(getattr(args, "pcurve", False)),
            "time_to_quality": time_to_quality_report is not None,
        }
        if enabled_extensions["sequential_testing"]:
            peek_k = None
            if getattr(args, "peek_ledger", None) is not None:
                try:
                    peek_k = peek_ledger_looks(args.peek_ledger)
                except ValueError as error:
                    parser.error(f"--peek-ledger 无法使用: {error}")
                print(
                    f"[peek-ledger] 查看次数 K={peek_k}（取自账本 {args.peek_ledger} 的机器记录，替代自报）"
                )
            elif getattr(args, "sequential_looks", None) is not None:
                try:
                    peek_k = int(args.sequential_looks)
                except (TypeError, ValueError, OverflowError):
                    parser.error("--sequential-looks 必须是正整数")
                if peek_k < 1:
                    parser.error("--sequential-looks 必须 ≥ 1")
            sequential_analysis = run_sequential_analysis(
                compare_contrasts,
                n_looks=peek_k,
                shape=str(getattr(args, "sequential_boundary", "obrien_fleming")),
            )
            compare_analysis["sequential_analysis"] = sequential_analysis
            for line in format_sequential_summary(sequential_analysis):
                print(line)
        if enabled_extensions["negative_controls"] or getattr(
            args, "data_methodology_audit", False
        ):
            if getattr(args, "data_methodology_audit", False):
                print(
                    "[methodology] Running negative controls as part of data methodology audit..."
                )
            negative_controls = run_negative_controls(
                compare_rows,
                compare_contrasts,
                metric=str(args.compare_metric),
                n_permutations=int(getattr(args, "negative_control_permutations", 1000)),
            )
            compare_analysis["negative_controls"] = negative_controls
            for line in format_negative_controls_summary(negative_controls):
                if getattr(args, "data_methodology_audit", False):
                    print(f"[methodology] [negative-control] {line}")
                else:
                    print(f"[data] [negative-control] {line}")
        # 检查负对照一致性：如果负对照显著性与正向检验不一致，
        # 必须在报告中提示，不能把「不一致」读成「方法有误」。
        # 一致性取报告的 verdict（consistent / discrepant）：逐对比的
        # 参数检验与置换检验显著性判定不一致时为 discrepant。
        if compare_analysis.get("negative_controls", {}).get("available") is True:
            nc = compare_analysis["negative_controls"]
            consistency = nc.get("verdict")
            if consistency is not None:
                consistency_text = (
                    f"{consistency}（参数检验与置换检验显著性判定不一致的对比 "
                    f"{nc.get('n_significance_disagreements')}/{nc.get('n_contrasts_checked')} 个）"
                )
                if getattr(args, "data_methodology_audit", False):
                    print(f"[methodology] [negative-control] 一致性: {consistency_text}")
                else:
                    print(f"[data] [negative-control] 一致性: {consistency_text}")
        if enabled_extensions["multiverse_analysis"]:
            multiverse_report = run_multiverse_analysis(
                compare_contrasts,
                metric=str(args.compare_metric),
                higher_is_better=bool(metric_higher_is_better(str(args.compare_metric))),
                trim=float(getattr(args, "multiverse_trim", 0.2)),
                n_bootstrap=int(getattr(args, "multiverse_bootstrap", 2000)),
            )
            compare_analysis["multiverse_analysis"] = multiverse_report
            for line in format_multiverse_summary(multiverse_report):
                print(line)
        if enabled_extensions["effect_size_calibration"]:
            effect_calibration_report = run_effect_size_calibration(
                compare_contrasts,
                historical_reports=list(getattr(args, "effect_size_calibration_from", None) or []),
                metric=str(args.compare_metric),
            )
            compare_analysis["effect_size_calibration"] = effect_calibration_report
            for line in format_effect_calibration_summary(effect_calibration_report):
                print(line)
        if enabled_extensions["curve_phenotypes"]:
            try:
                curve_phenotype_report = run_curve_phenotype_analysis(
                    compare_rows,
                    metric="val_loss",
                    grid_points=int(getattr(args, "curve_phenotype_grid", 64)),
                    cut_fraction=float(getattr(args, "curve_phenotype_threshold", 0.5)),
                    band_fraction=float(getattr(args, "curve_phenotype_band", 0.1)),
                )
            except (OSError, ValueError) as curve_phenotype_error:
                parser.error(f"--curve-phenotype 无法执行: {curve_phenotype_error}")
            compare_analysis["curve_phenotype"] = curve_phenotype_report
            for line in format_curve_phenotype_summary(curve_phenotype_report):
                print(line)
        if enabled_extensions["type_sm_error"]:
            type_sm_relative_effect = getattr(args, "type_sm_effect", None)
            type_sm_report = run_type_sm_analysis(
                compare_contrasts,
                metric=str(args.compare_metric),
                relative_effect=(
                    float(type_sm_relative_effect) if type_sm_relative_effect is not None else None
                ),
                hypothesis_alignment=(
                    compare_analysis["hypothesis_alignment"]
                    if isinstance(compare_analysis.get("hypothesis_alignment"), dict)
                    else None
                ),
            )
            compare_analysis["type_sm_error"] = type_sm_report
            for line in format_type_sm_summary(type_sm_report):
                print(line)
        if enabled_extensions["seed_stability"]:
            seed_stability_report = run_seed_stability_analysis(
                compare_contrasts,
                min_seeds=int(getattr(args, "seed_stability_min_seeds", 4)),
                max_splits=int(getattr(args, "seed_stability_max_splits", 100000)),
            )
            compare_analysis["seed_stability"] = seed_stability_report
            for line in format_seed_stability_summary(seed_stability_report):
                print(line)
        if enabled_extensions["bootstrap_diagnostics"]:
            bootstrap_adequacy_report = run_bootstrap_adequacy_analysis(
                compare_contrasts,
                n_bootstrap=int(getattr(args, "bootstrap_diagnostics_b", 2000)),
                replications=int(getattr(args, "bootstrap_diagnostics_replicates", 4)),
            )
            compare_analysis["bootstrap_diagnostics"] = bootstrap_adequacy_report
            for line in format_bootstrap_adequacy_summary(bootstrap_adequacy_report):
                print(line)
        if enabled_extensions["trajectory_analysis"]:
            # 轨迹分析逐运行读取 metrics.jsonl 的验证曲线，需要带
            # mode/path/seed 的 compare_rows；此前传入的是对比条目
            # compare_contrasts，它没有这些字段，函数恒报「不足两个
            # 不同的模式」。指标跟随 --compare-metric（非逐周期写出
            # 的派生指标会如实报曲线点不足，而不是悄悄改用 val_loss）。
            # 模式对优先取分析基线（--compare-baseline 或预注册基线）
            # 与首个其它模式；基线不在本次运行集合里时交给函数自选。
            trajectory_baseline_info = compare_analysis.get("baseline_preregistration")
            if not isinstance(trajectory_baseline_info, dict):
                trajectory_baseline_info = {}
            trajectory_baseline = trajectory_baseline_info.get("baseline_mode")
            trajectory_modes = [
                str(row.get("mode")) for row in compare_rows if row.get("mode") is not None
            ]
            trajectory_pair: Dict[str, str] = {}
            if trajectory_baseline in trajectory_modes:
                trajectory_variant = next(
                    (mode for mode in trajectory_modes if mode != trajectory_baseline), None
                )
                if trajectory_variant is not None:
                    trajectory_pair = {
                        "pair_baseline": str(trajectory_baseline),
                        "pair_variant": trajectory_variant,
                    }
            trajectory_report = run_trajectory_analysis(
                compare_rows,
                metric=str(args.compare_metric),
                alpha=(
                    0.05
                    if getattr(args, "trajectory_alpha", None) is None
                    else float(args.trajectory_alpha)
                ),
                **trajectory_pair,
            )
            compare_analysis["trajectory_analysis"] = trajectory_report
            for line in format_trajectory_summary(trajectory_report):
                print(line)
        if enabled_extensions["bayesian"]:
            bayesian_error = validate_bayesian_options(
                prior_scale=float(getattr(args, "bayesian_prior_scale", _JZS_DEFAULT_PRIOR_SCALE))
            )
            if bayesian_error is not None:
                parser.error(f"--bayesian 无法执行: {bayesian_error}")
            bayesian_report = run_bayesian_analysis(
                compare_contrasts,
                prior_scale=float(getattr(args, "bayesian_prior_scale", _JZS_DEFAULT_PRIOR_SCALE)),
            )
            compare_analysis["bayesian"] = bayesian_report
            for line in format_bayesian_summary(bayesian_report):
                print(line)
        if enabled_extensions["pcurve"]:
            pcurve_error = validate_pcurve_options()
            if pcurve_error is not None:
                parser.error(f"--pcurve 无法执行: {pcurve_error}")
            pcurve_report = run_pcurve_analysis(
                compare_contrasts,
                metric=str(args.compare_metric),
                use_holm_corrected=bool(getattr(args, "pcurve_holm", False)),
            )
            compare_analysis["pcurve"] = pcurve_report
            for line in format_pcurve_summary(pcurve_report):
                print(line)
        analysis_coverage = analysis_plan_coverage(
            compare_analysis,
            preregistration_coverage=preregistration_coverage
            if isinstance(preregistration_coverage, dict)
            else None,
            enabled_extensions=enabled_extensions,
        )
        compare_analysis["analysis_plan_coverage"] = analysis_coverage
        for line in format_coverage_summary(analysis_coverage):
            print(line)
        if args.compare_report is not None:
            try:
                write_comparison_report_file(Path(args.compare_report), compare_analysis)
            except OSError as error:
                parser.error(f"--compare-report 无法写入: {error}")
        if args.compare_csv is not None:
            try:
                write_comparison_csv_files(Path(args.compare_csv), compare_analysis)
            except OSError as error:
                parser.error(f"--compare-csv 无法写入: {error}")
        if args.conclusion_cards is not None:
            try:
                cards_report = write_conclusion_cards(Path(args.conclusion_cards), compare_analysis)
            except OSError as error:
                parser.error(f"--conclusion-cards 无法写入: {error}")
            print(
                f"[conclusions] 已生成 {cards_report['n_cards']} 张结论卡片 → {cards_report['out_dir']}（index: {cards_report['index_path']}，sha256={str(cards_report['index_sha256'])[:12]}...）"
            )
            if cards_report["verdict_counts"]:
                print(
                    "[conclusions] 裁决分布: "
                    + ", ".join(
                        f"{key}={value}" for key, value in cards_report["verdict_counts"].items()
                    )
                )
            if cards_report["skipped_confounded"]:
                print(
                    "[conclusions] [warn] 以下混杂对比未生成卡片（无法归因）: "
                    + "; ".join(
                        f"{item['baseline']}→{item['variant']}"
                        for item in cards_report["skipped_confounded"]
                    )
                )
        raise _SC_RETURN(None)
    if args.plan_design:
        conflicts = [
            flag
            for flag, active in (
                ("--resume", args.resume is not None),
                ("--evaluate-test", bool(args.evaluate_test)),
                ("--sanity-only", bool(args.sanity_only)),
                ("--statistical-baseline", bool(args.statistical_baseline)),
                ("--suite-baseline-tuning", bool(args.suite_baseline_tuning)),
                ("--final-test-comparison", args.final_test_comparison is not None),
                ("--design-readiness", bool(args.design_readiness)),
            )
            if active
        ]
        if conflicts:
            parser.error(
                "--plan-design 只做设计预检，不能与以下训练/评估参数同时使用: "
                + ", ".join(conflicts)
            )
        if args.seeds is None:
            parser.error("--plan-design 需要 --seeds（或预注册文件中的 seeds）来确定计划单元与区组")
        if args.out is None:
            parser.error("--plan-design 需要 --out 指定计划目录")
        plan_root = Path(args.out)
        try:
            plan_root.mkdir(parents=True, exist_ok=True)
            plan, design, _ = build_sweep_execution(args, plan_root)
        except (OSError, ValueError) as error:
            parser.error(f"--plan-design 失败: {error}")
        print_design_summary(design)
        print("[design] 计划单元（执行顺序）:")
        for item in plan:
            arm_text = (
                f", cleaning_arm={item.get('cleaning_arm')}"
                if item.get("cleaning_arm") is not None
                else ""
            )
            print(
                f"""  {int(item["order_index"]):>3}. 区组 {item.get("block")} 内第 {item.get("position_in_block")} 个: {item.get("label")}（mode={item.get("mode")}, seed={item.get("seed")}{arm_text}）"""
            )
        print(
            "[design] 注意：--plan-design 不加载数据，数据指纹/切分协议仍会在正式训练入口核对；确认计划后把该 design_plan.json 与预注册文件一起冻结"
        )
        raise _SC_RETURN(None)
    if args.design_readiness:
        readiness_payload = build_design_readiness_report(args, parser)
        print_design_readiness(readiness_payload)
        if args.readiness_report is not None:
            try:
                readiness_report_path = Path(args.readiness_report)
                if readiness_report_path.parent != Path(""):
                    readiness_report_path.parent.mkdir(parents=True, exist_ok=True)
                readiness_report_path.write_text(
                    json.dumps(_json_safe(readiness_payload), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except OSError as error:
                parser.error(f"--readiness-report 无法写入: {error}")
            print(f"[readiness] 报告已写入 {args.readiness_report}")
        if readiness_payload.get("verdict") != "ready":
            raise SystemExit(1)
        raise _SC_RETURN(None)
    if args.data is None:
        parser.error("--data 必填（除非使用 --compare/--plan-design）")
    if args.out is None:
        parser.error("--out 必填（除非使用 --compare）")
    if args.seeds is not None:
        run_experiment_sweep(args)
        raise _SC_RETURN(None)
    try:
        device = torch.device(args.device)
    except RuntimeError as error:
        parser.error(f"--device 无效: {error}")
    if device.type == "cuda" and (not torch.cuda.is_available()):
        parser.error(
            f"--device={args.device} 需要 CUDA，但当前环境不可用（torch.cuda.is_available()=False）；请改用 --device cpu 或在带 GPU 的环境运行"
        )
    configure_cuda_precision(args.allow_tf32)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        scaler = None
    elif device.type == "cuda":
        amp_dtype = torch.float16
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler()
    else:
        amp_dtype = None
        scaler = None
    args.amp_dtype = str(amp_dtype) if amp_dtype is not None else None
    out_dir = Path(args.out)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        parser.error(f"--out 目录无法创建或已存在同名文件: {error}")
    if test_evaluation_sealed(out_dir, effective_test_ledger_path(args)):
        if args.resume is None:
            parser.error(
                "输出目录已有测试集评估记录/封条：全新训练会截断重写 metrics.jsonl，使测试集被重复解封、退化为隐式验证集。请换用全新的 --out 目录。"
            )
        parser.error(
            "输出目录已有测试集评估记录/封条：测试集已解封结束，resume 继续训练会改写模型/选型，使已有 test 记录不再对应最终模型。如需继续实验，请换用全新的 --out 目录。"
        )
    overwrite_error = fresh_out_dir_error(
        out_dir, resume_path=args.resume, allow_overwrite=args.allow_overwrite_out
    )
    if overwrite_error is not None:
        parser.error(overwrite_error)
    try:
        args.design_assignment = verify_design_assignment(args)
    except ValueError as error:
        parser.error(f"设计计划核对失败: {error}")
    if args.design_assignment:
        print(
            f"""[design] 执行分配：计划 {str(args.design_assignment.get("plan_id"))[:12]}...，顺序 {args.design_assignment.get("order_index")}（区组 {args.design_assignment.get("block")} 内第 {args.design_assignment.get("position_in_block")} 个）"""
        )
    start_step = 0
    rng_payload = None
    saved_data_sha256 = None
    saved_data_val_fraction = None
    saved_data_test_fraction = None
    saved_data_split_sha256 = None
    saved_data_effective_train_sha256 = None
    saved_data_doc_weighting_sha256 = None
    saved_data_split_isolation = None
    saved_numerical_state = {}
    if args.resume is not None:
        try:
            rng_payload = load_checkpoint(args.resume, torch.device("cpu"))
        except Exception as error:
            parser.error(f"无法读取 --resume 检查点 {args.resume}: {error}")
        if not isinstance(rng_payload, dict) or not {"config", "model", "optimizer"} <= set(
            rng_payload
        ):
            parser.error(
                f"--resume 检查点 {args.resume} 缺少 config/model/optimizer 必需字段：不是由本脚本 save_checkpoint 产生的存档"
            )
        numerical_error = _checkpoint_numerical_error(rng_payload)
        if numerical_error is not None:
            parser.error(f"--resume 拒绝恢复 {args.resume}: {numerical_error}")
        saved_numerical_state = (
            rng_payload.get("numerical_state")
            if isinstance(rng_payload.get("numerical_state"), dict)
            else {}
        )
        if saved_numerical_state.get("numerical_polluted"):
            parser.error(
                f"--resume 检查点 {args.resume} 标记为数值已污染：不能把受污染运行当作新的训练起点；请使用污染前的检查点或换全新目录重跑"
            )
        checkpoint_script_sha256 = rng_payload.get("script_sha256")
        checkpoint_source_tree_sha256 = rng_payload.get("source_tree_sha256")
        checkpoint_git_commit = rng_payload.get("git_commit")
        current_script_sha256 = _script_sha256()
        current_source_tree_sha256 = _source_tree_sha256()
        current_git_commit = _git_output("rev-parse", "HEAD")
        code_changed = bool(
            isinstance(checkpoint_script_sha256, str)
            and isinstance(current_script_sha256, str)
            and checkpoint_script_sha256
            and current_script_sha256
            and (checkpoint_script_sha256 != current_script_sha256)
        )
        source_tree_changed = bool(
            isinstance(checkpoint_source_tree_sha256, str)
            and isinstance(current_source_tree_sha256, str)
            and checkpoint_source_tree_sha256
            and current_source_tree_sha256
            and (checkpoint_source_tree_sha256 != current_source_tree_sha256)
        )
        if code_changed:
            print(
                f"[repro] [warn] resume 检查点由另一份 experiment.py 保存（checkpoint script_sha256={checkpoint_script_sha256[:12]}..., current={current_script_sha256[:12]}...）：两次不同代码版本的参数被接在一起，训练轨迹不是任何单一代码版本的产物；如需可归因的结论，请用全新 --out 目录从头训练。"
            )
        if source_tree_changed:
            print(
                f"[repro] [warn] resume 检查点由另一份完整源码树保存（checkpoint source_tree_sha256={checkpoint_source_tree_sha256[:12]}..., current={current_source_tree_sha256[:12]}...）：exp/ 或 selfcheck/ 的实现已在两次运行之间改变，训练轨迹不是任何单一实现版本的产物；如需可归因的结论，请用全新 --out 目录从头训练。"
            )
        if (
            isinstance(checkpoint_git_commit, str)
            and isinstance(current_git_commit, str)
            and checkpoint_git_commit
            and current_git_commit
            and (checkpoint_git_commit != current_git_commit)
            and (not code_changed)
            and (not source_tree_changed)
        ):
            print(
                f"[repro] [note] resume checkpoint git commit {checkpoint_git_commit[:12]}... 与当前 {current_git_commit[:12]}... 不同（运行时代码内容一致）；请确认差异来自与本实验无关的文件。"
            )
        args.resume_code_provenance = {
            "checkpoint_script_sha256": checkpoint_script_sha256,
            "checkpoint_source_tree_sha256": checkpoint_source_tree_sha256,
            "checkpoint_git_commit": checkpoint_git_commit,
            "current_script_sha256": current_script_sha256,
            "current_source_tree_sha256": current_source_tree_sha256,
            "current_git_commit": current_git_commit,
            "code_changed": code_changed,
            "source_tree_changed": source_tree_changed,
        }
        saved_args = rng_payload.get("args", {})
        if isinstance(saved_args, dict):
            saved_out = saved_args.get("out")
            if isinstance(saved_out, str) and saved_out:
                try:
                    same_run_dir = Path(saved_out).resolve() == out_dir.resolve()
                except OSError:
                    same_run_dir = False
                if not same_run_dir:
                    parser.error(
                        f"--resume 检查点属于输出目录 {saved_out!r}，与当前 --out {str(out_dir)!r} 不一致：不能把别的运行目录的检查点续到本目录，否则会继承无关的原始运行身份/预注册/效率记录。请使用该检查点自己的 --out，或在全新目录从头训练"
                    )
        # batch_size 必须在 protocol_state / paper_fidelity_report 之前
        # 恢复：此前它直到模型/优化器构造之后（part_004）才恢复，续跑
        # 不重复写 --batch-size 时 paper_fidelity 仍按命令行默认 32 判定，
        # 把实际以 batch=256 续跑的运行记成 protocol_batch_256=false。
        saved_batch = saved_args.get("batch_size") if isinstance(saved_args, dict) else None
        if saved_batch is not None and saved_batch != args.batch_size:
            print(
                f"resume restored batch_size {args.batch_size} -> {saved_batch} (batch_size 决定采样轨迹)"
            )
            args.batch_size = saved_batch
        _restore_equivalence_margin_explicit(args, saved_args, out_dir)
        if _restore_resume_cleaning_justification(args, saved_args):
            print(
                "resume restored domain_justification from checkpoint (训练集清洗依据是数据协议的一部分)"
            )
        amp_change_error = resume_amp_change_error(saved_args, args.amp_dtype)
        if amp_change_error is not None:
            parser.error(amp_change_error)
        for schedule_field in ("lr_schedule", "wsd_stable_steps", "wsd_final_lr_ratio"):
            if schedule_field not in saved_args:
                continue
            if _argv_has_flag("--" + schedule_field.replace("_", "-"), parser):
                continue
            saved_value = saved_args.get(schedule_field)
            current_value = getattr(args, schedule_field, None)
            if saved_value != current_value:
                print(
                    f"resume restored {schedule_field} {current_value!r} -> {saved_value!r} (学习率轨迹是采样/优化轨迹的一部分)"
                )
                setattr(args, schedule_field, saved_value)
        for evidence_field in ("split_policy", "time_order_manifest"):
            if evidence_field not in saved_args:
                continue
            if _argv_has_flag("--" + evidence_field.replace("_", "-"), parser):
                continue
            saved_value = saved_args.get(evidence_field)
            current_value = getattr(args, evidence_field, None)
            if saved_value != current_value:
                print(
                    f"resume restored {evidence_field} {current_value!r} -> {saved_value!r} (切分声明/时间证据是数据协议的一部分)"
                )
                setattr(args, evidence_field, saved_value)
        if "document_masks" in saved_args:
            saved_masks = bool(saved_args.get("document_masks"))
            if saved_masks != bool(getattr(args, "document_masks", False)):
                print(
                    f"""resume restored document_masks {getattr(args, "document_masks", False)} -> {saved_masks} (注意力可见性是模型语义的一部分)"""
                )
                args.document_masks = saved_masks
        saved_data_sha256 = saved_args.get("data_sha256")
        saved_data_val_fraction = saved_args.get("data_val_fraction")
        saved_data_test_fraction = saved_args.get("data_test_fraction")
        saved_data_split_sha256 = saved_args.get("data_split_sha256")
        saved_data_effective_train_sha256 = saved_args.get("data_effective_train_sha256")
        saved_data_doc_weighting_sha256 = saved_args.get("data_doc_weighting_sha256")
        saved_data_split_isolation = saved_args.get("data_split_isolation")
        saved_config = rng_payload["config"]
        known_config_fields = {field.name for field in fields(Config)}
        unknown_config_fields = sorted(set(saved_config) - known_config_fields)
        if unknown_config_fields:
            print(
                "resume ignored unknown config fields: "
                + json.dumps(unknown_config_fields, ensure_ascii=False)
            )
        if "residual_scaling" not in saved_config:
            saved_config = dict(saved_config)
            saved_config["residual_scaling"] = "global"
            print(
                "[repro] [warn] 旧检查点缺少 residual_scaling：按历史 global 口径恢复（循环区域不额外除以 r）"
            )
        if "n_kv_heads" not in saved_config:
            saved_config = dict(saved_config)
            saved_config["n_kv_heads"] = saved_config.get("n_heads")
        if saved_config.get("document_masks") and not saved_config.get(
            "document_separator"
        ):
            # 2026-12-22 至 12-23 之间的版本把 document_masks 记为 True 却
            # 没有把 --group-separator 接线到 document_separator（提交
            # 0b75e9d 删除了接线）：那些运行实际按普通因果掩码训练。续跑
            # 必须沿用实际行为，并把记录改成如实的 False，否则
            # Config 校验会直接拒绝恢复。
            print(
                "[repro] [warn] 检查点配置记录 document_masks=true 但没有 "
                "document_separator（旧版接线缺陷）：该运行实际未启用文档级 "
                "mask，续跑按 document_masks=False 继续"
            )
            saved_config = dict(saved_config)
            saved_config["document_masks"] = False
            # 协议记录（part_022）优先读 args.document_masks：同步改成
            # 如实的 False，避免配置与协议记录再次不一致。
            args.document_masks = False
        cfg = Config(
            **{key: value for key, value in saved_config.items() if key in known_config_fields}
        )
    else:
        if getattr(args, "document_masks", False) and getattr(
            args, "group_separator", None
        ) in (None, ""):
            parser.error(
                "--document-masks 需要 --group-separator：没有文档边界无法"
                "构造文档级 segment attention mask（请提供分隔符，或去掉 "
                "--document-masks）"
            )
        dense_fnn_hidden = args.dense_fnn_hidden
        if dense_fnn_hidden is None and args.mode == "dense":
            dense_fnn_hidden = args.top_k * args.expert_hidden
            print(
                f"dense 基线 FFN 隐藏宽度 = {dense_fnn_hidden}（等计算口径 top_k * expert_hidden；等参数口径可用 --dense-fnn-hidden 设为 n_experts * expert_hidden）"
            )
        cfg = Config(
            seq_len=args.seq_len,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_kv_heads=args.n_kv_heads,
            n_layers=args.n_layers,
            n_experts=args.n_experts,
            expert_hidden=args.expert_hidden,
            top_k=args.top_k,
            k1=args.k1,
            k2=args.k2,
            loop_depth=args.loop_depth,
            mode=args.mode,
            dense_fnn_hidden=dense_fnn_hidden,
            balance_coef=args.balance_coef,
            residual_scale=args.residual_scale,
            residual_scaling=args.residual_scaling,
            init_scheme=args.init_scheme,
            document_masks=bool(getattr(args, "document_masks", False)),
            # 文档级 mask 的分隔符必须在这里接线：只传 document_masks
            # 而不传 document_separator 时，前向拿不到分隔符，mask 会
            # 静默退化成普通因果掩码（提交 0b75e9d 曾删掉这段接线）。
            document_separator=list(parse_group_separator(args.group_separator))
            if getattr(args, "document_masks", False) and args.group_separator is not None
            else None,
        )


def _MAIN_part_003():
    global \
        budget, \
        budget_baseline, \
        budget_report, \
        cleaning_flags, \
        config_fields, \
        current_threshold, \
        data_change_error, \
        data_preregistration_error, \
        dataset, \
        doc_weighting_change_error, \
        effective, \
        effective_train_change_error, \
        enabled_cleaning, \
        entity_audit, \
        error, \
        fidelity, \
        field, \
        group_separator_bytes, \
        hint, \
        ignored, \
        isolation_change_error, \
        key, \
        measured, \
        message, \
        protocol_state, \
        provided, \
        restored_mode_error, \
        restored_seed_error, \
        saved_allow_tf32, \
        saved_clean_test, \
        saved_corrupt_byte_drop, \
        saved_corrupt_drop, \
        saved_dedup, \
        saved_degenerate_drop, \
        saved_equivalence_margin, \
        saved_group_separator, \
        saved_run_drop, \
        saved_seed, \
        saved_selection_metric, \
        saved_shared_drop, \
        saved_shingle, \
        saved_strict, \
        saved_threads, \
        saved_threshold, \
        saved_value, \
        search, \
        shift_flag, \
        shift_value, \
        split_change_error, \
        time_evidence
    if rng_payload is not None:
        config_fields = {
            "seq_len",
            "d_model",
            "n_heads",
            "n_kv_heads",
            "n_layers",
            "n_experts",
            "expert_hidden",
            "top_k",
            "k1",
            "k2",
            "loop_depth",
            "mode",
            "dense_fnn_hidden",
            "balance_coef",
            "residual_scale",
            "residual_scaling",
            "init_scheme",
        }
        ignored = {}
        for field in config_fields:
            effective = getattr(cfg, field)
            provided = getattr(args, field)
            if provided != effective:
                ignored[field] = (provided, effective)
                setattr(args, field, effective)
        if ignored:
            print("resume ignored CLI config overrides: " + json.dumps(ignored, ensure_ascii=False))
        if saved_data_val_fraction is not None and saved_data_val_fraction != args.val_fraction:
            print(
                f"resume restored val_fraction {args.val_fraction} -> {saved_data_val_fraction} (数据划分是采样轨迹的一部分)"
            )
            args.val_fraction = saved_data_val_fraction
        if saved_data_test_fraction is not None and saved_data_test_fraction != args.test_fraction:
            print(
                f"resume restored test_fraction {args.test_fraction} -> {saved_data_test_fraction} (数据划分是采样轨迹的一部分)"
            )
            args.test_fraction = saved_data_test_fraction
        if "group_separator" in saved_args:
            saved_group_separator = saved_args.get("group_separator")
            if saved_group_separator != args.group_separator:
                print(
                    f"resume restored group_separator {args.group_separator!r} -> {saved_group_separator!r} (群组切分是数据划分的一部分)"
                )
                args.group_separator = saved_group_separator
        elif args.group_separator is not None:
            print(
                "resume checkpoint predates --group-separator; 当前按群组切分，train/val/test 位置可能与原运行不同"
            )
        if "deduplicate_train_groups" in saved_args:
            saved_dedup = bool(saved_args.get("deduplicate_train_groups"))
            if saved_dedup != bool(args.deduplicate_train_groups):
                print(
                    f"resume restored deduplicate_train_groups {bool(args.deduplicate_train_groups)} -> {saved_dedup} (训练集清洗是采样轨迹的一部分)"
                )
                args.deduplicate_train_groups = saved_dedup
        if "drop_train_shared_chunks" in saved_args:
            saved_shared_drop = bool(saved_args.get("drop_train_shared_chunks"))
            if saved_shared_drop != bool(args.drop_train_shared_chunks):
                print(
                    f"resume restored drop_train_shared_chunks {bool(args.drop_train_shared_chunks)} -> {saved_shared_drop} (训练集清洗是采样轨迹的一部分)"
                )
                args.drop_train_shared_chunks = saved_shared_drop
        for key in ("drop_train_near_duplicate_groups", "near_duplicate_audit"):
            if key not in saved_args:
                continue
            saved_value = bool(saved_args.get(key))
            if saved_value != bool(getattr(args, key, False)):
                print(
                    f"resume restored {key} {bool(getattr(args, key, False))} -> {saved_value} (训练集清洗/审计口径是采样轨迹的一部分)"
                )
                setattr(args, key, saved_value)
        if "near_duplicate_threshold" in saved_args:
            saved_threshold = saved_args.get("near_duplicate_threshold")
            try:
                saved_threshold = float(saved_threshold)
                current_threshold = float(args.near_duplicate_threshold)
            except (TypeError, ValueError, OverflowError):
                saved_threshold = None
                current_threshold = None
            if (
                saved_threshold is not None
                and current_threshold is not None
                and math.isfinite(saved_threshold)
                and (saved_threshold != current_threshold)
            ):
                print(
                    f"resume restored near_duplicate_threshold {args.near_duplicate_threshold} -> {saved_threshold} (训练集清洗是采样轨迹的一部分)"
                )
                args.near_duplicate_threshold = saved_threshold
        if "near_duplicate_shingle_bytes" in saved_args:
            saved_shingle = saved_args.get("near_duplicate_shingle_bytes")
            if (
                isinstance(saved_shingle, int)
                and (not isinstance(saved_shingle, bool))
                and (1 <= saved_shingle <= _NEAR_DUP_MAX_SHINGLE_BYTES)
                and (saved_shingle != int(args.near_duplicate_shingle_bytes))
            ):
                print(
                    f"resume restored near_duplicate_shingle_bytes {args.near_duplicate_shingle_bytes} -> {saved_shingle} (训练集清洗是采样轨迹的一部分)"
                )
                args.near_duplicate_shingle_bytes = saved_shingle
        saved_clean_test = _saved_clean_against_test_effective(saved_args)
        if saved_clean_test and (
            not (
                args.deduplicate_train_groups
                or args.drop_train_shared_chunks
                or args.drop_train_near_duplicate_groups
            )
        ):
            print(
                "resume checkpoint recorded test-dependent train cleaning, but the cleaning switches restored from the checkpoint are off; ignoring the stale flag"
            )
            saved_clean_test = False
        if saved_clean_test != bool(args.clean_train_against_test):
            print(
                f"resume restored clean_train_against_test {bool(args.clean_train_against_test)} -> {saved_clean_test} (训练集清洗是采样轨迹的一部分)"
            )
            args.clean_train_against_test = saved_clean_test
            args.allow_eval_content_for_cleaning = saved_clean_test
        elif bool(getattr(args, "allow_eval_content_for_cleaning", False)) != bool(
            args.clean_train_against_test
        ):
            _normalize_clean_against_test(args)
        if "drop_train_corrupt_groups" in saved_args:
            saved_corrupt_drop = bool(saved_args.get("drop_train_corrupt_groups"))
            if saved_corrupt_drop != bool(args.drop_train_corrupt_groups):
                print(
                    f"resume restored drop_train_corrupt_groups {bool(args.drop_train_corrupt_groups)} -> {saved_corrupt_drop} (训练集清洗是采样轨迹的一部分)"
                )
                args.drop_train_corrupt_groups = saved_corrupt_drop
        if "drop_train_corrupt_bytes" in saved_args:
            saved_corrupt_byte_drop = bool(saved_args.get("drop_train_corrupt_bytes"))
            if saved_corrupt_byte_drop != bool(args.drop_train_corrupt_bytes):
                print(
                    f"resume restored drop_train_corrupt_bytes {bool(args.drop_train_corrupt_bytes)} -> {saved_corrupt_byte_drop} (训练集清洗是采样轨迹的一部分)"
                )
                args.drop_train_corrupt_bytes = saved_corrupt_byte_drop
        if "drop_train_degenerate_groups" in saved_args:
            saved_degenerate_drop = bool(saved_args.get("drop_train_degenerate_groups"))
            if saved_degenerate_drop != bool(args.drop_train_degenerate_groups):
                print(
                    f"resume restored drop_train_degenerate_groups {bool(args.drop_train_degenerate_groups)} -> {saved_degenerate_drop} (训练集清洗是采样轨迹的一部分)"
                )
                args.drop_train_degenerate_groups = saved_degenerate_drop
        if "drop_train_degenerate_runs" in saved_args:
            saved_run_drop = bool(saved_args.get("drop_train_degenerate_runs"))
            if saved_run_drop != bool(args.drop_train_degenerate_runs):
                print(
                    f"resume restored drop_train_degenerate_runs {bool(args.drop_train_degenerate_runs)} -> {saved_run_drop} (训练集清洗是采样轨迹的一部分)"
                )
                args.drop_train_degenerate_runs = saved_run_drop
        saved_seed = saved_args.get("seed")
        if (
            isinstance(saved_seed, int)
            and (not isinstance(saved_seed, bool))
            and (saved_seed != args.seed)
        ):
            print(f"resume restored seed {args.seed} -> {saved_seed} (随机流是采样轨迹的一部分)")
            args.seed = saved_seed
        for key in ("early_stop_patience", "early_stop_min_delta"):
            saved_value = saved_args.get(key)
            if saved_value is not None and saved_value != getattr(args, key):
                print(
                    f"resume restored {key} {getattr(args, key)} -> {saved_value} (早停判定必须与存档口径一致)"
                )
                setattr(args, key, saved_value)
        saved_selection_metric = saved_args.get("selection_metric")
        if saved_selection_metric is not None and saved_selection_metric != args.selection_metric:
            print(
                f"resume restored selection_metric {args.selection_metric} -> {saved_selection_metric} (选型/早停必须与存档口径一致)"
            )
            args.selection_metric = saved_selection_metric
        saved_allow_tf32 = saved_args.get("allow_tf32")
        if isinstance(saved_allow_tf32, bool) and saved_allow_tf32 != args.allow_tf32:
            print(
                f"resume restored allow_tf32 {args.allow_tf32} -> {saved_allow_tf32} (数值精度是训练轨迹的一部分)"
            )
            args.allow_tf32 = saved_allow_tf32
        saved_threads = saved_args.get("torch_threads")
        if saved_threads is not None and saved_threads != args.torch_threads:
            try:
                configure_cpu_threads(saved_threads)
            except (RuntimeError, ValueError) as error:
                parser.error(f"resume 无法恢复检查点中的 CPU 线程数 {saved_threads!r}: {error}")
            print(
                f"resume restored torch_threads {args.torch_threads} -> {saved_threads} (CPU 归约顺序是训练轨迹的一部分)"
            )
            args.torch_threads = saved_threads
        elif saved_threads is None and args.torch_threads is not None:
            print(
                f"[repro] [warn] 检查点未固定 CPU 线程数，本次续跑显式固定为 {args.torch_threads}：原运行的归约顺序可能不同，严格复现请用全新目录从头训练。"
            )
        for key in ("grad_checkpoint", "compile"):
            saved_value = saved_args.get(key)
            if isinstance(saved_value, bool) and saved_value != getattr(args, key):
                print(
                    f"resume restored {key} {getattr(args, key)} -> {saved_value} (实现路径是训练轨迹的一部分)"
                )
                setattr(args, key, saved_value)
        saved_strict = saved_args.get("strict_determinism")
        if isinstance(saved_strict, bool) and saved_strict != args.strict_determinism:
            print(
                f"resume restored strict_determinism {args.strict_determinism} -> {saved_strict} (确定性检查口径必须与存档一致)"
            )
            args.strict_determinism = saved_strict
        saved_equivalence_margin = _finite_float(saved_args.get("equivalence_margin"))
        if (
            saved_equivalence_margin is not None
            and saved_equivalence_margin > 0.0
            and (saved_equivalence_margin != args.equivalence_margin)
        ):
            if _saved_equivalence_margin_was_declared(saved_args, out_dir):
                print(
                    f"resume restored equivalence_margin {args.equivalence_margin} -> {saved_equivalence_margin} (等价界是训练前预注册的一部分)"
                )
                args.equivalence_margin = saved_equivalence_margin
            elif bool(getattr(args, "equivalence_margin_explicit", False)):
                # 原运行只是 argparse 默认值 0.01（未声明），本次续跑显式
                # 给出新等价界：保留本次显式值，不能把旧默认值恢复进来再
                # 被记为「训练前声明」。等价界是分析口径，不影响已训练轨迹。
                print(
                    f"[equiv] [warn] 检查点原运行的等价界 {saved_equivalence_margin:g} 只是命令行默认值（未预注册），"
                    f"本次续跑显式给出 {args.equivalence_margin:g}：保留本次显式值（等价界是分析口径，不影响已训练轨迹）"
                )
        configure_cuda_precision(args.allow_tf32)
    restored_seed_error = _preregistration_restored_seed_error(args)
    if restored_seed_error is not None:
        parser.error(restored_seed_error)
    restored_mode_error = _preregistration_restored_mode_error(args)
    if restored_mode_error is not None:
        parser.error(restored_mode_error)
    if args.selection_metric is None:
        if args.primary_metric in _SELECTION_METRIC_KEYS:
            args.selection_metric = args.primary_metric
        else:
            args.selection_metric = "val_loss"
    if args.primary_metric is not None and args.selection_metric != args.primary_metric:
        print(
            f"[selection] [warn] 预注册主指标为 {args.primary_metric}，但 checkpoint 选型/早停使用 {args.selection_metric}：最终模型不是按假设的判定口径选出的。若该指标无法在周期验证计算，考虑改预注册指标或显式声明 --selection-metric。"
        )
    elif args.selection_metric != "val_loss":
        print(f"[selection] 选型/早停指标为 {args.selection_metric}（不是 val_loss）")
    try:
        cfg.validate()
    except ValueError as error:
        parser.error(f"模型结构/损失配置无效: {error}")
    for shift_flag, shift_value in (
        ("--max-byte-shift", args.max_byte_shift),
        ("--max-bigram-shift", args.max_bigram_shift),
        ("--max-conditional-shift", args.max_conditional_shift),
    ):
        if shift_value is None:
            continue
        if not math.isfinite(shift_value) or shift_value < 0.0 or shift_value > 1.0:
            parser.error(f"{shift_flag} 必须是 [0, 1] 内的有限数")
    try:
        group_separator_bytes, time_evidence = data_protocol_cli_setup(args)
    except ValueError as error:
        parser.error(str(error))
    try:
        data_methodology_audit_kwargs(args)
    except ValueError as error:
        parser.error(f"数据处理方法论审计参数无效: {error}")
    args.cost_profile = mode_cost_profile(cfg)
    protocol_state = {
        "lr_schedule": str(getattr(args, "lr_schedule", "cosine")),
        "batch_size": int(args.batch_size),
        "steps": int(args.steps),
        "stable_steps": int(
            args.steps if getattr(args, "wsd_stable_steps", None) is None else args.wsd_stable_steps
        ),
        "document_masks": bool(cfg.document_masks),
        "save_at_steps": list(getattr(args, "save_at_steps", None) or []),
    }
    args.paper_protocol_state = protocol_state
    args.paper_fidelity = paper_fidelity_report(cfg, protocol_state)
    fidelity = args.paper_fidelity
    if fidelity.get("is_full_reproduction"):
        print(f"""[paper] 架构与 3.1 节协议均对齐论文披露口径（单元 {fidelity["cell"]}）""")
    elif not fidelity.get("architecture_faithful"):
        print(
            "[paper][warn] 当前配置不是论文附录 A 的忠实复现：" + ", ".join(fidelity["deviations"])
        )
    elif not fidelity.get("protocol_faithful"):
        print(
            "[paper][warn] 架构对齐论文，但训练协议仍有偏离："
            + ", ".join((name for name in fidelity["deviations"] if name.startswith("protocol_")))
        )
    budget = fidelity.get("budget_audit")
    if isinstance(budget, dict):
        measured = budget["measured"]
        print(
            f"""[paper] 预算审计：FLOPs 比 {measured["flops_ratio_vs_base"]:.3f}（论文 {budget["paper"]["flops_ratio"]}），KV 比 {measured["kv_ratio_vs_base"]:.3f}（论文 {budget["paper"]["kv_ratio"]}），S={measured["compute_equivalent_sparsity"] * 100:.1f}%（论文 {budget["paper"]["compute_equivalent_sparsity"] * 100:.1f}%）"""
        )
    budget_baseline = (
        args.budget_match
        if args.budget_match is not None
        else "base"
        if cfg.mode != "base"
        else "smelt"
    )
    if budget_baseline not in Config.MODEL_MODES:
        parser.error("--budget-match 必须是模型模式之一: " + ", ".join(sorted(Config.MODEL_MODES)))
    if not math.isfinite(args.budget_tolerance) or args.budget_tolerance <= 0.0:
        parser.error("--budget-tolerance 必须是有限正数")
    budget_report = budget_match_report(cfg, budget_baseline, args.budget_tolerance)
    args.budget_match_report = budget_report
    print(
        f"""[budget] 解析口径：每 token FLOPs {budget_report["candidate_flops_per_token"]:,} vs {budget_report["baseline_flops_per_token"]:,} ({budget_baseline})，比例 {budget_report["flops_ratio"]:.3f}"""
    )
    if args.budget_match is not None:
        search = budget_report.get("search")
        if not budget_report["matched"]:
            hint = ""
            if isinstance(search, dict):
                if search.get("kind") == "k2":
                    hint = f"""；按完整计算图最接近预算的 k2={search["recommended_k2"]}（比例 {search["flops_ratio_at_recommendation"]:.3f}）"""
                elif search.get("kind") == "k1_k2":
                    hint = f"""；按完整计算图最接近预算的 k1={search["recommended_k1"]}, k2={search["recommended_k2"]}（比例 {search["flops_ratio_at_recommendation"]:.3f}）"""
            parser.error(
                f"""--budget-match 未通过：候选模式与 {budget_baseline} 的解析 FLOPs 比例为 {budget_report["flops_ratio"]:.3f}，超出 ±{args.budget_tolerance:.0%} 的允许误差"""
                + hint
                + "。仅令 k1*k2≈2*top_k 会漏掉第一阶段成本，不是充分的预算匹配；请调整 k1/k2/宽度后重跑"
            )
    try:
        dataset = build_byte_dataset(args, cfg.seq_len, group_separator_bytes, device=device)
    except (OSError, ValueError) as error:
        parser.error(f"数据管线初始化失败: {error}")
    if args.evaluate_test and (not dataset.has_test):
        parser.error("--evaluate-test 需要有效的测试集：请设置正的 --test-fraction 且语料足够长")
    args.data_sha256 = dataset.data_sha256
    args.data_bytes = dataset.num_bytes
    args.data_val_fraction = dataset.val_fraction
    args.data_test_fraction = dataset.test_fraction
    args.data_split_sha256 = dict(dataset.split_sha256)
    args.data_effective_train_sha256 = dataset.effective_train_sha256
    args.data_doc_weighting_sha256 = (
        dataset.doc_weighting.get("effective_weights_sha256")
        if dataset.doc_weighting is not None
        else None
    )
    args.data_split_isolation = dict(dataset.split_isolation)
    if args.preregistration is not None:
        data_preregistration_error = preregistration_data_error(
            args, preregistration_payload, dataset
        )
        if data_preregistration_error is not None:
            parser.error(data_preregistration_error)
        if args.data_plan is not None:
            plan_differences = data_plan_differences(
                preregistration_payload.get("data"),
                args.data_plan_payload["preregistration_data_block"],
            )
            if plan_differences:
                print("[data-plan] 预注册 data 块与冻结数据计划不一致：")
                for plan_difference in plan_differences:
                    print(
                        f"  - {plan_difference.get('field')}：声明 {plan_difference.get('declared')!r}，计划 {plan_difference.get('expected')!r}（{plan_difference.get('reason')}）"
                    )
                parser.error(
                    "--data-plan 核对未通过：预注册声明的数据协议与冻结数据计划不一致；数据协议不能在冻结后被替换，如需新协议请重新生成数据计划并重新预注册"
                )
            if isinstance(getattr(args, "preregistration_record", None), dict):
                args.preregistration_record["data_plan"] = {
                    "path": str(args.data_plan),
                    "sha256": _sha256_file(Path(args.data_plan)),
                    "plan_id": str(args.data_plan_payload["plan_id"]),
                    "verified": True,
                }
            print(
                f"[data-plan] 数据协议核对通过：plan_id={str(args.data_plan_payload['plan_id'])[:12]}... 与预注册 data 块逐项一致"
            )
        if isinstance(getattr(args, "preregistration_record", None), dict):
            args.preregistration_record.update(
                {
                    "data_sha256": dataset.data_sha256,
                    "data_split_sha256": dict(dataset.split_sha256),
                    "data_split_policy": args.split_policy,
                    "data_val_fraction": dataset.val_fraction,
                    "data_test_fraction": dataset.test_fraction,
                    "data_group_separator": args.group_separator,
                    "run_mode": getattr(args, "mode", None),
                    "run_seed": getattr(args, "seed", None),
                    "run_seeds": getattr(args, "seeds", None),
                    "data_verified": True,
                }
            )
        print(
            f"[prereg] 数据协议核对通过：语料 {dataset.data_sha256[:12]}...，切分 {args.split_policy}，val/test={dataset.val_fraction:g}/{dataset.test_fraction:g}"
        )
    args.data_entity_audit = None
    if args.entity_manifest is not None:
        try:
            entity_audit = audit_entity_manifest(
                bytes(dataset._raw),
                group_separator_bytes,
                dataset.split_bounds,
                args.entity_manifest,
            )
        except (OSError, ValueError) as error:
            parser.error(f"--entity-manifest 无效: {error}")
        if not entity_audit.get("available"):
            parser.error(
                "--entity-manifest 需要 --group-separator：没有群组边界就无法把实体清单映射到 split，实体隔离审计无法执行"
                + (f"""（{entity_audit.get("reason")}）""" if entity_audit.get("reason") else "")
            )
        args.data_entity_audit = entity_audit
        if entity_audit.get("cross_split_entities"):
            message = f"""实体清单显示 {entity_audit["cross_split_entities"]} 个实体同时出现在多个 split：分隔符只保证连续片段完整，不保证实体隔离；同一用户/作者/文档版本的非相邻片段仍会泄露"""
            if args.allow_entity_overlap:
                print("[data] [warn] " + message)
            else:
                parser.error(
                    message
                    + "。请重新切分/剔除跨界实体，或显式加 --allow-entity-overlap（会写入配置）"
                )
        elif not entity_audit.get("coverage_complete", True):
            print(
                f"[data] [warn] 实体审计不完整：{entity_audit.get('uncovered_groups')} 个群组落在全部 split 区间之外，其中涉及 {entity_audit.get('entities_with_uncovered_groups')} 个实体的归属无法判定；请核对 split_bounds 与实际切分"
            )
        else:
            print(f"""[data] 实体审计通过：{entity_audit.get("entities")} 个实体均未跨 split""")
    data_change_error = resume_data_change_error(saved_data_sha256, dataset.data_sha256)
    if data_change_error is not None:
        parser.error(data_change_error)
    split_change_error = resume_split_change_error(saved_data_split_sha256, dataset.split_sha256)
    if split_change_error is not None:
        parser.error(split_change_error)
    elif saved_data_sha256 is not None and saved_data_split_sha256 is None:
        print(
            "resume checkpoint predates per-split content fingerprints; 仅凭整体 sha256 与比例无法确认 train/val/test 的实际字节段未变"
        )
    effective_train_change_error = resume_effective_train_change_error(
        saved_data_effective_train_sha256, dataset.effective_train_sha256
    )
    if effective_train_change_error is not None:
        parser.error(effective_train_change_error)
    elif saved_data_sha256 is not None and saved_data_effective_train_sha256 is None:
        print(
            "resume checkpoint predates the effective train fingerprint; 仅凭 split 指纹与清洗开关无法确认清洗剔除区间未变"
        )
    doc_weighting_change_error = resume_doc_weighting_change_error(
        saved_data_doc_weighting_sha256, getattr(args, "data_doc_weighting_sha256", None)
    )
    if doc_weighting_change_error is not None:
        parser.error(doc_weighting_change_error)
    elif (
        saved_data_sha256 is not None
        and saved_data_doc_weighting_sha256 is None
        and dataset.doc_weighting is not None
    ):
        print(
            "resume checkpoint predates the doc weighting fingerprint; 无法核对检查点的文档加权采样协议是否与当前 --doc-weights 一致"
        )
    isolation_change_error = resume_split_isolation_change_error(
        saved_data_split_isolation, dataset.split_isolation
    )
    if isolation_change_error is not None:
        parser.error(isolation_change_error)
    elif saved_data_sha256 is not None and saved_data_split_isolation is None:
        print(
            "resume checkpoint predates the temporal split isolation record; 仅凭 split 内容指纹无法确认边界顺序与绝对位置未变"
        )


def _MAIN_part_004():
    global \
        advisory, \
        base_lr, \
        base_lrs, \
        baseline_tuning_record, \
        best_selection_step, \
        best_selection_value, \
        card_line, \
        card_path, \
        config_sanity_result, \
        cuda_rng_state, \
        curve_baseline_loss, \
        curve_records, \
        data_audit, \
        data_card, \
        data_protocol_check, \
        decay_params, \
        early_stopped, \
        effective_weight_decay, \
        embedding_params, \
        entry_ambiguous, \
        entry_mentions, \
        entry_unverifiable, \
        error, \
        evals_without_improvement, \
        failure, \
        fused_adamw, \
        group, \
        last_curve_status, \
        last_curve_warning_flags, \
        lineage_path, \
        lineage_record, \
        lineage_written, \
        lr_lambda, \
        metrics_path, \
        mismatch, \
        model, \
        n_params, \
        no_decay_params, \
        optimizer, \
        param, \
        param_groups, \
        prior_analysis, \
        prior_flags, \
        prior_status, \
        probe, \
        provenance_error, \
        python_rng_state, \
        recent_grad_norms, \
        reference_baselines, \
        reference_window, \
        repeat_index, \
        repeated_result, \
        reproducibility, \
        rng_payload, \
        run_metadata, \
        run_sanity, \
        sanity_record, \
        sanity_reports, \
        sanity_result, \
        sanity_run_metadata, \
        sanity_tracking, \
        saved_base_lr, \
        saved_eval_batches, \
        saved_eval_bootstrap, \
        saved_eval_bootstrap_block, \
        saved_eval_interval, \
        saved_grad_clip, \
        saved_periodic_auc, \
        saved_scheduler, \
        saved_strict, \
        saved_threads, \
        saved_warmup, \
        scale_guard, \
        scheduler, \
        seed_overlap, \
        selected_model_path, \
        start_step, \
        torch_rng_state, \
        tracking_provenance, \
        train_generator, \
        train_generator_state, \
        tuning_path, \
        tuning_payload, \
        unigram_macro_nll
    if saved_data_sha256 is not None and (
        saved_data_val_fraction is None or saved_data_test_fraction is None
    ):
        print(
            "resume checkpoint predates the train/val/test split; 数据划分位置可能与原运行不同，采样轨迹不再一致"
        )
    elif saved_data_sha256 is not None and (
        saved_data_val_fraction != dataset.val_fraction
        or saved_data_test_fraction != dataset.test_fraction
    ):
        print(
            f"resume data split fractions changed (val {saved_data_val_fraction} -> {dataset.val_fraction}, test {saved_data_test_fraction} -> {dataset.test_fraction}); 采样轨迹与原运行不再一致"
        )
    data_protocol_check = probe_data_pipeline(dataset, device, args=args)
    if data_protocol_check["ok"]:
        print(
            "[data-protocol] 数据管线检查通过：训练批采样与固定评估窗口的 (x, y) 均与原始字节切片逐位一致"
        )
    else:
        print("[data-protocol] FAILED: 数据管线存在实质错误，在问题排除前拒绝开始训练：")
        for failure in data_protocol_check["failures"]:
            print(f"  - {failure}")
        raise SystemExit(
            "数据管线检查未通过：请先检查输入/标签错位、切分越界或不可复现的采样逻辑，再开始全量训练。"
        )
    baseline_tuning_record = None
    if args.baseline_tuning_from is not None:
        tuning_path = Path(args.baseline_tuning_from)
        try:
            tuning_payload = load_baseline_tuning(tuning_path)
        except ValueError as error:
            parser.error(f"--baseline-tuning-from 无效: {error}")
        provenance_error = baseline_tuning_provenance_error(
            tuning_payload,
            mode=cfg.mode,
            lr=args.lr,
            steps=args.steps,
            data_sha256=dataset.data_sha256,
            batch_size=args.batch_size,
            protocol=build_comparison_protocol(cfg, args),
        )
        if provenance_error is not None:
            parser.error("--baseline-tuning-from 与本次训练不一致: " + provenance_error)
        baseline_tuning_record = baseline_tuning_provenance_record(tuning_payload, str(tuning_path))
        print(
            f"""[baseline-tuning] 基线调参来源已核对: mode={baseline_tuning_record["mode"]}, winner lr={format(float(baseline_tuning_record["winner_lr"]), "g")}, metric={baseline_tuning_record["metric"]}"""
        )
        seed_overlap = tuning_seed_overlap_report(
            [
                {
                    "run": str(out_dir),
                    "mode": cfg.mode,
                    "seed": args.seed,
                    "baseline_tuning": baseline_tuning_record,
                }
            ]
        )
        for advisory in seed_overlap["advisories"]:
            print("[baseline-tuning] [warn] " + str(advisory))
    data_audit = audit_data_splits(
        dataset,
        include_test=False,
        cache_scans=args.evaluate_test,
        **data_methodology_audit_kwargs(args),
        args=args,
    )
    print_data_audit(data_audit)
    data_card = None
    if any(
        getattr(args, flag_name, None)
        for flag_name in (
            "export_data_lineage",
            "export_data_lineage_dot",
            "export_data_lineage_mermaid",
        )
    ):
        lineage_record = build_data_lineage(dataset, args)
        lineage_written = export_data_lineage_all(
            lineage_record,
            getattr(args, "export_data_lineage", None),
            getattr(args, "export_data_lineage_dot", None),
            getattr(args, "export_data_lineage_mermaid", None),
        )
        for lineage_path in lineage_written:
            print(
                f"[data] 数据血缘已导出: {lineage_path}（schema={lineage_record['schema']}，nodes={len(lineage_record.get('nodes') or [])}, edges={len(lineage_record.get('edges') or [])}）"
            )
    if getattr(args, "data_card", False):
        data_card = build_data_card(dataset, args, data_audit)
        for card_line in print_data_card_summary(data_card):
            print(card_line)
        card_path = out_dir / "data_card.json"
        card_path.write_text(json.dumps(data_card, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[data] 数据卡已写入: {card_path}")
    if not args.allow_data_leakage and (not enforce_data_leakage_gate(data_audit, "train/val")):
        raise SystemExit(
            "跨 split 泄露检查未通过：请先清洗数据（用 --group-separator/--deduplicate-train-groups 去掉重复内容），或确认不是泄露后显式传 --allow-data-leakage。"
        )
    if args.allow_data_leakage and data_audit.get("leakage_violations"):
        print(
            "[data] [warn] 已通过 --allow-data-leakage 显式豁免跨 split 泄露拦截；本次结果不能作为无泄露证据。"
        )
    if not args.allow_eval_duplicates and (
        not enforce_evaluation_duplicate_gate(data_audit, "train/val")
    ):
        raise SystemExit(
            "评估集重复样本检查未通过：请先去重后重新切分，或确认重复属于目标分布后显式传 --allow-eval-duplicates。"
        )
    if args.allow_eval_duplicates and data_audit.get("evaluation_violations"):
        print(
            "[data] [warn] 已通过 --allow-eval-duplicates 显式豁免评估集重复样本拦截；评估区间可能偏窄。"
        )
    if args.strict_data_audit and (not enforce_strict_data_audit(data_audit, "train/val")):
        raise SystemExit(
            "严格数据审计未通过：请先清洗数据（去重、修编码、修正群组划分），或去掉 --strict-data-audit 仅保留警告。"
        )
    data_audit["distribution_shift_gate"] = {
        "max_byte_js": args.max_byte_shift,
        "max_bigram_js": args.max_bigram_shift,
        "max_conditional_js": args.max_conditional_shift,
    }
    if not enforce_distribution_shift_gate(
        data_audit,
        max_byte_js=args.max_byte_shift,
        max_bigram_js=args.max_bigram_shift,
        max_conditional_js=args.max_conditional_shift,
        context="train/val",
    ):
        raise SystemExit(
            "分布偏移检查未通过：请先检查切分/时间顺序与评估口径，或显式放宽/去掉 --max-byte-shift / --max-bigram-shift / --max-conditional-shift。"
        )
    if args.statistical_baseline:
        run_statistical_baseline(
            args,
            dataset,
            out_dir,
            device,
            data_audit,
            data_protocol_check,
            data_card=data_card,
        )
        raise _SC_RETURN(None)
    reference_baselines = compute_reference_baselines(
        dataset, args.batch_size, args.eval_batches, torch.device("cpu"), split="val"
    )
    reference_window = (args.batch_size, args.eval_batches)
    print(
        f"""[reference] uniform val_loss={reference_baselines["uniform_loss"]:.4f} (= ln 256), unigram val_loss={reference_baselines["unigram_loss"]:.4f}, unigram token_accuracy={reference_baselines["unigram_token_accuracy"]:.4f}（类别不平衡下解读 accuracy 的参考下界）"""
    )
    # CIs computed by part_012_group_bootstrap (window-level bootstrap)
    unigram_macro_nll = reference_baselines.get("unigram_macro_nll")
    if isinstance(unigram_macro_nll, (int, float)):
        print(
            f"""[reference] 类平衡似然参考：uniform macro_nll={reference_baselines["uniform_macro_nll"]:.4f} (= ln 256), unigram macro_nll={float(unigram_macro_nll):.4f}（按出现类等权的 NLL；频率加权的 val_loss 几乎只反映高频字节，稀有字节的表现看这一项）"""
        )
    if args.hypothesis is not None and args.hypothesis.strip():
        print(
            f"[hypothesis] {args.hypothesis.strip()}"
            + (f" (rq={args.rq.strip()})" if args.rq is not None and args.rq.strip() else "")
        )
        entry_mentions = hypothesis_metric_mentions(args.hypothesis)
        entry_unverifiable = hypothesis_metric_unverifiable(
            entry_mentions,
            routing_available=False
            if args.mode == "dense" or args.statistical_baseline or args.skip_routing_analysis
            else None,
        )
        if not entry_mentions:
            print(
                "[hypothesis] [warn] 假设未写明判定指标（如验证损失 / macro F1 / PR-AUC / 召回率）：无法与评估口径对齐，事后 --compare 也无法判定成败；建议写出「依据什么指标、预期改善多少」"
            )
        elif entry_unverifiable:
            print(
                "[hypothesis] [warn] 假设提到的判定指标当前不可判定: "
                + ", ".join(entry_unverifiable)
                + "（路由诊断类指标需要该运行有 routing_analysis；dense 基线或 --skip-routing-analysis 时无法核对）"
            )
        else:
            entry_ambiguous = hypothesis_ambiguous_averaging_metrics(
                args.hypothesis, entry_mentions
            )
            if entry_ambiguous:
                print(
                    "[hypothesis] [warn] 假设提到的 "
                    + ", ".join(entry_ambiguous)
                    + " 未注明平均口径（macro / micro / weighted 三者结果可能差异很大）：请写明判定口径，并与 --primary-metric / --compare-metric 保持一致"
                )
        if entry_mentions and (not args.primary_metric):
            print(
                f"[hypothesis] [warn] 未用 --primary-metric 预注册主判定指标：事后 --compare 可以任选 {len(COMPARISON_METRIC_KEYS)} 个指标中的一个，指标选择偏差无法从记录上排除；建议训练前声明主指标（可选加 --hypothesis-direction / --hypothesis-min-effect）"
            )
    run_sanity = args.sanity_only or (args.resume is None and (not args.skip_sanity_check))
    sanity_result = None
    sanity_record = None
    if run_sanity:
        print(
            f"[sanity] 过拟合小批量检查: batch_size={args.sanity_batch_size}, steps={args.sanity_steps}, lr={args.sanity_lr}, repeats={args.sanity_repeats}, grad_checkpoint={args.grad_checkpoint}, loss<={args.sanity_loss_threshold} 或 acc>={args.sanity_acc_threshold}, 且 loss 相对初始值下降>={args.sanity_min_loss_reduction:.1%}"
        )
        sanity_reports = []
        for repeat_index in range(args.sanity_repeats):
            if repeat_index > 0:
                print(
                    f"[sanity] 复现性重复 {repeat_index + 1}/{args.sanity_repeats}（同模型、同批次、同种子）"
                )
            repeated_result = run_sanity_overfit(
                cfg,
                dataset,
                device,
                amp_dtype=amp_dtype,
                batch_size=args.sanity_batch_size,
                steps=args.sanity_steps,
                lr=args.sanity_lr,
                loss_threshold=args.sanity_loss_threshold,
                acc_threshold=args.sanity_acc_threshold,
                min_relative_improvement=args.sanity_min_loss_reduction,
                seed=args.seed,
                grad_checkpoint=args.grad_checkpoint,
                strict_determinism=args.strict_determinism,
            )
            sanity_reports.append(repeated_result)
            if not repeated_result["passed"]:
                break
        sanity_result = sanity_reports[0]
        reproducibility = sanity_repeat_report(sanity_reports)
        sanity_result["reproducibility"] = reproducibility
        if reproducibility["identical"] is False:
            sanity_result["passed"] = False
            print(
                "[sanity] FAILED: 同一配置 / 同一种子的重复运行结果不一致（同一台机器上不可复现）。差异项："
            )
            for mismatch in reproducibility["mismatches"]:
                print(
                    f"""  - repeat {mismatch["repeat"]} {mismatch["key"]}: {mismatch["first"]!r} != {mismatch["repeat_value"]!r}"""
                )
            print(
                "这通常意味着仍有未固定的随机源、非确定性算子（可加 --strict-determinism 定位）、异步执行顺序或 CUDA 精度设置差异；在解释清楚之前不要开始全量训练。"
            )
        elif reproducibility["identical"] is True:
            print(
                f"""[sanity] 复现性检查通过：{reproducibility["repeats"]} 次同种子运行的初始/最终损失、准确率与梯度范数逐位一致"""
            )
        sanity_record = {"step": "sanity", **sanity_result}
        if sanity_result["passed"]:
            print(
                f"""[sanity] PASSED: final total_loss={sanity_result["final_total_loss"]:.4f}, final lm_loss={sanity_result["final_lm_loss"]:.4f}, token_acc={sanity_result["final_token_accuracy"]:.4f}"""
            )
            # CIs computed by part_012_group_bootstrap (window-level bootstrap)
        elif reproducibility["identical"] is not False:
            if not sanity_result.get("data_sampling_uses_explicit_generator", True):
                print(
                    "[sanity] FAILED: 数据采样消耗了 torch 全局 RNG（未完全使用传入的 torch.Generator）。同一份数据会随模型初始化等其他全局随机消耗的顺序漂移，同种子难以稳定复现；请先修正数据管线的随机源再开始全量训练。"
                )
            elif not sanity_result.get("optimizer_coverage_ok", True):
                print(
                    "[sanity] FAILED: 优化器未覆盖全部可训练参数（或参数被重复加入多个 param group），这些参数会一直停在初始值；请先修正 optimizer 的参数列表再开始全量训练。"
                )
            elif not sanity_result.get("parameter_update_ok", True):
                print(
                    "[sanity] FAILED: 第一步 optimizer.step 未改变任何非专家参数；请检查学习率是否为 0、参数是否被冻结或 GradScaler 是否跳过了更新。"
                )
            elif not sanity_result.get("gradient_flow_ok", True):
                print(
                    "[sanity] FAILED: 梯度检查未通过（缺失/全零/非有限梯度或损失未连入计算图），具体失败项见上方 [sanity] 梯度检查与排查建议；请先修复反向传播路径再开始全量训练。"
                )
            else:
                print(
                    f"""[sanity] FAILED: 模型未能在小批量上过拟合 (initial total_loss={sanity_result["initial_total_loss"]}, final total_loss={sanity_result["final_total_loss"]:.4f}, token_acc={sanity_result["final_token_accuracy"]:.4f}, relative_reduction={sanity_result["loss_reduction"]})。这通常意味着梯度没有反向传播、损失计算错误、优化器或学习率配置有严重问题；请先排查再开始全量训练。确需跳过可用 --skip-sanity-check。"""
                )
                # CIs computed by part_012_group_bootstrap (window-level bootstrap)
    if args.sanity_only or (sanity_result is not None and (not sanity_result["passed"])):
        sanity_run_metadata = collect_run_metadata(device)
        write_run_config(
            out_dir,
            cfg,
            args,
            n_params=int(sanity_result["n_params"]),
            run_metadata=sanity_run_metadata,
            sanity_result=sanity_result,
            data_audit=data_audit,
            reference_baselines=reference_baselines,
            baseline_tuning=baseline_tuning_record,
            data_protocol_check=data_protocol_check,
            dataset=dataset,
            init_fingerprints=None,
            data_card=data_card,
        )
        if args.resume is None:
            sanity_tracking = load_tracking_provenance(out_dir)
            write_jsonl_record(
                out_dir / "metrics.jsonl",
                {
                    "step": "reference_baselines",
                    **tracking_header_fields(
                        args,
                        dataset,
                        sanity_run_metadata,
                        run_started_utc=sanity_tracking.get("run_started_utc"),
                        comparison_protocol_sha256=sanity_tracking.get(
                            "comparison_protocol_sha256"
                        ),
                    ),
                    **reference_baselines,
                },
                append=False,
            )
        write_jsonl_record(out_dir / "metrics.jsonl", sanity_record, append=True)
        print(json.dumps({"sanity_check": sanity_result}, ensure_ascii=False))
        if not sanity_result["passed"]:
            raise SystemExit(1)
        raise _SC_RETURN(None)
    set_seed(args.seed, strict_determinism=args.strict_determinism)
    model = LanguageModel(cfg).to(device)
    model.grad_checkpoint = args.grad_checkpoint
    decay_params = []
    no_decay_params = []
    for param in model.parameters():
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    embedding_params = (model.token_embedding.weight, model.position_embedding.weight)
    decay_params = [p for p in decay_params if all((p is not emb for emb in embedding_params))]
    no_decay_params.extend(embedding_params)
    param_groups = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    probe = torch.zeros(1, device=device, requires_grad=True)
    probe.grad = torch.zeros_like(probe)
    try:
        torch.optim.AdamW([probe], lr=args.lr, fused=True).step()
        fused_adamw = True
    except (RuntimeError, TypeError):
        fused_adamw = False
    try:
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=fused_adamw,
            foreach=not fused_adamw,
        )
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    if rng_payload is not None:
        model.load_state_dict(rng_payload["model"])
        rng_payload.pop("model", None)
        optimizer.load_state_dict(rng_payload["optimizer"])
        rng_payload.pop("optimizer", None)
        start_step = int(rng_payload.get("step", 0))
        if "step" not in rng_payload:
            print("legacy checkpoint has no step; resuming from step 0")
        if scaler is not None and rng_payload.get("scaler") is not None:
            scaler.load_state_dict(rng_payload["scaler"])
            rng_payload.pop("scaler", None)
        train_generator_state = rng_payload.get("train_generator_state")
        if train_generator_state is not None:
            train_generator_state = train_generator_state.cpu()
        torch_rng_state = rng_payload.get("torch_rng_state")
        if torch_rng_state is not None:
            torch.set_rng_state(torch_rng_state.cpu())
        python_rng_state = rng_payload.get("python_rng_state")
        if python_rng_state is not None:
            random.setstate(python_rng_state)
        cuda_rng_state = rng_payload.get("cuda_rng_state")
        if cuda_rng_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng_state])
        _restore_numpy_rng_state(rng_payload.get("numpy_rng_state"))
        # 本仓库写出的检查点总是带全部随机数状态；旧版或外部生成的
        # 检查点可能缺其中几项。缺失时上面各分支静默跳过，续跑沿用
        # 当前播种的随机流，轨迹与不中断的同参数运行不同——而 step /
        # scheduler 缺失都有提示，逐位续跑所依赖的 RNG 状态缺失却
        # 没有任何说明。（cuda_rng_state 在 CPU 上合法为空，不计入。）
        missing_rng_states = [
            key
            for key in (
                "train_generator_state",
                "torch_rng_state",
                "python_rng_state",
                "numpy_rng_state",
            )
            if rng_payload.get(key) is None
        ]
        if missing_rng_states:
            print(
                "[repro] [warn] 检查点缺少随机数状态 "
                + ", ".join(missing_rng_states)
                + "：续跑将从当前播种的随机流继续，训练轨迹不保证与不中断的"
                "同参数运行逐位一致，该续跑段不能作为逐位复现证据"
            )
    else:
        train_generator_state = None
    if rng_payload is not None:
        saved_scheduler = rng_payload.get("scheduler")
        if saved_scheduler is not None:
            base_lrs = saved_scheduler["base_lrs"]
        else:
            saved_base_lr = rng_payload.get("args", {}).get("lr", args.lr)
            base_lrs = [saved_base_lr for _ in optimizer.param_groups]
            print(f"legacy checkpoint has no scheduler state; restored base lr {saved_base_lr}")
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr
        if args.lr != base_lrs[0]:
            print(f"resume restored lr {args.lr} -> {base_lrs[0]} (基础 lr 由检查点调度状态决定)")
            args.lr = base_lrs[0]
    if rng_payload is not None:
        effective_weight_decay = optimizer.param_groups[0]["weight_decay"]
        if args.weight_decay != effective_weight_decay:
            print(
                f"resume restored weight_decay {args.weight_decay} -> {effective_weight_decay} (weight_decay 由优化器状态决定)"
            )
            args.weight_decay = effective_weight_decay
        saved_warmup = rng_payload.get("args", {}).get("warmup_steps")
        if saved_warmup is not None and saved_warmup != args.warmup_steps:
            print(
                f"resume restored warmup_steps {args.warmup_steps} -> {saved_warmup} (warmup 是 LR 调度定义的一部分)"
            )
            args.warmup_steps = saved_warmup
        saved_grad_clip = rng_payload.get("args", {}).get("grad_clip")
        if saved_grad_clip is not None and saved_grad_clip != args.grad_clip:
            print(
                f"resume restored grad_clip {args.grad_clip} -> {saved_grad_clip} (grad_clip 决定优化轨迹)"
            )
            args.grad_clip = saved_grad_clip
        saved_eval_batches = rng_payload.get("args", {}).get("eval_batches")
        if saved_eval_batches is not None and saved_eval_batches != args.eval_batches:
            print(
                f"resume restored eval_batches {args.eval_batches} -> {saved_eval_batches} (验证窗口集合由 batch_size*eval_batches 决定)"
            )
            args.eval_batches = saved_eval_batches
        saved_eval_interval = rng_payload.get("args", {}).get("eval_interval")
        if saved_eval_interval is not None and saved_eval_interval != args.eval_interval:
            print(
                f"resume restored eval_interval {args.eval_interval} -> {saved_eval_interval} (周期验证步点是验证协议的一部分)"
            )
            args.eval_interval = saved_eval_interval
        saved_eval_bootstrap = rng_payload.get("args", {}).get("eval_bootstrap")
        if (
            isinstance(saved_eval_bootstrap, int)
            and (not isinstance(saved_eval_bootstrap, bool))
            and (saved_eval_bootstrap >= 0)
            and (saved_eval_bootstrap != args.eval_bootstrap)
        ):
            print(
                f"resume restored eval_bootstrap {args.eval_bootstrap} -> {saved_eval_bootstrap} (bootstrap 次数是评估协议的一部分)"
            )
            args.eval_bootstrap = saved_eval_bootstrap
        saved_eval_bootstrap_block = rng_payload.get("args", {}).get("eval_bootstrap_block")
        if (
            isinstance(saved_eval_bootstrap_block, int)
            and (not isinstance(saved_eval_bootstrap_block, bool))
            and (saved_eval_bootstrap_block > 0)
            and (saved_eval_bootstrap_block != args.eval_bootstrap_block)
        ):
            print(
                f"resume restored eval_bootstrap_block {args.eval_bootstrap_block} -> {saved_eval_bootstrap_block} (bootstrap 重采样单位是评估协议的一部分)"
            )
            args.eval_bootstrap_block = saved_eval_bootstrap_block
        saved_periodic_auc = rng_payload.get("args", {}).get("periodic_auc")
        # CIs computed by part_012_group_bootstrap (window-level bootstrap)
        if isinstance(saved_periodic_auc, bool) and saved_periodic_auc != bool(args.periodic_auc):
            print(
                f"resume restored periodic_auc {bool(args.periodic_auc)} -> {saved_periodic_auc} (周期排序指标是评估协议的一部分)"
            )
            args.periodic_auc = saved_periodic_auc
            # CIs computed by part_012_group_bootstrap (window-level bootstrap)
        saved_strict = rng_payload.get("args", {}).get("strict_determinism")
        if saved_strict is not None and bool(saved_strict) != bool(args.strict_determinism):
            print(
                f"resume restored strict_determinism {args.strict_determinism} -> {saved_strict} (确定性实现开关是数值环境的一部分)"
            )
            args.strict_determinism = bool(saved_strict)
            torch.use_deterministic_algorithms(True, warn_only=not args.strict_determinism)
        saved_threads = rng_payload.get("args", {}).get("torch_threads")
        if saved_threads is not None and saved_threads != args.torch_threads:
            print(
                f"resume restored torch_threads {args.torch_threads} -> {saved_threads} (CPU 线程数影响浮点归约顺序)"
            )
            args.torch_threads = saved_threads
            configure_cpu_threads(saved_threads)
    scheduler = build_lr_schedule_from_args(optimizer, args, start_step=start_step)
    if rng_payload is not None and rng_payload.get("scheduler") is not None:
        scheduler.load_state_dict(rng_payload["scheduler"])
        for group, base_lr, lr_lambda in zip(
            optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas
        ):
            group["lr"] = base_lr * lr_lambda(scheduler.last_epoch)
        scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
    if rng_payload is not None:
        del rng_payload
    if reference_window != (args.batch_size, args.eval_batches):
        reference_baselines = compute_reference_baselines(
            dataset, args.batch_size, args.eval_batches, torch.device("cpu"), split="val"
        )
    train_generator = torch.Generator().manual_seed(args.seed)
    if train_generator_state is not None:
        train_generator.set_state(train_generator_state)
    if args.compile:
        model = torch.compile(model, dynamic=False)
    n_params = sum((p.numel() for p in model.parameters()))
    print(f"mode={cfg.mode} params={n_params:,}")
    print(f"device={device} start_step={start_step}")
    scale_guard = build_scale_guard(cfg, args, int(n_params), dataset)
    args.scale_guard = scale_guard
    print(
        f"""[scale] tokens_seen={scale_guard["tokens_seen"]:,} tokens/param={scale_guard["tokens_per_param"]:.2f} epochs={scale_guard["epochs_over_train"]} tier={scale_guard["scale_tier"]}"""
    )
    if scale_guard["scale_tier"] == "prototype":
        print(
            "[scale] [warn] 原型级规模：结果只支持可行性/机制验证，不能外推到大规模 MoE、长上下文或推理任务；需要多来源、多上下文长度与多模型规模的复核"
        )
    config_sanity_result = sanity_result
    if config_sanity_result is None and args.resume is not None:
        config_sanity_result = load_previous_sanity_result(out_dir)
    run_metadata = collect_run_metadata(device)
    write_run_config(
        out_dir,
        cfg,
        args,
        n_params,
        run_metadata,
        config_sanity_result,
        data_audit=data_audit,
        reference_baselines=reference_baselines,
        baseline_tuning=baseline_tuning_record,
        data_protocol_check=data_protocol_check,
        dataset=dataset,
        init_fingerprints=getattr(model, "init_fingerprints", None),
        data_card=data_card,
    )
    tracking_provenance = load_tracking_provenance(out_dir)
    metrics_path = out_dir / "metrics.jsonl"
    curve_baseline_loss = min(math.log(cfg.vocab_size), float(reference_baselines["unigram_loss"]))
    curve_records = (
        _records_at_or_before_step(read_metrics_records(metrics_path), start_step)
        if args.resume is not None
        else []
    )
    last_curve_status = None
    last_curve_warning_flags = None
    if curve_records:
        prior_analysis = analyze_training_curve(curve_records, baseline_loss=curve_baseline_loss)
        prior_status = str(prior_analysis.get("status"))
        if prior_status != "insufficient_data":
            last_curve_status = prior_status
            prior_flags = prior_analysis.get("warning_flags")
            if isinstance(prior_flags, dict):
                last_curve_warning_flags = {
                    str(key): bool(value) for key, value in prior_flags.items()
                }
    recent_grad_norms = []
    best_selection_value = None
    best_selection_step = None
    evals_without_improvement = 0
    if args.resume is not None:
        best_selection_value, best_selection_step, evals_without_improvement = (
            early_stop_state_from_records(
                _records_at_or_before_step(read_metrics_records(metrics_path), start_step),
                args.early_stop_min_delta,
                metric=args.selection_metric,
            )
        )
    selected_model_path = out_dir / _SELECTED_MODEL_FILENAME
    early_stopped = False


def _gen_preregistration_template(args) -> Optional[str]:
    """
    从当前 git HEAD 与 --data 语料生成预注册 JSON 模板。

    自动填入：frozen_commit、data.sha256、frozen_script_sha256、
    frozen_source_tree_sha256、metadata.created_at。其余字段（study_id、
    comparisons、seeds、min_effect_justification 等）给出可辩护默认值，
    以「待填写」占位符标出，研究者必须按实际研究替换后再冻结。
    生成后不立即校验 schema（模板本身含占位符，故意不通过），
    研究者替换完毕后应用 scripts/validate_preregistration.py 校验。
    """
    data_path = Path(args.data)
    if not data_path.is_file():
        return f"--data 指向的语料不存在或不是常规文件: {data_path}"
    try:
        data_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
    except OSError as error:
        return f"无法读取语料文件计算 SHA-256: {error}"

    frozen_commit = _git_output("rev-parse", "HEAD")
    script_sha256 = _script_sha256()
    source_tree_sha256 = _source_tree_sha256()

    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    template: Dict[str, object] = {
        "study_id": f"smelt-isr-confirm-{created_at[:10].replace('-', '')}",
        "frozen_commit": frozen_commit if frozen_commit else "00000000",
        "frozen_script_sha256": script_sha256,
        "frozen_source_tree_sha256": source_tree_sha256,
        "primary_metric": "val_loss_at_common_step",
        "common_step": 2000,
        "min_effect": 0.01,
        "direction": "decrease",
        "baseline_mode": "smelt",
        "comparisons": [
            ["smelt", "A"],
            ["smelt", "B"],
            ["smelt", "local_base"],
            ["smelt", "local_base_k2"],
            ["smelt", "B_early"],
        ],
        "seeds": [42, 43, 44, 45, 46, 47],
        "budget_match": "smelt",
        "data": {
            "sha256": data_sha256,
            "split_policy": "contiguous",
            "val_fraction": 0.05,
            "test_fraction": 0.05,
            "group_separator": None,
            "cleaning": {
                "deduplicate_train_groups": False,
                "drop_train_shared_chunks": False,
                "drop_train_near_duplicate_groups": False,
                "drop_train_corrupt_groups": False,
                "drop_train_corrupt_bytes": False,
                "drop_train_degenerate_groups": False,
                "drop_train_degenerate_runs": False,
                "clean_train_against_test": False,
                "allow_eval_content_for_cleaning": False,
            },
        },
        "equivalence_margin": 0.01,
        "steps": 2000,
        "power": {
            "expected_seed_sd_relative": 0.005,
            "target_power": 0.8,
            "alpha": 0.05,
            "planned_comparisons": 5,
            "planned_contrasts": ["pairwise"],
            "expected_attrition_rate": 0.1,
            "pilot_calibration": "point",
            "plan_equivalence": False,
            "underpowered_acknowledged": False,
        },
        "run_order": {
            "scheme": "randomized",
            "seed": 1234,
        },
        "compute_budget": {
            "max_total_training_hours": 60,
            "device_memory_gb": 24,
        },
        "stopping_rules": {
            "max_total_runs": 42,
            "interim_look_steps": [2000],
            "extension_requires_new_preregistration": True,
        },
        "exclusion_criteria": {
            "attrition_definition": "运行在达到 common_step 前出现 NaN/Inf、数值停止或进程崩溃即不可用；指标缺失的运行按失败计入脱落率，不进入均值与检验",
            "exclusion_rules": [
                "不因结果方向排除任何运行",
                "不替换「更安静的」种子重跑",
                "失败运行目录与 run_order.json 一并归档",
            ],
        },
        "min_effect_justification": "TODO: 填写 1% 验证损失改善的领域依据（成本-收益权衡、先前同规模运行的损失-困惑度换算等）",
        "notes": "TODO: 填写研究问题（RQ）、科学假设与方法学说明；此处可写自由格式备注",
        "metadata": {
            "rq": "RQ1",
            "hypothesis": "TODO: 填写一句可检验的科学假设（含判定指标与方向）",
            "author": "researcher",
            "created_at": created_at,
        },
    }

    out_path = Path(args.gen_preregistration)
    try:
        if out_path.exists():
            return (
                f"预注册模板目标文件已存在: {out_path}；为避免覆盖已有预注册，"
                "请使用不同的 --gen-preregistration 路径或先移走旧文件"
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(template, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as error:
        return f"无法写入预注册模板 {out_path}: {error}"

    print(
        f"[gen-preregistration] 预注册模板已写入 {out_path}\n"
        "  已自动填入：frozen_commit、data.sha256、frozen_script_sha256、"
        "frozen_source_tree_sha256、metadata.created_at\n"
        "  需手动替换：study_id、frozen_commit（若 git 不可用）、"
        "min_effect_justification、notes、metadata.hypothesis 等 TODO 占位符\n"
        "  替换完毕后用 scripts/validate_preregistration.py 校验是否符合 schemas/preregistration.v1.json"
    )
    return None
