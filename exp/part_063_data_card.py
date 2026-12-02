# 数据卡与来源溯源（2026-12-02 批次，蓝图
# docs/data_processing_methodology_improvements_v2.md 的 P0 项 1）。
#
# 动机：现有管线以 SHA-256 指纹标识语料，但 config.json 缺少对
# 「数据是什么、怎么处理、有什么局限」的结构化描述。参照
# Datasheets for Datasets（Gebru et al., 2021）与 Data Statements
# for NLP（Bender & Friedman, 2018），从 CLI 参数、数据集切分
# 状态与数据审计证据自动生成 ``smelt-isr/data-card/v1`` 段，
# 随 config.json 一并归档。
#
# 字段全部由确定性证据推导（指纹、切分状态、清洗开关、审计
# 段），不引入时间戳或人为叙述；``limitations.auto_hints`` 把
# 审计证据翻译成对数据局限的机械提示，让「数据哪里可疑」
# 在数据卡上可见，而不是埋在审计段深处。
#
# 约束：只读（不删除/不改写任何字节）；不改变任何硬门行为；
# 只增不改（config.json 新键）；无随机性。


# 群组长度不均衡的数据卡提示线：与
# _GROUP_LENGTH_IMBALANCE_WARN 同一取值，超过时等字节策略
# （窗口、分块、bootstrap）会由少数超长文档主导。
_DATA_CARD_GROUP_IMBALANCE_HINT = 100.0

# train 群组长度 max/median 超过提示线时附带的解读。
_DATA_CARD_HINT_GROUP_IMBALANCE = (
    "群组长度严重失衡（max/median 超过 "
    f"{_DATA_CARD_GROUP_IMBALANCE_HINT:.0f}）：等字节切分、"
    "分块清洗与群组 bootstrap 会被少数超长群组主导，"
    "有效样本量可能远低于名义值"
)

_DATA_CARD_HINT_TRAIN_DRIFT = (
    "train 内部块间字节分布存在超过告警阈值的偏移："
    "固定阈值划分下的 train 并非同质（主题/格式渐变），"
    "「单一分布训练集」的假设不成立"
)

_DATA_CARD_HINT_SHIFT_NULL = (
    "train↔eval 分布偏移超过同分布零假设 p99：偏移不太可能"
    "由抽样噪声解释，评估指标包含分布外推成分"
)

_DATA_CARD_HINT_NEAR_DUP_SENSITIVITY = (
    "近重复阈值附近存在近失配对：换一个同样合理的阈值就会"
    "改变删除集合，结论对该阈值选择的敏感性需要披露"
)

_DATA_CARD_HINT_NEAR_DUP_CONTAINMENT = (
    "检测到「包含度高但 Jaccard 低于阈值」的跨 split 群组："
    "短内容可能整体嵌入长文档（转载/摘录型泄露候选），"
    "Jaccard 口径对其盲视"
)

_DATA_CARD_HINT_TIME_MANIFEST = (
    "时间清单与语料群组数交叉核对未通过：--split-policy "
    "chronological 的「按时间切分」声明不成立"
)

_DATA_CARD_HINT_SUBPOPULATION = (
    "存在欠代表/缺席的子群体（domain 分层）：模型在这些"
    "子群上的泛化未被验证，全局分布偏移指标对其盲视"
)


def _data_card_group_separator_text(separator: Optional[bytes]) -> str:
    """群组分隔符的可读转义（None → "无"，bytes → 反斜杠转义）。"""
    if separator is None:
        return "无"
    return separator.decode("utf-8", errors="backslashreplace")


def build_data_card(
    dataset: ByteDataset,
    args: argparse.Namespace,
    data_audit: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    生成数据卡（只读，schema ``smelt-isr/data-card/v1``）。

    组成：

    - ``provenance``：语料身份与来源证据（路径、SHA-256、字节
      量、切分口径、时间清单/领域清单的使用与指纹）；
    - ``composition``：语料构成（总字节、逐 split 字节/群组数、
      分词口径、群组分隔符）；
    - ``preprocessing``：数据处理协议（清洗开关、近重复阈值、
      切分比例、清洗依据声明），从 CLI 生效口径自动推导；
    - ``limitations.auto_hints``：由数据审计证据机械生成的
      局限提示（train 内部非平稳、群组长度失衡、偏移超零假设、
      近重复阈值敏感性、包含度盲区、时间清单核对失败、子群体
      欠代表）。提示只报告证据，不做删除、不改变任何门行为。

    数据卡描述「本轮训练实际使用的数据」：所有字段与
    config.json 的 data/data_audit 段同口径，可交叉核对。
    """
    if dataset is None:
        raise ValueError("数据卡需要已构建的数据集")
    if args is None:
        raise ValueError("数据卡需要 CLI 参数（生成预处理口径）")

    groups_per_split = (
        dict(dataset.groups_per_split)
        if dataset.groups_per_split is not None
        else None
    )
    split_bytes = {
        split: int(end) - int(begin)
        for split, (begin, end) in dataset.split_bounds.items()
    }

    cleaning = (
        dataset.train_cleaning
        if isinstance(dataset.train_cleaning, dict)
        else {}
    )
    cleaning_kinds = [
        str(kind) for kind in (cleaning.get("cleaning_kinds") or [])
    ]
    domain_evidence = getattr(args, "domain_manifest_evidence", None)
    domain_sha = getattr(args, "domain_manifest_sha256", None)

    provenance: Dict[str, object] = {
        "data_path": getattr(args, "data", None),
        "data_sha256": getattr(args, "data_sha256", None),
        "data_bytes": getattr(args, "data_bytes", None),
        "split_policy": getattr(args, "split_policy", "contiguous"),
        "time_order_manifest_used": bool(
            getattr(args, "time_order_evidence", None) is not None
        ),
        "domain_manifest_used": bool(domain_evidence is not None),
        "domain_manifest_sha256": domain_sha,
        "split_sha256": {
            split: str(value)
            for split, value in dataset.split_sha256.items()
        },
    }

    composition: Dict[str, object] = {
        "tokenization": "byte-level (0..255)",
        "total_bytes": int(dataset.num_bytes),
        "split_bytes": split_bytes,
        "groups_per_split": groups_per_split,
        "group_separator": _data_card_group_separator_text(
            dataset.group_separator
        ),
        "has_test_split": bool(dataset.has_test),
    }

    preprocessing: Dict[str, object] = {
        "split_fractions": dict(dataset.split_fractions),
        "cleaning_kinds": cleaning_kinds,
        "deduplicate_train_groups": bool(
            getattr(args, "deduplicate_train_groups", False)
        ),
        "drop_train_shared_chunks": bool(
            getattr(args, "drop_train_shared_chunks", False)
        ),
        "drop_train_near_duplicate_groups": bool(
            getattr(args, "drop_train_near_duplicate_groups", False)
        ),
        "drop_train_corrupt_groups": bool(
            getattr(args, "drop_train_corrupt_groups", False)
        ),
        "drop_train_corrupt_bytes": bool(
            getattr(args, "drop_train_corrupt_bytes", False)
        ),
        "drop_train_degenerate_groups": bool(
            getattr(args, "drop_train_degenerate_groups", False)
        ),
        "drop_train_degenerate_runs": bool(
            getattr(args, "drop_train_degenerate_runs", False)
        ),
        "clean_train_against_test": bool(
            getattr(args, "clean_train_against_test", False)
        ),
        "near_duplicate_threshold": (
            float(dataset.near_duplicate_threshold)
            if getattr(args, "drop_train_near_duplicate_groups", False)
            or getattr(args, "near_duplicate_audit", False)
            else None
        ),
        "near_duplicate_shingle_bytes": (
            int(dataset.near_duplicate_shingle_bytes)
            if getattr(args, "drop_train_near_duplicate_groups", False)
            or getattr(args, "near_duplicate_audit", False)
            else None
        ),
        "cleaning_domain_justification_present": bool(
            getattr(args, "cleaning_domain_justification", None)
        ),
        "effective_train_sha256": dataset.effective_train_sha256,
        "effective_train_bytes": int(dataset.effective_train_bytes),
    }

    auto_hints = _data_card_auto_hints(data_audit)
    limitations: Dict[str, object] = {
        "auto_hints": auto_hints,
        "auto_hint_basis": (
            "data_audit 审计证据的机械翻译；未列出的审计段"
            "未启用或未发现相应证据。提示不改变任何门行为"
        ),
    }

    return {
        "schema": "smelt-isr/data-card/v1",
        "dataset_name": (
            Path(str(getattr(args, "data", "") or "")).name
            if getattr(args, "data", None)
            else None
        ),
        "provenance": provenance,
        "composition": composition,
        "preprocessing": preprocessing,
        "limitations": limitations,
        "note": (
            "数据卡由 CLI 口径、数据集切分状态与 data_audit 证据"
            "自动生成（Datasheets for Datasets 口径的字段结构）；"
            "人为叙述字段（来源 URL/许可/收集方式）请在预注册"
            " data.metadata 中声明，不在此伪造"
        ),
    }


def _data_card_auto_hints(
    data_audit: Optional[Dict[str, object]],
) -> List[str]:
    """把审计证据翻译成数据局限提示（只报告，不做决策）。"""
    if not isinstance(data_audit, dict):
        return []
    hints: List[str] = []

    drift = data_audit.get("train_drift")
    if (
        isinstance(drift, dict)
        and drift.get("available")
        and int(drift.get("exceeds_threshold_pairs") or 0) > 0
    ):
        hints.append(_DATA_CARD_HINT_TRAIN_DRIFT)

    lengths = data_audit.get("group_length_diagnostics")
    if isinstance(lengths, dict) and lengths.get("available"):
        for split_info in (lengths.get("splits") or {}).values():
            if not isinstance(split_info, dict):
                continue
            imbalance = split_info.get("max_over_median")
            if (
                isinstance(imbalance, (int, float))
                and imbalance > _DATA_CARD_GROUP_IMBALANCE_HINT
            ):
                hints.append(_DATA_CARD_HINT_GROUP_IMBALANCE)
                break

    calibration = data_audit.get("shift_null_calibration")
    if isinstance(calibration, dict):
        for pair_report in (calibration.get("pairs") or {}).values():
            if not isinstance(pair_report, dict):
                continue
            if any(
                isinstance(summary, dict)
                and summary.get("exceeds_null_p99")
                for summary in pair_report.values()
            ):
                hints.append(_DATA_CARD_HINT_SHIFT_NULL)
                break

    sensitivity = data_audit.get("near_dup_threshold_sensitivity")
    if isinstance(sensitivity, dict):
        near_miss = sensitivity.get("near_miss_band")
        if (
            isinstance(near_miss, dict)
            and int(near_miss.get("pairs") or 0) > 0
        ):
            hints.append(_DATA_CARD_HINT_NEAR_DUP_SENSITIVITY)

    containment = data_audit.get("near_dup_containment")
    if isinstance(containment, dict):
        if int(containment.get("containment_only_pairs") or 0) > 0:
            hints.append(_DATA_CARD_HINT_NEAR_DUP_CONTAINMENT)

    crosscheck = data_audit.get("time_manifest_crosscheck")
    if isinstance(crosscheck, dict) and crosscheck.get("ok") is False:
        hints.append(_DATA_CARD_HINT_TIME_MANIFEST)

    subpopulation = data_audit.get("subpopulation_shift")
    if isinstance(subpopulation, dict):
        if subpopulation.get("warnings"):
            hints.append(_DATA_CARD_HINT_SUBPOPULATION)

    return hints


def print_data_card_summary(card: Dict[str, object]) -> List[str]:
    """数据卡的一行摘要（返回行列表，不直接打印）。"""
    if not isinstance(card, dict):
        return []
    composition = card.get("composition") or {}
    limitations = card.get("limitations") or {}
    hints = limitations.get("auto_hints") or []
    lines = [
        "[data] 数据卡: "
        f"schema={card.get('schema')}, "
        f"bytes={composition.get('total_bytes')}, "
        f"分隔符={composition.get('group_separator')}, "
        f"局限提示={len(hints)}"
    ]
    for hint in hints:
        lines.append(f"[data]   局限: {hint}")
    return lines
