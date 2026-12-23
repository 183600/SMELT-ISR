# 数据来源溯源（2026-12-15 批次，数据处理科研方法改进）。
#
# 动机：现有管线以 SHA-256 指纹标识语料，但 config.json 缺少对
# 「数据来自哪里、采集方式是什么、许可条款如何」的结构化描述。
# 参照 Datasheets for Datasets（Gebru et al., 2021）与 Data Statements
# for NLP（Bender & Friedman, 2018），本段从 CLI 参数与预注册
# data.metadata 中提取来源元数据，生成 ``smelt-isr/data-provenance/v1``
# 段，随 config.json 一并归档，供审计与复现时核对「同一语料
# 指纹对应同一来源声明」。
#
# 约束：只读（不改数据）；所有人为叙述字段（来源 URL/许可/收集
# 方式）必须在预注册 data.metadata 中声明，本段不伪造任何来源
# 信息；缺失字段标记为 "undeclared" 而非推测；无随机性。

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROVENANCE_SCHEMA = "smelt-isr/data-provenance/v1"

# 来源元数据字段：全部来自预注册 data.metadata 或 CLI 参数，
# 不做任何推测。
_PROVENANCE_FIELDS = (
    "source_url",
    "source_license",
    "collection_method",
    "collection_date",
    "language",
    "domain",
    "size_bytes",
    "n_documents",
    "n_tokens",
    "curation_notes",
    "access_restrictions",
    "ethics_approval",
    "bias_mitigation",
    "intended_use",
    "limitations",
)


def _read_provenance_metadata(
    args: Any,
) -> dict[str, object]:
    """
    从 CLI 参数 / 预注册 data.metadata 中读取来源元数据（只读）。

    优先级：args.data_provenance（JSON 路径或 JSON 字符串）>
    args.data_metadata（预注册 data.metadata 段）> 空。
    未声明的字段标记为 "undeclared"，绝不推测。
    """
    metadata: dict[str, object] = {}

    # 1. 尝试从 --data-provenance 读取（独立的来源清单文件或 JSON 字符串）。
    provenance_source = getattr(args, "data_provenance", None)
    if provenance_source:
        raw_text: str | None = None
        try:
            p = Path(str(provenance_source))
            if p.exists():
                raw_text = p.read_text(encoding="utf-8")
            else:
                raw_text = str(provenance_source)
        except (OSError, ValueError):
            raw_text = None
        if raw_text:
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    metadata.update(parsed)
            except json.JSONDecodeError:
                metadata["_provenance_parse_error"] = str(provenance_source)

    # 2. 从预注册读取：``args.preregistration`` 是 CLI 传入的文件
    #    路径（也可能被调用方直接传成已加载的字典）。预注册 Schema
    #    的 ``data`` 块是封闭的（additionalProperties=false），来源
    #    字段只能声明在顶层 ``metadata``；此前只认字典参数并只读
    #    ``data`` 块，真实运行里来源字段恒为 undeclared。
    prereg = getattr(args, "preregistration", None)
    prereg_payload: dict[str, object] | None = None
    if isinstance(prereg, dict):
        prereg_payload = prereg
    elif isinstance(prereg, str) and prereg.strip():
        try:
            with Path(prereg).open(encoding="utf-8") as handle:
                loaded = json.load(handle)
        except (OSError, UnicodeDecodeError, ValueError):
            loaded = None
        if isinstance(loaded, dict):
            prereg_payload = loaded
    if prereg_payload is not None:
        for block in (prereg_payload.get("metadata"), prereg_payload.get("data")):
            if isinstance(block, dict):
                for key in _PROVENANCE_FIELDS:
                    if key not in metadata and key in block:
                        metadata[key] = block[key]

    # 3. 归一化：所有声明字段必须存在（缺失标记为 undeclared）。
    normalized: dict[str, object] = {}
    for field in _PROVENANCE_FIELDS:
        value = metadata.get(field)
        if value is None or value == "":
            normalized[field] = "undeclared"
        else:
            normalized[field] = value
    # 保留额外字段（如研究者自定义来源说明）。
    for key, value in metadata.items():
        if key not in normalized and not key.startswith("_"):
            normalized[key] = value

    return normalized


def build_data_provenance(
    args: Any,
    dataset,
    data_sha256: str | None = None,
) -> dict[str, object]:
    """
    构建数据来源溯源段（只读，schema ``smelt-isr/data-provenance/v1``）。

    将来源元数据与实际语料指纹、切分状态关联，供 config.json 归档
    与 --compare 核对。不伪造任何来源信息：未声明字段标记为
    "undeclared"。

    返回：
    - ``schema``：``smelt-isr/data-provenance/v1``；
    - ``metadata``：来源元数据（全部来自声明，缺失为 undeclared）；
    - ``data_sha256``：实际语料整体 SHA-256；
    - ``split_sha256``：逐 split 内容指纹；
    - ``split_fractions``：逐 split 实际字节占比；
    - ``fingerprint_match``：布尔，声明的 size_bytes / n_tokens 是否
      与实际一致（仅当声明了且可比较时）；
    - ``warnings``：提示性说明（如关键来源字段未声明）。
    """
    metadata = _read_provenance_metadata(args)

    if data_sha256 is None:
        data_sha256 = getattr(dataset, "data_sha256", None)
    split_sha256 = dict(dataset.split_sha256) if hasattr(dataset, "split_sha256") else {}
    split_fractions = dict(dataset.split_fractions) if hasattr(dataset, "split_fractions") else {}

    # 指纹一致性核对：若声明了 size_bytes，与实际字节数比较。
    fingerprint_match: bool | None = None
    declared_size = metadata.get("size_bytes")
    actual_size = getattr(dataset, "num_bytes", None)
    if declared_size is not None and declared_size != "undeclared":
        try:
            fingerprint_match = int(declared_size) == int(actual_size)
        except (TypeError, ValueError):
            fingerprint_match = None

    declared_n_tokens = metadata.get("n_tokens")
    actual_n_tokens = actual_size  # 字节级 LM：token 数 = 字节数
    token_match: bool | None = None
    if declared_n_tokens is not None and declared_n_tokens != "undeclared":
        try:
            token_match = int(declared_n_tokens) == int(actual_n_tokens)
        except (TypeError, ValueError):
            token_match = None

    warnings: list[str] = []
    critical_fields = ("source_url", "source_license", "collection_method")
    undeclared_critical = [f for f in critical_fields if metadata.get(f) == "undeclared"]
    if undeclared_critical:
        warnings.append(
            "关键来源字段未声明："
            + ", ".join(undeclared_critical)
            + "；建议在预注册 data.metadata 中补充，以便审计与复现"
        )

    if fingerprint_match is False:
        warnings.append("声明的 size_bytes 与实际语料字节数不一致：请核对数据版本是否与预注册匹配")
    if token_match is False:
        warnings.append("声明的 n_tokens 与实际 token 数不一致：请核对数据版本是否与预注册匹配")

    return {
        "schema": _PROVENANCE_SCHEMA,
        "metadata": metadata,
        "data_sha256": data_sha256,
        "split_sha256": split_sha256,
        "split_fractions": split_fractions,
        "size_bytes_declared": declared_size,
        "size_bytes_actual": actual_size,
        "fingerprint_match": fingerprint_match,
        "n_tokens_declared": declared_n_tokens,
        "n_tokens_actual": actual_n_tokens,
        "token_match": token_match,
        "warnings": warnings,
    }


def validate_provenance_consistency(
    earlier: dict[str, object],
    later: dict[str, object],
) -> dict[str, object]:
    """
    比较两个 provenance 记录，判定来源声明是否一致（只读）。

    用于 --compare 跨运行核对：同一数据指纹对应的来源声明应
    逐字段一致，不得在看到结果后更改来源叙述。
    """
    if earlier.get("schema") != _PROVENANCE_SCHEMA or later.get("schema") != _PROVENANCE_SCHEMA:
        raise ValueError("provenance 记录 schema 不匹配，不可比较")

    earlier_meta = earlier.get("metadata", {})
    later_meta = later.get("metadata", {})

    mismatches: list[str] = []
    for field in _PROVENANCE_FIELDS:
        ev = earlier_meta.get(field, "undeclared")
        lv = later_meta.get(field, "undeclared")
        if str(ev) != str(lv):
            mismatches.append(field)

    data_sha_match = earlier.get("data_sha256") == later.get("data_sha256")
    split_sha_match = earlier.get("split_sha256") == later.get("split_sha256")

    consistent = len(mismatches) == 0 and data_sha_match and split_sha_match

    warnings: list[str] = []
    if not consistent:
        if mismatches:
            warnings.append(
                "来源元数据不一致："
                + ", ".join(mismatches)
                + "；同一语料的来源声明不得在运行间更改"
            )
        if not data_sha_match:
            warnings.append("数据整体 SHA-256 不一致：两运行使用的语料不同")
        if not split_sha_match:
            warnings.append("逐 split 指纹不一致：切分边界或内容已变更")
    else:
        warnings.append("来源溯源一致：来源声明、数据指纹与分割指纹均匹配")

    return {
        "schema": "smelt-isr/data-provenance-compare/v1",
        "consistent": bool(consistent),
        "mismatched_fields": mismatches,
        "data_sha256_match": bool(data_sha_match),
        "split_sha256_match": bool(split_sha_match),
        "warnings": warnings,
    }
