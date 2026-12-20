"""预注册 JSON Schema 与 Python 校验器的一致性核对。

预注册协议有两套执行者：``schemas/preregistration.v1.json``（JSON Schema，
给外部工具/审稿人看）与 ``exp/preregistration_schema_error``（Python 侧
权威校验器，真正拦训练的那一个）。两者一旦漂移，后果不是「多一道检查」，
而是**协议含义取决于用哪把尺子**：同一份预注册文件可能被 JSON Schema 判为
合法、被 Python 判为非法（或反过来），审稿人复算时得到与训练时不同的结论。

历史漂移（已修复，但需要机制防止复发）：

- ``data.processing`` / ``data.evaluation_design`` 两个可选块在 Python 侧
  允许、JSON Schema 侧因 ``additionalProperties: false`` 直接拒绝；
- ``power`` 块在 Python 侧必填 ``expected_seed_sd_relative`` /
  ``target_power`` / ``alpha``，JSON Schema 侧却没有 ``required``；
- 可选块显式写 ``null``：Python 侧视为「未声明」，JSON Schema 侧直接
  拒绝（``group_separator`` / ``cleaning`` / ``methodology_extensions`` /
  ``evaluation_design``）。

本模块把「两侧必须一致」写成可执行检查，并给出机器可读的漂移说明：

1. 字段集合一致：顶层 / ``data`` / ``data.processing`` /
   ``data.evaluation_design`` / ``power`` 的必填项与可选项，与
   ``exp/part_033_preregistration_core.py``、
   ``exp/part_074_evaluation_design.py`` 的常量逐项对齐；
2. null 口径一致：Python 侧允许显式 ``null`` 的可选块，Schema 侧也必须
   允许；
3. 行为一致：同一批构造样例（缺必填、缺条件字段、显式 null、合法可选
   块、未知字段）送进两侧，**判定结果必须相同**；
4. 示例文件一致：``preregistration.example.json`` 在两侧都必须通过。

只有 JSON Schema 侧的行为检查需要 ``jsonschema``；字段集合检查是纯
标准库逻辑，缺少该依赖时仍可运行（行为检查自动跳过，由
``scripts/check_preregistration_consistency.py`` 负责把缺依赖变成硬失败）。
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "preregistration_schema_consistency_errors",
    "preregistration_schema_field_sets",
]


def _exp_module() -> Any:
    """返回 exec 组合后的 ``exp`` 命名空间。

    局部 import：``exp/analysis/*`` 在包初始化期间就可能被导入，直接在
    模块层 import exp 会拿到半初始化的模块。
    """
    import exp

    return exp


def _property_names(node: Mapping[str, Any]) -> set[str]:
    """取 schema 节点的 properties 键集合（非对象节点返回空集）。"""
    properties = node.get("properties")
    if not isinstance(properties, Mapping):
        return set()
    return {str(key) for key in properties}


def _required_names(node: Mapping[str, Any]) -> set[str]:
    """取 schema 节点的 required 键集合（缺失或非数组返回空集）。"""
    required = node.get("required")
    if isinstance(required, (str, bytes)) or not isinstance(required, Sequence):
        return set()
    return {str(item) for item in required}


def _mapping_child(node: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """取 schema 节点的子对象（缺失或类型不符返回空字典）。"""
    child = node.get(key)
    if not isinstance(child, Mapping):
        return {}
    return child


def _type_allows_null(node: Mapping[str, Any]) -> bool:
    """schema 节点是否接受显式 null。"""
    declared = node.get("type")
    if isinstance(declared, str):
        return declared == "null"
    if isinstance(declared, Sequence) and not isinstance(declared, (str, bytes)):
        return "null" in {str(item) for item in declared}
    return False


def preregistration_schema_field_sets(
    schema: Mapping[str, Any],
) -> list[str]:
    """核对 schema 与 Python 常量声明的字段集合是否一致。

    返回漂移说明列表，空列表表示字段集合完全一致。
    """
    exp = _exp_module()
    messages: list[str] = []

    top_required = set(exp._PREREGISTRATION_REQUIRED_FIELDS)
    top_optional = set(exp._PREREGISTRATION_OPTIONAL_FIELDS)
    schema_top_required = _required_names(schema)
    schema_top_properties = _property_names(schema)

    if schema_top_required != top_required:
        messages.append(
            "顶层 required 与 Python 不一致："
            f"schema 多出 {sorted(schema_top_required - top_required)}，"
            f"Python 多出 {sorted(top_required - schema_top_required)}"
        )
    if schema_top_properties != top_required | top_optional:
        messages.append(
            "顶层 properties 与 Python 不一致："
            f"schema 多出 {sorted(schema_top_properties - (top_required | top_optional))}，"
            f"Python 多出 {sorted((top_required | top_optional) - schema_top_properties)}"
        )

    data = _mapping_child(_mapping_child(schema, "properties"), "data")
    data_required = set(exp._PREREGISTRATION_DATA_REQUIRED_FIELDS)
    data_optional = set(exp._PREREGISTRATION_DATA_OPTIONAL_FIELDS)
    schema_data_required = _required_names(data)
    schema_data_properties = _property_names(data)

    if schema_data_required != data_required:
        messages.append(
            "data.required 与 Python 不一致："
            f"schema 多出 {sorted(schema_data_required - data_required)}，"
            f"Python 多出 {sorted(data_required - schema_data_required)}"
        )
    if schema_data_properties != data_required | data_optional:
        messages.append(
            "data.properties 与 Python 不一致："
            f"schema 多出 {sorted(schema_data_properties - (data_required | data_optional))}，"
            f"Python 多出 {sorted((data_required | data_optional) - schema_data_properties)}"
        )

    processing = _mapping_child(_mapping_child(data, "properties"), "processing")
    processing_required = set(exp._PREREGISTRATION_PROCESSING_REQUIRED_FIELDS)
    schema_processing_required = _required_names(processing)
    schema_processing_properties = _property_names(processing)
    if schema_processing_required != processing_required:
        messages.append(
            "data.processing.required 与 Python 不一致："
            f"schema 多出 {sorted(schema_processing_required - processing_required)}，"
            f"Python 多出 {sorted(processing_required - schema_processing_required)}"
        )
    if schema_processing_properties != processing_required:
        messages.append(
            "data.processing.properties 与 Python 不一致："
            f"schema 多出 {sorted(schema_processing_properties - processing_required)}，"
            f"Python 多出 {sorted(processing_required - schema_processing_properties)}"
        )

    evaluation_design = _mapping_child(_mapping_child(data, "properties"), "evaluation_design")
    design_required = set(exp._EVALUATION_DESIGN_REQUIRED_KEYS)
    design_keys = set(exp._EVALUATION_DESIGN_KEYS)
    schema_design_required = _required_names(evaluation_design)
    schema_design_properties = _property_names(evaluation_design)
    if schema_design_required != design_required:
        messages.append(
            "data.evaluation_design.required 与 Python 不一致："
            f"schema 多出 {sorted(schema_design_required - design_required)}，"
            f"Python 多出 {sorted(design_required - schema_design_required)}"
        )
    if schema_design_properties != design_keys:
        messages.append(
            "data.evaluation_design.properties 与 Python 不一致："
            f"schema 多出 {sorted(schema_design_properties - design_keys)}，"
            f"Python 多出 {sorted(design_keys - schema_design_properties)}"
        )

    power = _mapping_child(_mapping_child(schema, "properties"), "power")
    power_keys = set(exp._POWER_KEYS)
    schema_power_required = _required_names(power)
    schema_power_properties = _property_names(power)
    if schema_power_properties != power_keys:
        messages.append(
            "power.properties 与 Python 不一致："
            f"schema 多出 {sorted(schema_power_properties - power_keys)}，"
            f"Python 多出 {sorted(power_keys - schema_power_properties)}"
        )
    expected_power_required = {
        "expected_seed_sd_relative",
        "target_power",
        "alpha",
    }
    if schema_power_required != expected_power_required:
        messages.append(
            "power.required 与 Python 不一致："
            f"schema={sorted(schema_power_required)}，"
            f"Python={sorted(expected_power_required)}"
        )

    stopping = _mapping_child(_mapping_child(schema, "properties"), "stopping_rules")
    stopping_keys = set(exp._STOPPING_RULES_KEYS)
    schema_stopping_required = _required_names(stopping)
    schema_stopping_properties = _property_names(stopping)
    if schema_stopping_properties != stopping_keys:
        messages.append(
            "stopping_rules.properties 与 Python 不一致："
            f"schema 多出 {sorted(schema_stopping_properties - stopping_keys)}，"
            f"Python 多出 {sorted(stopping_keys - schema_stopping_properties)}"
        )
    if schema_stopping_required != {"max_total_runs"}:
        messages.append(
            "stopping_rules.required 与 Python 不一致："
            f"schema={sorted(schema_stopping_required)}，"
            "Python={'max_total_runs'}"
        )
    boundary_node = _mapping_child(stopping, "boundary_shape")
    enum_declared = boundary_node.get("enum")
    enum_values = (
        {str(item) for item in enum_declared}
        if isinstance(enum_declared, Sequence)
        and not isinstance(enum_declared, (str, bytes))
        else set()
    )
    if boundary_node and enum_values != set(exp._STOPPING_RULES_BOUNDARY_SHAPES):
        messages.append(
            "stopping_rules.boundary_shape 的取值域与 Python 不一致："
            f"schema={sorted(enum_values)}，"
            f"Python={sorted(exp._STOPPING_RULES_BOUNDARY_SHAPES)}"
        )

    for key in (
        "group_separator",
        "cleaning",
        "methodology_extensions",
        "evaluation_design",
    ):
        node = _mapping_child(_mapping_child(data, "properties"), key)
        if node and not _type_allows_null(node):
            messages.append(
                f"data.{key}：Python 侧允许显式 null，schema 侧未声明"
                " null 类型（同一份文件会在两侧得到相反判定）"
            )

    return messages


def _sample_payloads(
    example: Mapping[str, Any],
) -> list[tuple[str, Mapping[str, Any], bool]]:
    """构造行为对照样例：``(标签, 载荷, 是否应当被接受)``。"""
    base = copy.deepcopy(dict(example))

    missing_alpha = copy.deepcopy(base)
    power = dict(missing_alpha.get("power") or {})
    power.pop("alpha", None)
    missing_alpha["power"] = power

    equivalence_without_margin = copy.deepcopy(base)
    power = dict(equivalence_without_margin.get("power") or {})
    power["plan_equivalence"] = True
    equivalence_without_margin["power"] = power
    equivalence_without_margin.pop("equivalence_margin", None)

    acknowledged_without_justification = copy.deepcopy(base)
    power = dict(acknowledged_without_justification.get("power") or {})
    power["underpowered_acknowledged"] = True
    power.pop("justification", None)
    acknowledged_without_justification["power"] = power

    null_blocks = copy.deepcopy(base)
    data = dict(null_blocks.get("data") or {})
    data["cleaning"] = None
    data["group_separator"] = None
    data["methodology_extensions"] = None
    data["evaluation_design"] = None
    null_blocks["data"] = data

    with_processing = copy.deepcopy(base)
    data = dict(with_processing.get("data") or {})
    data["processing"] = {
        "schema": "smelt-isr/data-processing/v1",
        "statistical_fit_scope": "train_only",
        "sample_selection_dependencies": ["train"],
        "raw_train_bytes": 100,
        "effective_train_bytes": 90,
        "effective_train_sha256": "a" * 64,
        "split_sha256": {
            "train": "b" * 64,
            "val": "c" * 64,
            "test": "d" * 64,
        },
        "cleaning_kinds": ["near_duplicate"],
    }
    with_processing["data"] = data

    with_evaluation_design = copy.deepcopy(base)
    data = dict(with_evaluation_design.get("data") or {})
    data["evaluation_design"] = {
        "target_ci_width": 0.01,
        "pilot_window_sd_relative": 0.02,
        "pilot_lag1_autocorrelation": 0.1,
    }
    with_evaluation_design["data"] = data

    unknown_data_key = copy.deepcopy(base)
    data = dict(unknown_data_key.get("data") or {})
    data["sha256_typo"] = "0" * 64
    unknown_data_key["data"] = data

    bad_boundary = copy.deepcopy(base)
    stopping = dict(bad_boundary.get("stopping_rules") or {})
    stopping["boundary_shape"] = "linear"
    bad_boundary["stopping_rules"] = stopping

    return [
        ("power 缺少 alpha", missing_alpha, False),
        (
            "power.plan_equivalence=true 但顶层缺 equivalence_margin",
            equivalence_without_margin,
            False,
        ),
        (
            "power.underpowered_acknowledged=true 但缺 justification",
            acknowledged_without_justification,
            False,
        ),
        ("可选块显式 null", null_blocks, True),
        ("data.processing 合法块", with_processing, True),
        ("data.evaluation_design 合法块", with_evaluation_design, True),
        ("data 含未知字段", unknown_data_key, False),
        (
            "stopping_rules.boundary_shape 取值域外",
            bad_boundary,
            False,
        ),
    ]


def _schema_verdict(
    schema: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> bool | None:
    """JSON Schema 侧判定：True=通过，False=拒绝，None=缺少 jsonschema。"""
    try:
        import jsonschema
    except ImportError:
        return None
    validator = jsonschema.Draft7Validator(dict(schema))
    return not any(validator.iter_errors(dict(payload)))


def preregistration_schema_consistency_errors(
    schema: Mapping[str, Any],
    example: Mapping[str, Any] | None = None,
) -> list[str]:
    """核对 JSON Schema 与 Python 预注册校验器的一致性。

    返回漂移说明列表（空列表表示一致）。字段集合检查始终执行；行为
    对照检查需要 ``jsonschema``，缺少该依赖时跳过（调用方负责把缺依赖
    变成硬失败，例如 ``scripts/check_preregistration_consistency.py``）。
    """
    messages = preregistration_schema_field_sets(schema)
    if example is None:
        return messages

    exp = _exp_module()
    python_validator = exp.preregistration_schema_error

    for label, payload, should_accept in _sample_payloads(example):
        python_error = python_validator(copy.deepcopy(dict(payload)))
        python_accepts = python_error is None
        schema_accepts = _schema_verdict(schema, payload)
        if schema_accepts is None:
            continue
        if schema_accepts != python_accepts:
            messages.append(
                f"行为判定不一致（{label}）："
                f"schema={'接受' if schema_accepts else '拒绝'}，"
                f"Python={'接受' if python_accepts else '拒绝'}"
                + (f"（Python: {python_error}）" if python_error else "")
            )
            continue
        if python_accepts != should_accept:
            messages.append(
                f"两侧一致但与预期不符（{label}）："
                f"预期={'接受' if should_accept else '拒绝'}，"
                f"实际={'接受' if python_accepts else '拒绝'}"
                + (f"（Python: {python_error}）" if python_error else "")
            )

    schema_accepts_example = _schema_verdict(schema, example)
    if schema_accepts_example is False:
        messages.append(
            "示例预注册文件未通过 JSON Schema 校验"
            "（示例是用户可直接复用的模板，不能只被 Python 侧接受）"
        )
    python_error = python_validator(copy.deepcopy(dict(example)))
    if python_error is not None:
        messages.append(f"示例预注册文件未通过 Python 校验器: {python_error}")

    return messages
