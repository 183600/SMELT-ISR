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
  ``evaluation_design``）；
- 可选子键显式写 ``null``（``stopping_rules.*`` / ``exclusion_criteria.*`` /
  ``meta_analysis.*`` / ``analysis_degrees_of_freedom.*`` /
  ``power.justification`` 等）：同样是 Python 侧「未声明」、JSON Schema
  侧拒绝；
- 等价界只声明在 ``power.equivalence_margin``：Python 侧接受，JSON Schema
  侧仍要求顶层 ``equivalence_margin``。
- ``time_to_quality`` 在 ``basis=unigram_relative`` 时 ``value`` 必须落在
  (0, 1)、``power.planned_contrasts`` 不能为空：Python 侧拒绝，JSON Schema
  侧曾接受（现已由 schema 的 ``allOf`` 条件规则与 ``minItems`` 表达）；
- ``power.underpowered_acknowledged=true`` 的 ``justification`` 必须含非空白
  字符：Python 侧用 ``strip()`` 判空，schema 侧用 ``pattern: "\\S"`` 对齐；
- Draft-07 无法直接表达的跨字段/规范化约束（``steps >= common_step``、
  ``equivalence_margin <= min_effect``、``planned_comparisons >= comparisons``
  数量、忽略两臂顺序的重复对比、``primary_metric`` 指标集合、
  ``val_fraction + test_fraction < 1``、``stopping_rules.max_total_runs >=
  seeds`` 数量、``common_step`` 的整数类型（JSON 浮点 ``2000.0`` 不算
  ``int``）、``effective_train_bytes <= raw_train_bytes``）：schema 无法
  强制时必须显式声明「由 Python 校验器
  执行」，否则会被误读为 schema 已覆盖。一致性门要求 Python 侧继续拒绝
  这些样例，并核对对应 description 未丢失该声明。

本模块把「两侧必须一致」写成可执行检查，并给出机器可读的漂移说明：

1. 字段集合一致：顶层 / ``data`` / ``data.processing`` /
   ``data.evaluation_design`` / ``power`` 的必填项与可选项，与
   ``exp/part_033_preregistration_core.py``、
   ``exp/part_074_evaluation_design.py`` 的常量逐项对齐；
2. null 口径一致：Python 侧允许显式 ``null`` 的可选块与可选子键，
   Schema 侧也必须允许；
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

# Python 校验器把显式 null 当作「未声明」的可选子键（块, 键）：schema
# 侧必须同样放行，否则同一份文件会在两侧得到相反判定。只登记
# preregistration_schema_error 对 None 跳过核对的键。
_NULLABLE_SUB_KEYS: tuple[tuple[str, str], ...] = (
    ("stopping_rules", "interim_look_steps"),
    ("stopping_rules", "boundary_shape"),
    ("stopping_rules", "extension_requires_new_preregistration"),
    ("exclusion_criteria", "exclusion_rules"),
    ("exclusion_criteria", "note"),
    ("meta_analysis", "alpha"),
    ("meta_analysis", "note"),
    ("analysis_degrees_of_freedom", "declared_metrics"),
    ("analysis_degrees_of_freedom", "declared_comparisons"),
    ("analysis_degrees_of_freedom", "window_policy"),
    ("analysis_degrees_of_freedom", "exclusion_policy"),
    ("analysis_degrees_of_freedom", "subgroup_analysis"),
    ("analysis_degrees_of_freedom", "subgroup_definitions"),
    ("time_to_quality", "note"),
    ("power", "justification"),
    ("power", "equivalence_margin"),
)
_NULLABLE_DATA_KEYS: tuple[str, ...] = (
    "group_separator",
    "cleaning",
    "methodology_extensions",
    "evaluation_design",
    "entity_manifest_sha256",
    "time_order_manifest_sha256",
)
# 可选顶层块本身显式写 null：Python 侧按「未声明」处理，schema 侧的
# type 也必须包含 null；历史上 analysis_degrees_of_freedom 是唯一
# schema 允许 null 而 Python 仍按对象校验的块。
_NULLABLE_TOP_LEVEL_BLOCKS: tuple[str, ...] = ("analysis_degrees_of_freedom",)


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


def _field_set_drift(
    schema_names: set[str],
    python_names: set[str],
    label: str,
) -> str | None:
    """若 schema 字段集与 Python 声明不一致，返回漂移说明；否则返回 None。"""
    if schema_names == python_names:
        return None
    return (
        f"{label} 与 Python 不一致："
        f"schema 多出 {sorted(schema_names - python_names)}，"
        f"Python 多出 {sorted(python_names - schema_names)}"
    )


def _adof_field_set_messages(
    schema: Mapping[str, Any],
    exp: Any,
) -> list[str]:
    """核对 ``analysis_degrees_of_freedom`` 的字段集合与必填集。"""
    messages: list[str] = []
    adof = _mapping_child(_mapping_child(schema, "properties"), "analysis_degrees_of_freedom")
    adof_keys = set(exp._ANALYSIS_DEGREES_OF_FREEDOM_KEYS)
    for drift in (
        _field_set_drift(
            _property_names(adof),
            adof_keys,
            "analysis_degrees_of_freedom.properties",
        ),
        _field_set_drift(
            _required_names(adof),
            set(),
            "analysis_degrees_of_freedom.required",
        ),
    ):
        if drift is not None:
            messages.append(drift)
    return messages


def preregistration_schema_field_sets(
    schema: Mapping[str, Any],
) -> list[str]:
    """核对 schema 与 Python 常量声明的字段集合是否一致。

    返回漂移说明列表，空列表表示字段集合完全一致。
    """
    exp = _exp_module()
    messages: list[str] = []

    def _append(drift: str | None) -> None:
        if drift is not None:
            messages.append(drift)

    top_required = set(exp._PREREGISTRATION_REQUIRED_FIELDS)
    top_optional = set(exp._PREREGISTRATION_OPTIONAL_FIELDS)
    _append(_field_set_drift(_required_names(schema), top_required, "顶层 required"))
    _append(
        _field_set_drift(_property_names(schema), top_required | top_optional, "顶层 properties")
    )

    data = _mapping_child(_mapping_child(schema, "properties"), "data")
    data_required = set(exp._PREREGISTRATION_DATA_REQUIRED_FIELDS)
    data_optional = set(exp._PREREGISTRATION_DATA_OPTIONAL_FIELDS)
    _append(_field_set_drift(_required_names(data), data_required, "data.required"))
    _append(
        _field_set_drift(_property_names(data), data_required | data_optional, "data.properties")
    )

    processing = _mapping_child(_mapping_child(data, "properties"), "processing")
    processing_required = set(exp._PREREGISTRATION_PROCESSING_REQUIRED_FIELDS)
    _append(
        _field_set_drift(
            _required_names(processing), processing_required, "data.processing.required"
        )
    )
    _append(
        _field_set_drift(
            _property_names(processing), processing_required, "data.processing.properties"
        )
    )

    evaluation_design = _mapping_child(_mapping_child(data, "properties"), "evaluation_design")
    design_required = set(exp._EVALUATION_DESIGN_REQUIRED_KEYS)
    design_keys = set(exp._EVALUATION_DESIGN_KEYS)
    _append(
        _field_set_drift(
            _required_names(evaluation_design), design_required, "data.evaluation_design.required"
        )
    )
    _append(
        _field_set_drift(
            _property_names(evaluation_design), design_keys, "data.evaluation_design.properties"
        )
    )

    power = _mapping_child(_mapping_child(schema, "properties"), "power")
    power_keys = set(exp._POWER_KEYS)
    schema_power_required = _required_names(power)
    schema_power_properties = _property_names(power)
    _append(_field_set_drift(schema_power_properties, power_keys, "power.properties"))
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
    _append(
        _field_set_drift(schema_stopping_properties, stopping_keys, "stopping_rules.properties")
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
        # 显式 null 由 type 表达，不属于 Python 侧的边界形状集合。
        {str(item) for item in enum_declared if item is not None}
        if isinstance(enum_declared, Sequence) and not isinstance(enum_declared, (str, bytes))
        else set()
    )
    if boundary_node and enum_values != set(exp._STOPPING_RULES_BOUNDARY_SHAPES):
        messages.append(
            "stopping_rules.boundary_shape 的取值域与 Python 不一致："
            f"schema={sorted(enum_values)}，"
            f"Python={sorted(exp._STOPPING_RULES_BOUNDARY_SHAPES)}"
        )

    messages.extend(_adof_field_set_messages(schema, exp))
    messages.extend(_nullable_drift_messages(schema))
    messages.extend(_schema_rule_drift_messages(schema))

    return messages


def _append_null_drift(
    node: Mapping[str, Any],
    label: str,
    messages: list[str],
) -> None:
    """核对一个 schema 节点是否真的接受显式 null，不一致时追加说明。

    ``type`` 必须包含 ``null``；节点若带 ``enum``，``enum`` 也必须包含
    ``null``（``enum`` 对所有实例生效，只放宽 ``type`` 仍会拒绝 null）。
    """
    if not node:
        return
    if not _type_allows_null(node):
        messages.append(
            f"{label}：Python 侧允许显式 null，schema 侧未声明"
            " null 类型（同一份文件会在两侧得到相反判定）"
        )
        return
    enum_declared = node.get("enum")
    is_enum = isinstance(enum_declared, Sequence) and not isinstance(enum_declared, (str, bytes))
    if is_enum and not any(item is None for item in enum_declared):
        messages.append(
            f"{label}：schema 的 type 允许 null 但 enum 未包含 null"
            "（enum 对所有实例生效，显式 null 仍会被拒绝）"
        )


def _nullable_drift_messages(schema: Mapping[str, Any]) -> list[str]:
    """核对 schema 对 Python 侧允许的显式 null 是否同样放行。"""
    messages: list[str] = []
    properties = _mapping_child(schema, "properties")
    data_properties = _mapping_child(properties, "data")
    for key in _NULLABLE_DATA_KEYS:
        node = _mapping_child(_mapping_child(data_properties, "properties"), key)
        _append_null_drift(node, f"data.{key}", messages)
    for block in _NULLABLE_TOP_LEVEL_BLOCKS:
        _append_null_drift(_mapping_child(properties, block), block, messages)
    for block, key in _NULLABLE_SUB_KEYS:
        node = _mapping_child(_mapping_child(_mapping_child(properties, block), "properties"), key)
        _append_null_drift(node, f"{block}.{key}", messages)
    return messages


def _power_block_margin_sample(base: Mapping[str, Any]) -> dict[str, Any]:
    """等价界只声明在 power 块：与顶层声明同一效力，两侧都必须接受。

    取值沿用示例的顶层等价界（缺省时取 min_effect），不超过
    min_effect，避免触碰 Python 侧的跨字段约束。
    """
    sample = copy.deepcopy(dict(base))
    power = dict(sample.get("power") or {})
    power["equivalence_margin"] = sample.get("equivalence_margin", sample.get("min_effect"))
    sample["power"] = power
    sample.pop("equivalence_margin", None)
    return sample


def _null_sub_keys_sample(base: Mapping[str, Any]) -> dict[str, Any]:
    """可选子键全部显式写 null：Python 侧按「未声明」处理，schema 侧必须同样接受。"""
    sample = copy.deepcopy(dict(base))
    for block, key in _NULLABLE_SUB_KEYS:
        if isinstance(sample.get(block), dict):
            sample[block] = {**sample[block], key: None}
    data = dict(sample.get("data") or {})
    data["entity_manifest_sha256"] = None
    data["time_order_manifest_sha256"] = None
    sample["data"] = data
    return sample


def _budget_match_null_samples(
    base: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``budget_match=null`` 的应拒绝/应接受样例（延迟合并对照约束）。"""
    delayed = copy.deepcopy(dict(base))
    delayed["budget_match"] = None
    no_delayed = copy.deepcopy(dict(base))
    no_delayed["budget_match"] = None
    no_delayed["comparisons"] = [["smelt", "base"]]
    return delayed, no_delayed


def _schema_description_text(
    schema: Mapping[str, Any],
    path: Sequence[str],
) -> str:
    """按 schema 路径取 description 文本；缺失或非字符串返回空串。"""
    node: Any = schema
    for key in path:
        if not isinstance(node, Mapping):
            return ""
        node = node.get(key)
    return str(node) if isinstance(node, str) else ""


def _schema_rule_drift_messages(schema: Mapping[str, Any]) -> list[str]:
    """核对可表达的 schema 规则是否仍覆盖 Python 校验器的对应约束。

    行为样例能发现大部分回归；这里额外做结构检查，使缺少 ``jsonschema``
    时也能发现 schema 被删掉约束关键字（``planned_contrasts`` 的
    ``minItems``、``time_to_quality`` 的条件 ``allOf``）。
    """
    messages: list[str] = []
    properties = _mapping_child(schema, "properties")
    power = _mapping_child(properties, "power")
    planned = _mapping_child(_mapping_child(power, "properties"), "planned_contrasts")
    if planned:
        min_items = planned.get("minItems")
        if isinstance(min_items, bool) or not isinstance(min_items, int) or min_items < 1:
            messages.append(
                "power.planned_contrasts 缺少 minItems>=1：Python 校验器拒绝空数组，"
                "schema 会接受空 planned_contrasts"
            )
    t2q = _mapping_child(properties, "time_to_quality")
    if t2q:
        rules = t2q.get("allOf")
        covers_unigram_bound = False
        if isinstance(rules, Sequence) and not isinstance(rules, (str, bytes)):
            for rule in rules:
                if not isinstance(rule, Mapping):
                    continue
                condition = rule.get("if")
                consequence = rule.get("then")
                if not isinstance(condition, Mapping) or not isinstance(consequence, Mapping):
                    continue
                basis_node = _mapping_child(_mapping_child(condition, "properties"), "basis")
                value_node = _mapping_child(_mapping_child(consequence, "properties"), "value")
                upper = value_node.get("exclusiveMaximum") if value_node else None
                if (
                    basis_node.get("const") == "unigram_relative"
                    and isinstance(upper, (int, float))
                    and not isinstance(upper, bool)
                    and upper <= 1
                ):
                    covers_unigram_bound = True
                    break
        if not covers_unigram_bound:
            messages.append(
                "time_to_quality 缺少 basis=unigram_relative → value<1 的 allOf 条件约束："
                "Python 校验器拒绝 value>=1，schema 会接受越界比例"
            )
    # power.underpowered_acknowledged=true → justification 必须含非空白字符：
    # Python 用 strip() 判空，schema 仅 minLength:1 会接受纯空白字符串。
    all_rules = schema.get("allOf")
    covers_non_blank_justification = False
    if isinstance(all_rules, Sequence) and not isinstance(all_rules, (str, bytes)):
        for rule in all_rules:
            if not isinstance(rule, Mapping):
                continue
            condition = rule.get("if")
            consequence = rule.get("then")
            if not isinstance(condition, Mapping) or not isinstance(consequence, Mapping):
                continue
            condition_power = _mapping_child(_mapping_child(condition, "properties"), "power")
            acknowledged = _mapping_child(
                _mapping_child(condition_power, "properties"),
                "underpowered_acknowledged",
            )
            if acknowledged.get("const") is not True:
                continue
            consequence_power = _mapping_child(_mapping_child(consequence, "properties"), "power")
            justification = _mapping_child(
                _mapping_child(consequence_power, "properties"), "justification"
            )
            pattern = justification.get("pattern") if justification else None
            if isinstance(pattern, str) and "\\S" in pattern:
                covers_non_blank_justification = True
                break
    if not covers_non_blank_justification:
        messages.append(
            "power.underpowered_acknowledged=true 的 justification 规则缺少非空白 "
            "pattern（含 \\\\S）：Python 校验器用 strip() 判空，schema 的 minLength:1 "
            "会接受纯空白 justification"
        )
    return messages


def _python_only_payloads(example: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """构造 Draft-07 无法表达的跨字段/规范化约束样例载荷。

    ``power`` 是可选块且完整 power 校验会重算先验功效（数值积分，较慢）。
    除 ``planned_comparisons`` 外，这些样例只验证与 power 无关的约束；去掉
    power 后 Python 校验路径不变（规则在 power 之后/之外），一致性门更快。
    """
    base = copy.deepcopy(dict(example))
    base_without_power = copy.deepcopy(base)
    base_without_power.pop("power", None)

    steps_below_common = copy.deepcopy(base_without_power)
    common_step = steps_below_common.get("common_step")
    if isinstance(common_step, int) and not isinstance(common_step, bool) and common_step > 1:
        steps_below_common["steps"] = common_step - 1
    else:
        steps_below_common["common_step"] = 2000
        steps_below_common["steps"] = 10

    margin_above_min_effect = copy.deepcopy(base_without_power)
    min_effect = margin_above_min_effect.get("min_effect")
    if (
        isinstance(min_effect, (int, float))
        and not isinstance(min_effect, bool)
        and 0.0 < float(min_effect) < 1.0
    ):
        margin_above_min_effect["equivalence_margin"] = min(1.0, float(min_effect) + 0.5)
    else:
        margin_above_min_effect["min_effect"] = 0.01
        margin_above_min_effect["equivalence_margin"] = 0.5

    comparisons_below_family = copy.deepcopy(base)
    comparisons_value = comparisons_below_family.get("comparisons")
    n_comparisons = len(comparisons_value) if isinstance(comparisons_value, list) else 0
    power_block = comparisons_below_family.get("power")
    power_dict = dict(power_block) if isinstance(power_block, dict) else {}
    power_dict["planned_comparisons"] = 1 if n_comparisons > 1 else 0
    comparisons_below_family["power"] = power_dict

    duplicate_declared = copy.deepcopy(base_without_power)
    adof_block = duplicate_declared.get("analysis_degrees_of_freedom")
    adof_dict = dict(adof_block) if isinstance(adof_block, dict) else {}
    adof_dict["declared_comparisons"] = [["smelt", "A"], ["A", "smelt"]]
    duplicate_declared["analysis_degrees_of_freedom"] = adof_dict

    unknown_primary = copy.deepcopy(base_without_power)
    unknown_primary["primary_metric"] = "val_not_a_registered_metric"

    duplicate_comparisons = copy.deepcopy(base_without_power)
    duplicate_comparisons["comparisons"] = [["smelt", "A"], ["A", "smelt"]]

    fraction_sum = copy.deepcopy(base_without_power)
    data_block = fraction_sum.get("data")
    data_dict = dict(data_block) if isinstance(data_block, dict) else {}
    data_dict["val_fraction"] = 0.7
    data_dict["test_fraction"] = 0.4
    fraction_sum["data"] = data_dict

    return {
        "steps": steps_below_common,
        "margin": margin_above_min_effect,
        "planned_comparisons": comparisons_below_family,
        "declared_comparisons": duplicate_declared,
        "primary_metric": unknown_primary,
        "comparisons": duplicate_comparisons,
        "fraction_sum": fraction_sum,
        **_python_only_contract_payloads(base_without_power),
    }


def _python_only_contract_payloads(
    base_without_power: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """构造 data.processing、stopping_rules 与 common_step 类型的 Python-only 样例。"""
    processing_over = copy.deepcopy(dict(base_without_power))
    data_block = processing_over.get("data")
    data_dict = dict(data_block) if isinstance(data_block, dict) else {}
    data_dict["processing"] = {
        "schema": "smelt-isr/data-processing/v1",
        "statistical_fit_scope": "train_only",
        "sample_selection_dependencies": ["train"],
        "raw_train_bytes": 100,
        "effective_train_bytes": 200,
        "effective_train_sha256": "a" * 64,
        "split_sha256": {
            "train": "b" * 64,
            "val": "c" * 64,
            "test": "d" * 64,
        },
        "cleaning_kinds": ["near_duplicate"],
    }
    processing_over["data"] = data_dict

    max_total_runs_below_seeds = copy.deepcopy(dict(base_without_power))
    seeds_value = max_total_runs_below_seeds.get("seeds")
    n_seeds = len(seeds_value) if isinstance(seeds_value, list) else 0
    stopping_block = max_total_runs_below_seeds.get("stopping_rules")
    stopping_dict = dict(stopping_block) if isinstance(stopping_block, dict) else {}
    stopping_dict["max_total_runs"] = max(1, n_seeds - 1) if n_seeds > 1 else 1
    max_total_runs_below_seeds["stopping_rules"] = stopping_dict

    common_step_non_integer = copy.deepcopy(dict(base_without_power))
    common_step_value = common_step_non_integer.get("common_step")
    if (
        isinstance(common_step_value, int)
        and not isinstance(common_step_value, bool)
        and common_step_value > 0
    ):
        common_step_non_integer["common_step"] = float(common_step_value)
    else:
        common_step_non_integer["common_step"] = 2000.0

    return {
        "processing_over": processing_over,
        "max_total_runs": max_total_runs_below_seeds,
        "common_step_type": common_step_non_integer,
    }


def _python_only_constraint_samples(
    example: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """构造 Draft-07 无法表达、必须由 Python 校验器执行的对照样例。

    对每个样例，一致性门要求：

    1. Python 校验器确实拒绝，且错误信息命中该约束（规则没有消失）；
    2. 若 JSON Schema 接受（Draft-07 无法表达），对应字段的 description
       必须明确声明该约束由 Python 校验器执行；描述声明丢失即视为漂移，
       审阅者不能再把「通过 schema」误读为「满足约束」。
    """
    payloads = _python_only_payloads(example)
    entries: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
        (
            "steps 小于 common_step（跨字段约束）",
            "steps",
            ("properties", "steps", "description"),
            ("Python 校验器", "common_step"),
            ("common_step",),
        ),
        (
            "equivalence_margin 大于 min_effect（跨字段约束）",
            "margin",
            ("properties", "equivalence_margin", "description"),
            ("Python 校验器", "min_effect"),
            ("equivalence_margin", "min_effect"),
        ),
        (
            "power.planned_comparisons 小于 comparisons 数量（跨字段约束）",
            "planned_comparisons",
            ("properties", "power", "properties", "planned_comparisons", "description"),
            ("Python 校验器", "comparisons"),
            ("planned_comparisons", "comparisons"),
        ),
        (
            "analysis_degrees_of_freedom.declared_comparisons 规范化重复",
            "declared_comparisons",
            (
                "properties",
                "analysis_degrees_of_freedom",
                "properties",
                "declared_comparisons",
                "description",
            ),
            ("Python 校验器", "规范化"),
            ("declared_comparisons", "重复对比"),
        ),
        (
            "primary_metric 不在评估管线指标集合内",
            "primary_metric",
            ("properties", "primary_metric", "description"),
            ("Python 校验器", "评估管线"),
            ("primary_metric", "不是评估管线计算的指标"),
        ),
        (
            "comparisons 忽略两臂顺序后的重复对比",
            "comparisons",
            ("properties", "comparisons", "description"),
            ("Python 校验器", "规范化"),
            ("comparisons", "重复对比"),
        ),
        (
            "data.val_fraction + data.test_fraction >= 1",
            "fraction_sum",
            ("properties", "data", "properties", "test_fraction", "description"),
            ("Python 校验器", "val_fraction"),
            ("val_fraction", "test_fraction"),
        ),
        (
            "data.processing.effective_train_bytes 大于 raw_train_bytes",
            "processing_over",
            (
                "properties",
                "data",
                "properties",
                "processing",
                "properties",
                "effective_train_bytes",
                "description",
            ),
            ("Python 校验器",),
            ("effective_train_bytes", "raw_train_bytes"),
        ),
        (
            "stopping_rules.max_total_runs 小于 seeds 数量（跨字段约束）",
            "max_total_runs",
            ("properties", "stopping_rules", "properties", "max_total_runs", "description"),
            ("Python 校验器", "seeds"),
            ("max_total_runs", "seeds"),
        ),
        (
            "common_step 为 JSON 浮点值（非整数类型）",
            "common_step_type",
            ("properties", "common_step", "description"),
            ("Python 校验器", "整数"),
            ("common_step", "正整数"),
        ),
    )
    return [
        {
            "label": label,
            "payload": payloads[payload_key],
            "schema_description_path": description_path,
            "documentation_markers": documentation_markers,
            "python_error_markers": python_error_markers,
        }
        for label, payload_key, description_path, documentation_markers, python_error_markers in entries
    ]


def _expressible_t4_payload_samples(
    base: Mapping[str, Any],
) -> list[tuple[str, Mapping[str, Any], bool]]:
    """T4-F4 中可由 Draft-07 表达的条件约束行为对照样例。

    ``time_to_quality`` 样例去掉可选 power 块以跳过昂贵的先验功效重算；
    ``planned_contrasts`` 为空会在进入功效重算前就被拒绝。
    """
    base_without_power = copy.deepcopy(dict(base))
    base_without_power.pop("power", None)

    t2q_unigram_out_of_range = copy.deepcopy(base_without_power)
    t2q_unigram_out_of_range["time_to_quality"] = {
        "basis": "unigram_relative",
        "value": 1.5,
    }
    t2q_unigram_valid = copy.deepcopy(base_without_power)
    t2q_unigram_valid["time_to_quality"] = {
        "basis": "unigram_relative",
        "value": 0.2,
    }
    t2q_unigram_zero = copy.deepcopy(base_without_power)
    t2q_unigram_zero["time_to_quality"] = {
        "basis": "unigram_relative",
        "value": 0.0,
    }
    empty_planned_contrasts = copy.deepcopy(dict(base))
    power = dict(empty_planned_contrasts.get("power") or {})
    power["planned_contrasts"] = []
    empty_planned_contrasts["power"] = power
    return [
        (
            "time_to_quality basis=unigram_relative 且 value=1.5（超出 (0,1)）",
            t2q_unigram_out_of_range,
            False,
        ),
        (
            "time_to_quality basis=unigram_relative 且 value=0.2（合法比例）",
            t2q_unigram_valid,
            True,
        ),
        (
            "time_to_quality basis=unigram_relative 且 value=0（边界外）",
            t2q_unigram_zero,
            False,
        ),
        ("power.planned_contrasts 为空", empty_planned_contrasts, False),
    ]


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
    for block in _NULLABLE_TOP_LEVEL_BLOCKS:
        null_blocks[block] = None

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

    # 子组定义位于 analysis_degrees_of_freedom 内部（与 Python 校验器
    # 同口径）；schema 的条件规则曾误把它要求在顶层。
    subgroup_declared = copy.deepcopy(base)
    adof = dict(subgroup_declared.get("analysis_degrees_of_freedom") or {})
    adof["subgroup_analysis"] = True
    adof["subgroup_definitions"] = ["long_documents"]
    subgroup_declared["analysis_degrees_of_freedom"] = adof

    subgroup_missing = copy.deepcopy(subgroup_declared)
    adof = dict(subgroup_missing["analysis_degrees_of_freedom"])
    adof["subgroup_definitions"] = []
    subgroup_missing["analysis_degrees_of_freedom"] = adof

    # budget_match=null 与延迟合并/smelt 对照的约束：A5 曾确认 JSON Schema
    # 接受 null 而 Python 校验器拒绝；这里同时覆盖应拒绝与应接受两侧。
    budget_match_null_delayed, budget_match_null_no_delayed = _budget_match_null_samples(base)

    return [
        ("power 缺少 alpha", missing_alpha, False),
        (
            "subgroup_analysis=true 且在 analysis_degrees_of_freedom 内声明子组",
            subgroup_declared,
            True,
        ),
        ("subgroup_analysis=true 但 subgroup_definitions 为空", subgroup_missing, False),
        (
            "power.plan_equivalence=true 但顶层与 power 块都没有 equivalence_margin",
            equivalence_without_margin,
            False,
        ),
        (
            "等价界只声明在 power 块",
            _power_block_margin_sample(base),
            True,
        ),
        (
            "power.underpowered_acknowledged=true 但缺 justification",
            acknowledged_without_justification,
            False,
        ),
        ("可选块显式 null", null_blocks, True),
        ("可选子键显式 null", _null_sub_keys_sample(base), True),
        (
            "budget_match=null 且 comparisons 含 smelt 与 A/B/local_base 对照",
            budget_match_null_delayed,
            False,
        ),
        (
            "budget_match=null 且 comparisons 不含延迟合并对照",
            budget_match_null_no_delayed,
            True,
        ),
        ("data.processing 合法块", with_processing, True),
        ("data.evaluation_design 合法块", with_evaluation_design, True),
        ("data 含未知字段", unknown_data_key, False),
        (
            "stopping_rules.boundary_shape 取值域外",
            bad_boundary,
            False,
        ),
        *_expressible_t4_payload_samples(base),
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

    # Draft-07 无法表达的跨字段/规范化约束：Python 侧必须继续拒绝，
    # 且 schema 接受时其 description 必须明确声明「由 Python 校验器执行」。
    # 这样既不会因为 schema 语言能力限制而误报一致，也能在 Python 规则
    # 被删除或 schema 描述丢失声明时检出漂移。
    for sample in _python_only_constraint_samples(example):
        label = str(sample["label"])
        payload = sample["payload"]
        python_error = python_validator(copy.deepcopy(dict(payload)))
        if python_error is None:
            messages.append(
                f"Python-only 约束样例被 Python 校验器意外接受（{label}）："
                "该跨字段/规范化规则可能已从 preregistration_schema_error 移除"
            )
            continue
        missing_error_markers = [
            marker for marker in sample["python_error_markers"] if marker not in str(python_error)
        ]
        if missing_error_markers:
            messages.append(
                f"Python-only 约束样例未命中预期错误（{label}）："
                f"缺少标记 {missing_error_markers}，实际错误: {python_error}"
            )
            continue
        schema_accepts = _schema_verdict(schema, payload)
        if schema_accepts is None or not schema_accepts:
            # 缺 jsonschema 时无法判断 schema 侧；schema 若也拒绝则两侧一致。
            continue
        description = _schema_description_text(schema, sample["schema_description_path"])
        missing_markers = [
            marker for marker in sample["documentation_markers"] if marker not in description
        ]
        if missing_markers:
            messages.append(
                f"schema 接受但未声明 Python 强制（{label}）：JSON Schema 无法表达"
                f"该约束，且 {'.'.join(sample['schema_description_path'])} "
                f"缺少声明标记 {missing_markers}，审阅者会误以为通过 schema 即满足约束"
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
