"""盲分析入口（分析期偏好的事前阻断）。

盲分析把「生成结论」与「命名方案」拆开：分析者先拿到匿名编号的
运行目录做分析，结论定稿后才解盲。映射文件的完整性摘要覆盖分配
关系与盐，冻结后改动会被拒绝。

本模块是对 ``exp`` 组合命名空间中 ``blind_analysis_plan`` /
``apply_blind_labels`` / ``unblind_analysis`` 的薄封装：放在独立
包里既能被 ``--compare`` 调用，也能被测试直接调用，而不需要知道
exec 组合命名空间的细节。

``exp/part_036_checks.py`` 是 exec 组合的拆分文件，mypy 看不到它
在 ``exp`` 命名空间里定义的函数；这里用显式的 ``cast`` 声明调用
签名，既保留运行时行为，也让类型检查有据可依。
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import exp as _exp

_ApplyBlindLabels = Callable[[list[dict[str, Any]], Path], list[dict[str, Any]]]
_UnblindAnalysis = Callable[..., dict[str, Any]]
_LoadBlindMapping = Callable[[Path], dict[str, Any]]

#: 运行不在盲分析映射中时的拒绝信息（见 `unblind_run` 中的 `ValueError` 抛出）
_UNBLIN_MAP_ERROR = "运行不在盲分析映射中，拒绝部分盲分析: {run!r}"


def _apply_blind_labels() -> _ApplyBlindLabels:
    return cast(
        "_ApplyBlindLabels",
        vars(_exp)["apply_blind_labels"],
    )


def _unblind_analysis() -> _UnblindAnalysis:
    return cast(
        "_UnblindAnalysis",
        vars(_exp)["unblind_analysis"],
    )


def _load_blind_mapping() -> _LoadBlindMapping:
    return cast(
        "_LoadBlindMapping",
        vars(_exp)["load_blind_mapping"],
    )


def _resolved(path_value: str) -> str:
    try:
        return str(Path(path_value).resolve())
    except OSError:
        return path_value


def _mapping_lookup(
    mapping: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """把映射条目索引成「路径 → 条目」与「目录名 → 条目」两张表。"""
    by_path: dict[str, dict[str, Any]] = {}
    by_basename: dict[str, list[dict[str, Any]]] = {}
    assignments = mapping.get("assignments")
    if not isinstance(assignments, list):
        return by_path, by_basename
    for entry in assignments:
        if not isinstance(entry, Mapping):
            continue
        run_value = str(entry.get("run"))
        by_path.setdefault(run_value, dict(entry))
        by_path.setdefault(_resolved(run_value), dict(entry))
        by_basename.setdefault(Path(run_value).name, []).append(dict(entry))
    return by_path, by_basename


def _match_entry(
    row: Mapping[str, Any],
    by_path: dict[str, dict[str, Any]],
    by_basename: dict[str, list[dict[str, Any]]],
) -> dict[str, Any] | None:
    """按行里的 run/path 找到映射条目。

    ``compare_runs`` 写入的 ``run`` 只是目录名，而映射文件记录的是
    建表时给出的路径（可能是相对路径）。这里同时按原样、解析后的
    绝对路径与目录名匹配，最后才回退到目录名——目录名只在唯一
    时才生效，避免不同目录下同名运行被错配。
    """
    for key in (row.get("run"), row.get("path")):
        if key is None:
            continue
        text = str(key)
        entry = by_path.get(text) or by_path.get(_resolved(text))
        if entry is not None:
            return entry
    raw = row.get("run") if row.get("run") is not None else row.get("path")
    if raw is None:
        return None
    candidates = by_basename.get(Path(str(raw)).name, [])
    if len(candidates) == 1:
        return candidates[0]
    return None


def apply_blind_analysis(
    rows: list[dict[str, Any]],
    mapping_path: str | Path,
) -> list[dict[str, Any]]:
    """按盲分析映射匿名化对比行（返回新行，不改原行）。

    映射之外的运行会被直接拒绝：不允许「部分盲」的分析。
    """
    mapping = _load_blind_mapping()(Path(mapping_path))
    by_path, by_basename = _mapping_lookup(mapping)
    prepared: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            prepared.append(row)
            continue
        entry = _match_entry(row, by_path, by_basename)
        if entry is None:
            # 映射之外的运行不允许「部分盲」：与模块文档一致，直接拒绝。
            raise ValueError(_UNBLIN_MAP_ERROR.format(run=row.get("run")))
        prepared.append({**row, "run": str(entry.get("run"))})
    return _apply_blind_labels()(prepared, Path(mapping_path))


def unblind_and_record(
    mapping_path: str | Path,
    *,
    analyst: str | None = None,
    conclusion: str | None = None,
) -> dict[str, Any]:
    """解盲并留痕：向映射文件追加一条解盲记录。

    解盲记录只追加、不覆盖；映射的完整性摘要不覆盖 ``unblindings``，
    因此追加记录不会作废分配关系的校验。重复解盲是允许的（例如先
    内部评审再写作），但每次都会留下记录。
    """
    return _unblind_analysis()(
        Path(mapping_path),
        analyst=analyst,
        conclusion=conclusion,
    )
