"""对已落盘的对比分析补做「跨臂择优选择膨胀审计」。

跑 K 个变体、报告与基线相比最好的那一个，会把报告的效应系统性
抬高（selection-induced winner's curse）；``--compare`` 的 Holm
家族校正只保护预注册的固定检验家族，不量化「臂间择优」本身。
本脚本读取 ``--compare --compare-report`` 产出的
``comparison_analysis.json``，对其中「变体 vs 同一基线」的对比
补做 maxT 选择膨胀审计（见 ``exp.analysis.selection_inflation``）。

只读：不重新训练、不修改任何已有统计量，也不改写输入文件；
结果写到独立 JSON（默认与输入同目录、``.selection_inflation.json``
后缀），并打印终端摘要。

用法：
    python scripts/analyze_selection.py --from-json out/comparison_analysis.json
    python scripts/analyze_selection.py --from-json out/comparison_analysis.json \
        --out out/selection_inflation.json --n-permutations 5000

审计不可用时（没有 ≥2 个变体共享同一基线、或共同种子不足）仍然
写出带原因的报告并以退出码 0 结束——「不可用」本身是需要归档的
方法学信息。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp.analysis import (
    format_selection_inflation_summary,
    run_selection_inflation_analysis,
    validate_selection_inflation_options,
)
from exp.part_076_comparison_family import family_membership_key

SELECTION_POSTHOC_SCHEMA = "smelt-isr/selection-inflation-posthoc/v1"
_CELLS_PER_CONTRAST = 2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对 comparison_analysis.json 补做跨臂择优选择膨胀审计（只读）",
    )
    parser.add_argument(
        "--from-json",
        required=True,
        help="--compare --compare-report 产出的 comparison_analysis.json 路径",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="审计报告输出路径（默认: <from-json 的词干>.selection_inflation.json）",
    )
    parser.add_argument(
        "--augmented-analysis",
        default=None,
        help="可选：把 selection_inflation 块注入分析副本后的输出路径"
        "（便于归档与 analysis_plan_coverage 复核；不改动原文件）",
    )
    parser.add_argument("--metric", default=None, help="判定指标（默认跟随报告的 metric 字段）")
    parser.add_argument(
        "--higher-is-better",
        choices=("auto", "true", "false"),
        default="auto",
        help="指标方向；auto 按受控协议注册表推断（loss 类越低越好）",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="选择校正 p 的判定水平（默认 0.05）"
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=2000,
        help="共同种子 > 16 时的蒙特卡洛翻转次数（默认 2000）",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
        help="赢家稳定性 bootstrap 重采样次数（默认 2000）",
    )
    parser.add_argument(
        "--seed", type=int, default=20261129, help="随机化派生种子（默认 20261129）"
    )
    return parser.parse_args()


def _display_label_fallback(entry: dict[str, Any]) -> dict[str, Any]:
    """混杂对比缺少 baseline/variant 时用 cells 作为展示标签（不参与统计）。"""
    item = dict(entry)
    if item.get("confounded") and item.get("baseline") is None and item.get("variant") is None:
        cells = item.get("cells")
        if isinstance(cells, (list, tuple)) and len(cells) == _CELLS_PER_CONTRAST:
            item["baseline"] = cells[0]
            item["variant"] = cells[1]
    return item


def _dedupe_contrasts(
    analysis: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按 family_membership_key 去重，contrasts 优先、reference_contrasts 补缺。

    与主报告 ``--compare --meta-analysis`` 的去重口径一致：无序
    ``(baseline, variant)`` + 因子/design/effect_name + metric；同一检验
    同时出现在单因子与基线直接两个家族（方向可能相反）时只保留首次
    出现的单因子版本，避免择优集合把同一臂对收两次、产生互相矛盾的
    择优组。混杂对比用 cells 回退身份，不同 cells 的混杂条目不合并；
    结构损坏的字段（``contrasts`` 不是列表、列表元素不是对象）按缺失
    处理，不抛 TypeError 栈。返回 (唯一对比, 被跳过的重复条目)。
    """
    metric = analysis.get("metric")
    metric_value = str(metric) if metric is not None else None
    collected: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    seen: set[object] = set()
    for family in ("contrasts", "reference_contrasts"):
        entries = analysis.get(family)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            item = _display_label_fallback(dict(entry))
            key = family_membership_key(item, metric=metric_value)
            if key is not None:
                if key in seen:
                    duplicates.append(
                        {
                            "family": family,
                            "baseline": item.get("baseline"),
                            "variant": item.get("variant"),
                            "cells": item.get("cells"),
                        }
                    )
                    continue
                seen.add(key)
            collected.append(item)
    return collected, duplicates


def _collect_contrasts(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    """收集全部对比（去重后；contrasts 优先，reference_contrasts 补缺）。"""
    return _dedupe_contrasts(analysis)[0]


def main() -> int:
    """脚本入口：加载报告 → 运行审计 → 落盘并打印摘要。"""
    args = _parse_args()
    source = Path(args.from_json)
    if not source.is_file():
        print(f"[error] 找不到输入文件: {source}", file=sys.stderr)
        return 2
    try:
        analysis: Any = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as decode_error:
        # 损坏/不可读的输入按约定以退出码 2 结束，而不是抛出异常栈。
        print(f"[error] 输入文件无法解析为 JSON: {decode_error}", file=sys.stderr)
        return 2
    if not isinstance(analysis, dict):
        print("[error] 输入不是 JSON 对象", file=sys.stderr)
        return 2
    metric = str(args.metric or analysis.get("metric") or "val_loss")
    higher_is_better: bool | None = {"true": True, "false": False, "auto": None}[
        args.higher_is_better
    ]
    error = validate_selection_inflation_options(args.n_permutations, args.n_bootstrap, args.alpha)
    if error:
        print(f"[error] {error}", file=sys.stderr)
        return 2
    contrasts, duplicates = _dedupe_contrasts(analysis)
    report = run_selection_inflation_analysis(
        contrasts,
        metric=metric,
        higher_is_better=higher_is_better,
        alpha=args.alpha,
        n_permutations=args.n_permutations,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    payload = {
        "schema": SELECTION_POSTHOC_SCHEMA,
        "source": str(source),
        "metric": metric,
        "n_contrasts_collected": len(contrasts),
        "n_duplicate_contrasts_skipped": len(duplicates),
        "duplicates_skipped": duplicates,
        "report": report,
    }
    out_path = (
        Path(args.out) if args.out else source.with_name(source.stem + ".selection_inflation.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.augmented_analysis:
        augmented = dict(analysis)
        augmented["selection_inflation"] = report
        augmented_path = Path(args.augmented_analysis)
        augmented_path.parent.mkdir(parents=True, exist_ok=True)
        augmented_path.write_text(
            json.dumps(augmented, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"[selection] 注入后的分析副本已写入 {augmented_path}")
    print(f"[selection] 择优膨胀审计已写入 {out_path}")
    print("\n".join(format_selection_inflation_summary(report)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
