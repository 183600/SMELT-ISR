"""对已落盘的对比分析事后补算 BCa（偏差校正加速）bootstrap 区间。

仓库全部 bootstrap/置换区间都是 percentile 口径，``seed_stability``
的口径声明明确记载「percentile 区间对偏态分布还有与 B 无关的
系统偏差（BCa 未实现）」。本脚本把 ``exp.analysis.bca_bootstrap``
接成**只读的事后入口**：读取 ``comparison_analysis.json``，对其中
全部带逐种子配对差值的对比重算 BCa 区间，与主管线的 95% CI 做
0 覆盖对照，回答「把区间构造方式换成 BCa 后，区间证据是否改变」。

只读：不重新训练、不修改任何已有统计量，也不改写输入文件；
结果写到独立 JSON（默认与输入同目录、``.bca_sensitivity.json``
后缀），并打印终端摘要。headline 判定仍以预注册口径（配对 t +
符号翻转 + Holm）为准；本报告只作为区间构造敏感性证据归档。

用法：
    python scripts/bca_sensitivity.py --from-json out/comparison_analysis.json
    python scripts/bca_sensitivity.py --from-json out/comparison_analysis.json \
        --out out/bca_sensitivity.json --n-resamples 20000 --seed 20261217

没有任何对比携带逐种子配对差值时仍写出带原因的报告并以退出码 0
结束——「不可用」本身是需要归档的方法学信息；输入缺失/损坏以
退出码 2 结束。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp.analysis.bca_bootstrap import (
    BCA_CONTRAST_SENSITIVITY_SCHEMA,
    format_bca_sensitivity_summary,
    run_bca_contrast_sensitivity,
    validate_bca_bootstrap_options,
)
from exp.part_076_comparison_family import family_membership_key

BCA_SENSITIVITY_POSTHOC_SCHEMA = "smelt-isr/bca-sensitivity-posthoc/v1"
_CELLS_PER_CONTRAST = 2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对 comparison_analysis.json 事后补算 BCa bootstrap 区间（只读）",
    )
    parser.add_argument(
        "--from-json",
        required=True,
        help="--compare --compare-report 产出的 comparison_analysis.json 路径",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="敏感性报告输出路径（默认: <from-json 的词干>.bca_sensitivity.json）",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=10_000,
        help="BCa 重分次数 B（默认 10000）",
    )
    parser.add_argument(
        "--level",
        type=float,
        default=0.95,
        help="置信水平（默认 0.95；非 0.95 时不与主管线 CI 做 0 覆盖比较）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="重分种子基数（逐对比种子由 blake2b 派生；默认 0）",
    )
    return parser.parse_args()


def _display_label_fallback(entry: dict[str, object]) -> dict[str, object]:
    """混杂对比缺少 baseline/variant 时用 cells 作为展示标签（不参与统计）。"""
    item = dict(entry)
    if item.get("confounded") and item.get("baseline") is None and item.get("variant") is None:
        cells = item.get("cells")
        if isinstance(cells, (list, tuple)) and len(cells) == _CELLS_PER_CONTRAST:
            item["baseline"] = cells[0]
            item["variant"] = cells[1]
    return item


def _dedupe_contrasts(
    analysis: Mapping[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """按 family_membership_key 去重，contrasts 优先、reference_contrasts 补缺。

    与主报告 ``--meta-analysis`` 的去重口径一致：无序 ``(baseline, variant)``
    + 因子/design/effect_name + metric；混杂对比用 cells 回退身份，不同 cells
    的混杂条目不合并。返回 (唯一对比, 被跳过的重复条目)。
    """
    metric = analysis.get("metric")
    metric_value = str(metric) if metric is not None else None
    collected: list[dict[str, object]] = []
    duplicates: list[dict[str, object]] = []
    seen: set[object] = set()
    for family in ("contrasts", "reference_contrasts"):
        entries = analysis.get(family)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            item = _display_label_fallback(entry)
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


def _collect_contrasts(analysis: Mapping[str, object]) -> list[dict[str, object]]:
    """收集全部对比（去重后；contrasts 优先，reference_contrasts 补缺）。"""
    return _dedupe_contrasts(analysis)[0]


def main() -> int:
    """脚本入口：加载报告 → 逐对比 BCa 重算 → 落盘并打印摘要。"""
    args = _parse_args()
    error = validate_bca_bootstrap_options(n_resamples=args.n_resamples, level=args.level)
    if error is not None:
        print(f"[error] {error}", file=sys.stderr)
        return 2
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
    contrasts, duplicates = _dedupe_contrasts(analysis)
    metric = str(analysis.get("metric") or "val_loss")
    payload = run_bca_contrast_sensitivity(
        contrasts,
        metric=metric,
        n_resamples=args.n_resamples,
        level=args.level,
        seed=args.seed,
    )
    out = {
        "schema": BCA_SENSITIVITY_POSTHOC_SCHEMA,
        "source": str(source),
        "contrast_schema": BCA_CONTRAST_SENSITIVITY_SCHEMA,
        "n_contrasts_collected": len(contrasts),
        "n_duplicate_contrasts_skipped": len(duplicates),
        "duplicates_skipped": duplicates,
        "note": (
            "事后敏感性入口：headline 判定仍是预注册口径（配对 t + "
            "符号翻转 + Holm）；BCa 区间只回答「区间构造方式换成 "
            "偏差校正加速 bootstrap 后，95% 区间的 0 覆盖证据是否改变」"
        ),
        "bca_sensitivity": payload,
    }
    out_path = (
        Path(args.out) if args.out else source.with_name(source.stem + ".bca_sensitivity.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[bca-sensitivity] BCa 敏感性报告已写入 {out_path}")
    for line in format_bca_sensitivity_summary(payload):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
