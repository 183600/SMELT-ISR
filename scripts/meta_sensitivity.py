"""对已落盘的对比分析事后补算完整元分析敏感性（DL + Egger + REML）。

``--compare --meta-analysis`` 的 headline 是预注册声明的
DerSimonian-Laird 估计器；文档承诺的 ``reml_sensitivity`` 块
（REML 迭代估计的 τ² 与汇总，用于核对 DL 在小 k 时是否偏乐观）
由 ``exp.analysis.extensions.run_meta_analysis`` 提供。本脚本把该
能力接成**只读的事后入口**：读取 ``comparison_analysis.json``，
对其中全部可用的对比重算 DL + REML 敏感性，写出独立 JSON。

只读：不重新训练、不修改任何已有统计量，也不改写输入文件。
REML 只作敏感性对照，headline 口径仍是 DL（预注册唯一可声明的
估计器）；两者 τ² 差异大时，应以 REML 更保守的汇总复核结论。

收集对比时按 ``family_membership_key`` 去重（无序 ``(baseline, variant)``
/cells 回退 + 因子/design/effect_name + metric；单因子家族优先、
reference_contrasts 补缺），与 ``--compare --meta-analysis``
（analysisflow）及 mainflow 扩展输入的去重口径一致：同一检验若同时
出现在单因子与基线直接两个家族（方向也可能相反），只计一次研究，
不重复计入 k、固定效应 SE 或 Egger。

用法：
    python scripts/meta_sensitivity.py --from-json out/comparison_analysis.json
    python scripts/meta_sensitivity.py --from-json out/comparison_analysis.json \
        --out out/meta_sensitivity.json

没有足够可用的对比（≥2 个非混杂、带效应量与标准误）时写出带
原因的报告并以退出码 1 结束——元分析敏感性问题没有产出。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp.analysis.extensions import META_ANALYSIS_SCHEMA, run_meta_analysis
from exp.part_076_comparison_family import family_membership_key

META_SENSITIVITY_SCHEMA = "smelt-isr/meta-sensitivity-posthoc/v1"
_CELLS_PER_CONTRAST = 2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对 comparison_analysis.json 事后补算 DL + REML 元分析敏感性（只读）",
    )
    parser.add_argument(
        "--from-json",
        required=True,
        help="--compare --compare-report 产出的 comparison_analysis.json 路径",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="敏感性报告输出路径（默认: <from-json 的词干>.meta_sensitivity.json）",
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

    单因子对比与 ``--compare-baseline`` 直接对比可能把同一检验各记一次
    （方向也可能相反）。同一身份按 ``family_membership_key`` 归一后只保留
    首次出现的记录（保留单因子方向），混杂对比用 cells 回退身份、不同
    cells 的混杂条目不合并。返回 (唯一对比, 实际被跳过的重复条目)。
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
    """脚本入口：加载报告 → DL + REML 重算 → 落盘并打印摘要。"""
    args = _parse_args()
    source = Path(args.from_json)
    if not source.is_file():
        print(f"[error] 找不到输入文件: {source}", file=sys.stderr)
        return 2
    try:
        analysis = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as decode_error:
        # 损坏/不可读的输入按约定以退出码 2 结束，而不是抛出异常栈。
        print(f"[error] 输入文件无法解析为 JSON: {decode_error}", file=sys.stderr)
        return 2
    if not isinstance(analysis, dict):
        print("[error] 输入不是 JSON 对象", file=sys.stderr)
        return 2
    contrasts, duplicates = _dedupe_contrasts(analysis)
    # 重复对比披露：按实际被 family_membership_key 判为重复而跳过的条目数，
    # 与报告里的 n_duplicate_contrasts_skipped 同口径（不再用 raw - unique，
    # 避免把不同 cells 的混杂条目误算为重复）。
    duplicate_contrasts_skipped = len(duplicates)
    payload = run_meta_analysis(contrasts)
    out = {
        "schema": META_SENSITIVITY_SCHEMA,
        "source": str(source),
        "meta_schema": META_ANALYSIS_SCHEMA,
        "n_contrasts_collected": len(contrasts),
        "n_duplicate_contrasts_skipped": duplicate_contrasts_skipped,
        "duplicates_skipped": duplicates,
        "note": (
            "事后敏感性入口：headline 口径仍是预注册声明的 "
            "DerSimonian-Laird；REML 块只用于核对 DL 的矩估计 τ² 在"
            "小 k 时是否偏乐观，不改变 --compare 的任何判定"
        ),
        "meta_analysis": payload,
    }
    out_path = (
        Path(args.out) if args.out else source.with_name(source.stem + ".meta_sensitivity.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[meta-sensitivity] 元分析敏感性报告已写入 {out_path}")
    if duplicate_contrasts_skipped:
        print(
            f"[meta-sensitivity] 去重: 跳过 {duplicate_contrasts_skipped} 个重复对比"
            "（按 family_membership_key 归一，与 --meta-analysis 一致）"
        )
    result = payload.get("result")
    if payload.get("available") and isinstance(result, Mapping):
        summary = payload.get("summary")
        print(summary if isinstance(summary, str) else "")
        reml = result.get("reml_sensitivity")
        if isinstance(reml, Mapping) and reml.get("available"):
            print(
                f"[reml] τ²(REML)={reml.get('tau_squared')} vs "
                f"τ²(DL)={reml.get('tau_squared_dl')}；REML 汇总 "
                f"θ̂={reml.get('estimate')} (SE={reml.get('se')})"
            )
        return 0
    print(f"[meta-sensitivity] 不可用：{payload.get('reason') or '未知原因'}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
