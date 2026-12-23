"""对已落盘的对比分析事后补算逐运行影响与稳健位置敏感性。

headline 效应（配对均值差 Δ + 配对 t + Holm）不回答「效应由哪些
运行驱动」：一个被极端种子拉动的 Δ 与一个稳定的 Δ 可以给出同样
的 p 值。``exp.analysis.run_influence`` 把这块补上——对每个携带
逐种子配对差值的对比计算：

- **逐运行影响（DFBETA 口径）**：删除第 i 个运行后 Δ 的变化，
  截断点 |DFBETA_i| ≥ 2·SE(Δ)（Belsley–Kuh–Welsch 惯例），并给出
  影响占比 |Δ − Δ_(−i)| / |Δ| 与影响运行标签；
- **稳健位置敏感性**：Hodges–Lehmann 估计（Wilcoxon 对应的总体
  位移估计）、对称截尾均值、中位数与配对秩双列相关 r_rb，判定
  结论的方向/量级是否依赖「用均值当位置估计量」这一选择。

只读：不重新训练、不修改任何已有统计量，也不改写输入文件；结果
写到独立 JSON（默认与输入同目录、``.run_influence.json`` 后缀），
并打印终端摘要。headline 判定仍以预注册口径为准；本报告只作为
「结论由谁驱动、对估计量选择是否敏感」的证据归档。

用法：
    python scripts/run_influence.py --from-json out/comparison_analysis.json
    python scripts/run_influence.py --from-json out/comparison_analysis.json \
        --out out/run_influence.json --dfbeta-cutoff 2.0 --trim-fraction 0.2

没有任何对比携带逐种子配对差值时仍写出带原因的报告并以退出码 0
结束——「不可用」本身是需要归档的方法学信息；输入缺失/损坏或选
项非法以退出码 2 结束。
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

from exp.analysis.run_influence import (
    RUN_INFLUENCE_POSTHOC_SCHEMA,
    RUN_INFLUENCE_SCHEMA,
    format_run_influence_summary,
    run_run_influence_analysis,
    validate_run_influence_options,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对 comparison_analysis.json 事后补算逐运行影响与稳健位置敏感性（只读）",
    )
    parser.add_argument(
        "--from-json",
        required=True,
        help="--compare --compare-report 产出的 comparison_analysis.json 路径",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="影响归因报告输出路径（默认: <from-json 的词干>.run_influence.json）",
    )
    parser.add_argument(
        "--dfbeta-cutoff",
        type=float,
        default=2.0,
        help="DFBETA 截断点倍数（×SE；Belsley–Kuh–Welsch 惯例为 2，默认 2.0）",
    )
    parser.add_argument(
        "--trim-fraction",
        type=float,
        default=0.2,
        help="对称截尾均值每侧截尾比例（默认 0.2；n<5 时退化为普通均值）",
    )
    return parser.parse_args()


def _collect_contrasts(analysis: Mapping[str, object]) -> list[dict[str, object]]:
    """收集全部对比：reference_contrasts 优先，contrasts 补缺。"""
    collected: dict[tuple[str, str], dict[str, object]] = {}
    for family in ("reference_contrasts", "contrasts"):
        entries = analysis.get(family)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            key = (str(entry.get("baseline")), str(entry.get("variant")))
            collected.setdefault(key, dict(entry))
    return list(collected.values())


def main() -> int:
    """脚本入口：加载报告 → 逐对比影响归因 → 落盘并打印摘要。"""
    args = _parse_args()
    error = validate_run_influence_options(
        trim_fraction=args.trim_fraction, dfbeta_cutoff=args.dfbeta_cutoff
    )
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
    contrasts = _collect_contrasts(analysis)
    metric = str(analysis.get("metric") or "val_loss")
    payload = run_run_influence_analysis(
        contrasts,
        metric=metric,
        trim_fraction=args.trim_fraction,
        dfbeta_cutoff=args.dfbeta_cutoff,
    )
    out = {
        "schema": RUN_INFLUENCE_POSTHOC_SCHEMA,
        "source": str(source),
        "contrast_schema": RUN_INFLUENCE_SCHEMA,
        "n_contrasts_collected": len(contrasts),
        "note": (
            "事后影响归因入口：headline 判定仍是预注册口径（配对 t + "
            "符号翻转 + Holm）；本报告回答「headline 效应由哪些运行"
            "驱动、换成 Hodges–Lehmann/截尾均值等稳健位置估计后，"
            "方向与量级是否还成立」"
        ),
        "run_influence": payload,
    }
    out_path = Path(args.out) if args.out else source.with_name(source.stem + ".run_influence.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[run-influence] 影响归因报告已写入 {out_path}")
    for line in format_run_influence_summary(payload):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
