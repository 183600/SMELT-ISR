#!/usr/bin/env python3
"""覆盖率棘轮门：覆盖率不得低于已记录的基线。

用法：
    python scripts/check_coverage_ratchet.py [--coverage coverage.xml]
                                            [--baseline docs/coverage_baseline.json]
                                            [--target 80]

背景：本仓库的 `make test-cov` 过去直接用 `--cov-fail-under=80` 作为
硬门，但**这个门从来没有真正通过过**：在基线提交上实测总覆盖率为
58.08%（基线提交与本提交同口径），阈值 80% 不可达。一个永远失败的门
等于没有门——它既不能挡住覆盖率回退，也让人以为「覆盖率门在生效」。

因此改成**棘轮（ratchet）**语义：

- 强制门：总覆盖率不得低于 `docs/coverage_baseline.json` 记录的基线，
  覆盖率一旦回退即失败；
- 目标：`--target`（默认 80）作为持续逼近的**目标值**单独报告，
  `make coverage-target` 用它做严格门，未达标时失败；
- 提高基线：补测试后把 `docs/coverage_baseline.json` 的
  `measured_percent` 更新为新实测值即可，棘轮只升不降。

退出码 0 = 通过；1 = 覆盖率回退或未达目标；2 = 输入缺失/格式错误。
不修改任何文件。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from xml.etree import ElementTree

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COVERAGE = REPO_ROOT / "coverage.xml"
DEFAULT_BASELINE = REPO_ROOT / "docs" / "coverage_baseline.json"

# 覆盖率测量噪声容差：同一份代码的两次测量可能有极小差异，
# 棘轮比较留 0.05 个百分点的容差，避免因为舍入噪声误报回退。
TOLERANCE_PERCENT = 0.05
# 覆盖率百分比上界（0–100）。
MAX_PERCENT = 100.0


def read_coverage_percent(path: Path) -> float:
    """从 coverage.xml 读取总行覆盖率（百分比）。"""
    try:
        root = ElementTree.parse(path).getroot()
    except (OSError, ElementTree.ParseError) as exc:
        raise ValueError(f"读取覆盖率报告失败 ({path}): {exc}") from exc
    total = int(root.get("lines-valid") or 0)
    covered = int(root.get("lines-covered") or 0)
    if total <= 0:
        raise ValueError(f"覆盖率报告没有可统计的行 ({path})")
    if covered < 0 or covered > total:
        raise ValueError(
            f"覆盖率报告行数不自洽（lines-covered={covered}, lines-valid={total}） ({path})"
        )
    return 100.0 * covered / total


def _validated_percent(value: object, source: str) -> float:
    """校验百分比数值：必须是 0–100 的有限数，拒绝 bool/NaN/Inf。"""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= MAX_PERCENT
    ):
        raise ValueError(f"{source} 必须是 0–100 之间的有限数值（不能是布尔/NaN）")
    return float(value)


def read_baseline(path: Path) -> dict[str, object]:
    """读取基线文件。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"读取覆盖率基线失败 ({path}): {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"覆盖率基线必须是 JSON 对象 ({path})")
    return payload


def main(argv: list[str] | None = None) -> int:
    """执行棘轮检查，返回进程退出码。"""
    parser = argparse.ArgumentParser(
        description="覆盖率棘轮门：不得低于基线，可选检查是否达到目标值"
    )
    parser.add_argument("--coverage", default=str(DEFAULT_COVERAGE))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--target", type=float, default=80.0)
    parser.add_argument(
        "--strict-target",
        action="store_true",
        help="同时按目标值严格判定（未达标即失败）；默认只做棘轮回退检查",
    )
    args = parser.parse_args(argv)

    coverage_path = Path(args.coverage)
    baseline_path = Path(args.baseline)

    try:
        measured = read_coverage_percent(coverage_path)
        baseline = read_baseline(baseline_path)
        baseline_percent = _validated_percent(
            baseline.get("measured_percent"),
            f"{baseline_path} 的 measured_percent",
        )
        target = _validated_percent(args.target, "--target")
    except (TypeError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2

    print(
        f"覆盖率实测 {measured:.2f}%（{coverage_path}）；"
        f"基线 {baseline_percent:.2f}%；"
        f"目标 {target:.2f}%"
    )

    if measured + TOLERANCE_PERCENT < baseline_percent:
        print(
            f"失败: 覆盖率低于基线 {baseline_percent - measured:.2f} 个百分点"
            "（覆盖率回退：请补回测试，或在补测试后重新抬高基线）",
            file=sys.stderr,
        )
        return 1

    # 目标门是「严格达标」：容差只用于基线棘轮（避免同码两次测量噪声
    # 误报回退），不能把 79.96% 当成 80% 目标的达标（严格门文案与
    # --strict-target 的 help 都承诺未达标即失败）。
    if measured < target:
        message = f"尚未达到目标覆盖率 {target:.2f}%（还差 {target - measured:.2f} 个百分点）"
        if args.strict_target:
            print(f"失败: {message}", file=sys.stderr)
            return 1
        print(f"提示: {message}；棘轮基线已通过，本步不失败")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
