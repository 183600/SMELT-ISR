"""统计口径常量的「单一事实来源」回归测试。

显著性水平、目标功效与最小可检验种子数曾经被 7 处重复定义
（exp/part_025_statistics.py、exp/part_027_aggregation.py、
exp/part_076_comparison_family.py、exp/part_077_multi_metric_decision.py、
exp/analysis/mechanism_factorial.py、exp/analysis/plan_coverage.py 等）。
重复定义不是风格问题而是**口径风险**：exec 组合会静默覆盖同名符号，
任何一处被单独改动都会让「功效规划」「家族判定」「机制 verdict」
按不同阈值工作，而报告里看不出差别。

现在权威定义只在 exp/part_022_comparison_protocol.py 一处，其余位置
改为 import 复用。本测试锁住两件事：

1. 权威值本身没被改动（α=0.05、目标功效=0.8、最小种子数=3）；
2. 仓库里不再出现第二处重新定义（静态扫描所有 exp/ 与 selfcheck/ 源文件），
   避免以后又有人「顺手写一个 0.05」。
"""

from _core_support import *

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# 共享统计口径常量的权威定义位置。
AUTHORITATIVE_SOURCES = {
    "_SIGNIFICANCE_LEVEL": "exp/part_022_comparison_protocol.py",
    "_TARGET_POWER": "exp/part_022_comparison_protocol.py",
    "_MIN_SEEDS_FOR_STATS": "exp/part_022_comparison_protocol.py",
}

# 权威取值：显著性水平、目标功效、最小可检验种子数。
AUTHORITATIVE_VALUES = {
    "_SIGNIFICANCE_LEVEL": 0.05,
    "_TARGET_POWER": 0.80,
    "_MIN_SEEDS_FOR_STATS": 3,
}


def _python_sources() -> list[Path]:
    """仓库内参与运行时组合的 Python 源文件（exp/ 与 selfcheck/）。"""
    paths: list[Path] = []
    for folder in ("exp", "selfcheck"):
        paths.extend(sorted((REPO_ROOT / folder).rglob("*.py")))
    return paths


class StatisticalConstantsTests(unittest.TestCase):
    """共享统计口径常量只能有一个定义点，且取值不得漂移。"""

    def test_authoritative_values(self):
        self.assertAlmostEqual(
            experiment._SIGNIFICANCE_LEVEL,
            AUTHORITATIVE_VALUES["_SIGNIFICANCE_LEVEL"],
        )
        self.assertAlmostEqual(
            experiment._TARGET_POWER,
            AUTHORITATIVE_VALUES["_TARGET_POWER"],
        )
        self.assertEqual(
            experiment._MIN_SEEDS_FOR_STATS,
            AUTHORITATIVE_VALUES["_MIN_SEEDS_FOR_STATS"],
        )

    def test_constants_are_defined_only_once(self):
        pattern = re.compile(
            r"^_(SIGNIFICANCE_LEVEL|TARGET_POWER|MIN_SEEDS_FOR_STATS)\s*=",
            re.MULTILINE,
        )
        definitions: dict[str, list[str]] = {}
        for path in _python_sources():
            relative = path.relative_to(REPO_ROOT).as_posix()
            for name in pattern.findall(path.read_text(encoding="utf-8")):
                definitions.setdefault(f"_{name}", []).append(relative)
        for name, authority in AUTHORITATIVE_SOURCES.items():
            self.assertEqual(
                definitions.get(name, []),
                [authority],
                f"{name} 必须在 {authority} 单独定义，"
                f"当前定义点: {definitions.get(name, [])}",
            )

    def test_analysis_modules_reuse_shared_constants(self):
        from exp.analysis import mechanism_factorial, plan_coverage

        self.assertAlmostEqual(
            mechanism_factorial._ALPHA, experiment._SIGNIFICANCE_LEVEL
        )
        self.assertEqual(
            mechanism_factorial._MIN_SEEDS_FOR_STATS,
            experiment._MIN_SEEDS_FOR_STATS,
        )
        self.assertAlmostEqual(
            plan_coverage._TARGET_POWER, experiment._TARGET_POWER
        )


if __name__ == "__main__":
    unittest.main()
