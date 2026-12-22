"""SMELT-ISR implementation split into coherent source parts."""

from __future__ import annotations

from pathlib import Path
import sys
import types as _types

from . import _manifest as _manifest
from . import _runner as _runner

# NOTE: Module-level seed setting removed to prevent silent RNG state
# reset on import. Use the centralized seed function at the experiment
# entry point instead (e.g., repro.set_all_seeds / seed_everything).

_HERE = Path(__file__).resolve().parent
# ``__file__`` keeps pointing at the repository entry point so runtime code
# that fingerprints the script, runs git from the repository root, or spawns
# child runs keeps the pre-split behaviour.
__file__ = str(_HERE.parent / "experiment.py")

_this_module = sys.modules[__name__]

for _part_name in _manifest.CORE_PARTS:
    _part_path = _HERE / _part_name
    _part_module = f"exp.{_part_name[:-3]}" if _part_name.endswith(".py") else f"exp.{_part_name}"
    sys.modules[_part_module] = _this_module
    with _part_path.open(encoding="utf-8") as _part_handle:
        _part_source = _part_handle.read()
    # nosec B102: exec() is used intentionally to compose experiment parts
    # from local project files only, never from user input.
    exec(compile(_part_source, str(_part_path), "exec"), globals())  # nosec B102

del _part_name, _part_path, _part_handle, _part_source

# exec 循环会把全局 __file__ 覆盖为最后一个 part 路径，恢复为
# 入口脚本，使 _script_sha256() / _source_tree_root() 等运行时代码
# 身份函数继续指向 experiment.py（见 part_000_config 第 16-19 行注释
# 与 part_037_environment_probe _script_sha256 文档）。
__file__ = str(_HERE.parent / "experiment.py")


def main() -> object:
    """CLI 入口：按 MAIN_ENTRY 顺序组合执行拆分的 mainflow 部分（原 main 函数）。"""
    _root = Path(__file__).resolve().parent
    _paths = [str(_root / "exp" / "mainflow" / _name) for _name in _manifest.MAIN_PARTS]
    return _runner.run_isolated(_paths, globals(), _manifest.MAIN_OWNED, _manifest.MAIN_ENTRY, {})


from .analysis.extensions import compute_sequential_boundaries  # noqa: E402, F401

# Define complete __all__ for star imports.
# All names from exec'd part files should be exported.
# Filter out private names (starting with _) and the module's own dunder names
# (__name__, __doc__, __file__, etc. are not public API).  还要排除导入的
# 模块对象（sys / torch / np / Path / json / math …），否则
# ``from exp import *`` 会把实现细节带进调用方命名空间。
this_module = sys.modules[__name__]
__all__ = [
    name
    for name, value in vars(this_module).items()
    if not name.startswith("_")
    and not isinstance(value, _types.ModuleType)
    and not (
        isinstance(value, type)
        and getattr(value, "__module__", None) not in (None, "exp")
    )
]
