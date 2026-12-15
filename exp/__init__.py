"""SMELT-ISR implementation split into coherent source parts."""

from __future__ import annotations

from pathlib import Path
import os as _os
import sys

from . import _manifest as _manifest
from . import _runner as _runner

# NOTE: Module-level seed setting removed to prevent silent RNG state
# reset on import. The centralized seed is set once by the experiment
# entry point (set_seed(args.seed)); all stochastic paths use local
# torch.Generator().manual_seed(...) and are unaffected.

_HERE = Path(__file__).resolve().parent
# ``__file__`` keeps pointing at the repository entry point so runtime code
# that fingerprints the script, runs git from the repository root, or spawns
# child runs keeps the pre-split behaviour.
__file__ = str(_HERE.parent / "experiment.py")

# Pre-populate the parts listed in _manifest.ALIASED_PARTS so that
# relative imports from other parts get the combined namespace with all
# names, not separate modules with incomplete imports. This avoids
# NameError for names defined in other parts.
this_module = sys.modules[__name__]
for _part_name in _manifest.ALIASED_PARTS:
    sys.modules[f"exp.{_part_name}"] = this_module

for _part_name in _manifest.CORE_PARTS:
    _part_path = _HERE / _part_name
    _part_module = f"exp.{_part_name[:-3]}" if _part_name.endswith(".py") else f"exp.{_part_name}"
    sys.modules[_part_module] = this_module
    with _part_path.open(encoding="utf-8") as _part_handle:
        _part_source = _part_handle.read()
    # nosec B102: exec() is used intentionally to compose experiment parts
    # from local project files only, never from user input.
    exec(compile(_part_source, str(_part_path), "exec"), globals())  # nosec B102

del _part_name, _part_path, _part_handle, _part_source


def main():
    """CLI 入口：按 MAIN_ENTRY 顺序组合执行拆分的 mainflow 部分（原 main 函数）。"""
    _root = _os.path.dirname(_os.path.abspath(__file__))
    _paths = [
        _os.path.join(_root, 'exp', 'mainflow', _name)
        for _name in _manifest.MAIN_PARTS
    ]
    return _runner.run_isolated(_paths, globals(), _manifest.MAIN_OWNED, _manifest.MAIN_ENTRY, {})


from .analysis.extensions import compute_sequential_boundaries as compute_sequential_boundaries  # noqa: E402

# Define complete __all__ for star imports.
# All names from exec'd part files should be exported.
# Filter out private names (starting with _) and the module's own names.
this_module = sys.modules[__name__]
__all__ = [
    name
    for name in vars(this_module)
    if not name.startswith('_') or (name.startswith('__') and name.endswith('__'))
]
