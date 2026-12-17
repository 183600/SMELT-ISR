"""Independent self-check routines split out of ``run_self_test``."""

from __future__ import annotations

from pathlib import Path

import exp as _exp_module
from exp import _manifest as exp_manifest
from exp._runner import run_isolated

from . import _manifest


def run_self_test(base_globals: dict[str, object]) -> object | None:
    here = Path(__file__).resolve().parent
    selfcheck_paths = [str(here / name) for name in _manifest.PARTS]

    combined_owned = exp_manifest.MAIN_OWNED | exp_manifest.PA_OWNED | _manifest.OWNED
    combined_entry = _manifest.ENTRY

    exp_globals = dict(vars(_exp_module))
    exp_globals.pop("__builtins__", None)
    base_globals.update(exp_globals)

    return run_isolated(
        selfcheck_paths,
        base_globals,
        combined_owned,
        combined_entry,
    )
